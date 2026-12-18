"""Synthetic GitHub proof checks at upgrade and on the existing Responses socket."""

import asyncio
import json
import time
from unittest.mock import MagicMock, Mock, patch

import pytest
from aiohttp import ClientSession
from multidict import CIMultiDict

from agentgateway_extproc.config.settings import Settings, WebSocketSettings
from agentgateway_extproc.controllers.websocket import WebSocketListener
from agentgateway_extproc.lib import websocket_admission
from agentgateway_extproc.lib.docling import DoclingClient
from agentgateway_extproc.lib.notice.preferences import NoticePreferencesClient
from agentgateway_extproc.lib.pipeline.request import inspect_websocket_request
from agentgateway_extproc.lib.pipeline.stream_handler import StreamHandler
from agentgateway_extproc.lib.websocket_admission import WebSocketAdmission
from agentgateway_extproc.models.admission import COPILOT_SUBSCRIPTION
from agentgateway_extproc.models.exceptions import GatewayPolicyError

from .conftest import REVERSIBLE_TOKEN, header_request
from .test_destination_dispatch import (
    _check_dispatch_log,
    _copilot_origins,
    _key_handoff,
    _ws_gateway,
)
from .test_destination_dispatch import ws_upgrade as ws_upgrade
from .test_identity import ACCOUNT, github_turn

HOST = "api.business.githubcopilot.com"
BINDING = f"copilot:{HOST}"
EXPLICIT = "remote/github/copilot/text"
GRANTS = ["llm:invoke", f"model:{COPILOT_SUBSCRIPTION}:invoke"]
AUTH = "x-agentgateway-auth-context"
GATEWAY = "gateway.example.test:8083"


def _proof(issued, lifetime=300):
    return f"gh2.{issued}.{issued + lifetime}." + "b" * 64


def _projection(**changes):
    return json.dumps(
        {
            "contract_version": 2,
            "identity_source": "github-account",
            "identity_assurance": "provider-attributed",
            "identity_mode": "linked",
            "principal_id": "example-subject",
            "client_user_id": ACCOUNT,
            "permissions": GRANTS,
            "credential_id": None,
            "credential_kind": None,
            "account_email": None,
            "groups": [],
        }
        | changes
    )


@pytest.fixture(autouse=True)
def bridge(monkeypatch):
    client = MagicMock(spec=ClientSession)
    response = client.post.return_value.__aenter__.return_value
    response.status = 200
    response.headers = CIMultiDict(
        {"Content-Length": "0", "x-request-id": "example-request", AUTH: _projection()}
    )
    response.content = Mock()
    response.content.at_eof.return_value = True
    monkeypatch.setattr(websocket_admission, "create_session", lambda **_: client)
    return client.post, response


@pytest.fixture
def github(ws_upgrade):
    _, handoff, request, file = ws_upgrade
    _copilot_origins(handoff, file, HOST)
    handoff.update(key_proof=None, github_proof=_proof(int(time.time())))
    handoff["request_context"].update(
        identity_source="github-account",
        identity_assurance="provider-attributed",
        identity_mode="linked",
        client_user_id=ACCOUNT,
        credential_context_version=None,
        credential_id=None,
        credential_kind=None,
    )
    catalog = json.loads(file.read_text().replace("example-chat", EXPLICIT))
    catalog["bindings"][BINDING]["github_socket"] = {
        "mode": "linked",
        "attribution_revision": "c" * 64,
    }
    file.write_text(json.dumps(catalog))
    settings = WebSocketSettings(bindings_file=str(file), gateway_url=f"wss://{GATEWAY}")
    return WebSocketAdmission(settings), handoff, request, file


async def test_linked_proof_uses_only_bound_evidence_and_resolved_grants(github, bridge):
    admission, handoff, request, _ = github
    post, _ = bridge
    connection = await admission.accept(
        request(("Host", "other.invalid"), ("editor-version", "vs/1.2"))
    )
    assert connection.headers == {"Authorization": "Bearer synthetic", "editor-version": "vs/1.2"}
    assert connection.key_proof is None and connection.subscription
    assert handoff["github_proof"] not in repr(connection)
    post.assert_called_once()
    assert post.call_args.args == (f"https://{GATEWAY}/validate/github/websocket",)
    options = post.call_args.kwargs
    assert options["allow_redirects"] is False
    assert not {"data", "json", "params"} & options.keys()
    assert options["headers"] == {
        "Authorization": "Bearer synthetic",
        "x-request-id": "example-request",
        "x-neurwerk-operation": "websocket",
        "x-neurwerk-binding": "copilot",
        "x-neurwerk-authority": HOST,
        "x-neurwerk-policy-revision": "a" * 64,
        "x-neurwerk-attribution-revision": "c" * 64,
        "x-neurwerk-ws-proof": handoff["github_proof"],
        "x-neurwerk-destination": COPILOT_SUBSCRIPTION,
    }
    for destination in (None, EXPLICIT, "native-model", "remote/github/copilot/missing"):
        with pytest.raises(GatewayPolicyError):
            await admission.revalidate(connection, destination=destination)
    with pytest.raises(GatewayPolicyError):
        connection.envelope.resolve_model("provider-chat")
    post.assert_called_once()
    resolved = connection.envelope.resolve_model("native-model")
    await admission.revalidate(connection, destination=resolved.dispatch_destination_id)
    assert post.call_count == 2 and post.call_args.kwargs == options


async def test_http_github_admission_cannot_enter_socket_inspection(engine_client):
    envelope, headers, payload = github_turn()
    handler = StreamHandler(engine_client)
    await handler.handle(header_request(headers, policy=envelope))
    assert handler.admission is not None
    assert handler.admission.resolve_model(payload["model"]).destination_id == COPILOT_SUBSCRIPTION
    with (
        patch.object(engine_client, "analyze_request", wraps=engine_client.analyze_request) as scan,
        pytest.raises(GatewayPolicyError) as denied,
    ):
        await inspect_websocket_request(
            handler, payload, inherited_sources=[], session_id="gateway"
        )
    assert denied.value.code == "invalid_request"
    scan.assert_not_awaited()


async def test_provider_only_requires_separate_catalog_opt_in(github, bridge, engine_client):
    admission, handoff, request, file = github
    post, response = bridge
    provider = {
        "identity_mode": "provider",
        "principal_id": ACCOUNT,
        "permissions": ["llm:invoke", f"model:{EXPLICIT}:invoke"],
    }
    handoff["request_context"].update(provider)
    response.headers[AUTH] = _projection(**provider)
    with pytest.raises(GatewayPolicyError):
        await admission.accept(request())
    post.assert_not_called()
    catalog = json.loads(file.read_text())
    catalog["bindings"][BINDING]["github_socket"]["mode"] = "provider"
    file.write_text(json.dumps(catalog))
    connection = await admission.accept(request())
    assert connection.envelope.request_context.principal_id == ACCOUNT
    post.assert_called_once()
    assert post.call_args.kwargs["headers"]["x-neurwerk-destination"] == EXPLICIT
    handler = StreamHandler(engine_client)
    handler.admission = connection.envelope
    handler.destination_policy = connection.envelope.destination_policy
    handler.request_headers[":path"] = connection.path
    await admission.revalidate(connection, destination=EXPLICIT)
    approved = await inspect_websocket_request(
        handler,
        {"model": "provider-chat", "input": "Jane Doe"},
        inherited_sources=[],
        session_id="gateway",
    )
    assert approved["input"] == REVERSIBLE_TOKEN and "Jane Doe" not in str(approved)


@pytest.mark.parametrize(
    "change",
    [
        {"provider_id": "openai"},
        {"upstream_authority": "api.githubcopilot.com"},  # valid key binding, no GitHub scope
        {"operation_id": "exchange"},
        {"policy_revision": "d" * 64},
        {"permissions": ["llm:invoke"]},
        {"provider_credential_source": "global"},
    ],
)
async def test_no_bridge_call_for_wrong_binding_or_empty_grant_intersection(github, bridge, change):
    admission, handoff, request, _ = github
    handoff["request_context"].update(change)
    with pytest.raises(GatewayPolicyError):
        await admission.accept(request())
    bridge[0].assert_not_called()


@pytest.mark.parametrize("case", ["billing", "profile", "credential", "revision", "url", "http"])
async def test_catalog_must_pin_inspected_subscription_and_https(github, bridge, case):
    admission, _, request, file = github
    catalog = json.loads(file.read_text())
    binding = catalog["bindings"][BINDING]
    if case == "billing":
        binding["subscription"] = False
    elif case == "profile":
        binding["model_bindings"][COPILOT_SUBSCRIPTION]["allowed_profiles"] = [
            "github-copilot-chat-v1"
        ]
    elif case == "credential":
        binding["credential_sources"][COPILOT_SUBSCRIPTION] = ["global"]
    elif case == "revision":
        del binding["github_socket"]["attribution_revision"]
    elif case == "url":
        binding["github_socket"]["url"] = "https://other.invalid"
    else:
        admission = WebSocketAdmission(
            WebSocketSettings(bindings_file=str(file), gateway_url="ws://127.0.0.1:8083")
        )
    file.write_text(json.dumps(catalog))
    with pytest.raises(GatewayPolicyError):
        await admission.accept(request())
    bridge[0].assert_not_called()


async def test_github_proof_never_authorizes_jwt_or_key(ws_upgrade, bridge):
    admission, handoff, request, _ = ws_upgrade
    handoff["github_proof"] = _proof(int(time.time()))
    with pytest.raises(GatewayPolicyError):
        await admission.accept(request())
    _key_handoff(handoff)
    with pytest.raises(GatewayPolicyError):
        await admission.accept(request())
    handoff["key_proof"] = handoff.pop("github_proof")
    with pytest.raises(GatewayPolicyError):
        await admission.accept(request())
    bridge[0].assert_not_called()


@pytest.mark.parametrize(
    "field", ["Authorization", "x-request-id", "x-neurwerk-attribution-revision"]
)
async def test_bridge_denial_for_another_credential_connection_or_client(github, bridge, field):
    admission, handoff, request, file = github
    post, response = bridge
    if field == "Authorization":
        changed = "Bearer rotated"
        upgrade = request((field, changed), auth=False)
    elif field == "x-request-id":
        changed = "another-connection"
        handoff["request_context"]["request_id"] = changed
        upgrade = request()
    else:
        changed = "e" * 64
        catalog = json.loads(file.read_text())
        catalog["bindings"][BINDING]["github_socket"]["attribution_revision"] = changed
        file.write_text(json.dumps(catalog))
        upgrade = request()
    response.status = 403
    with pytest.raises(GatewayPolicyError):
        await admission.accept(upgrade)
    post.assert_called_once()
    assert post.call_args.kwargs["headers"][field] == changed


async def test_rejects_mixed_untrusted_and_out_of_window_proofs(github, bridge):
    admission, handoff, request, _ = github
    now = int(time.time())
    for change in (
        {"key_proof": f"{now + 60}." + "a" * 64},
        {"app_id": "agentgateway", "expires_at": now + 60},
        {"attribution_revision": "c" * 64},
        {"github_proof": None},
        {"github_proof": f"{now + 60}." + "a" * 64},
        {"github_proof": _proof(now + 60)},
        {"github_proof": _proof(now - 300)},
        {"github_proof": _proof(now, 301)},
    ):
        with patch.dict(handoff, change), pytest.raises(GatewayPolicyError):
            await admission.accept(request())
    with pytest.raises(GatewayPolicyError):
        await admission.accept(request(("x-neurwerk-ws-proof", handoff["github_proof"])))
    bridge[0].assert_not_called()


@pytest.mark.parametrize(
    "change",
    [
        {"contract_version": 2.0},
        {"identity_source": "neurwerk-api-key"},
        {"identity_assurance": "authenticated"},
        {"identity_mode": "provider"},
        {"principal_id": "other-user"},
        {"client_user_id": "gh:v1:" + "d" * 64},
        {"permissions": ["llm:invoke"]},
        {"permissions": [*GRANTS, f"model:{EXPLICIT}:invoke"]},
        {"credential_id": "other-key"},
        {"groups": ["extra"]},
        {"unexpected": True},
    ],
)
async def test_successful_refresh_cannot_rebind_identity_or_grants(github, bridge, change):
    admission, _, request, _ = github
    connection = await admission.accept(request())
    bridge[1].headers[AUTH] = _projection(**change)
    with pytest.raises(GatewayPolicyError):
        await admission.revalidate(connection, destination=COPILOT_SUBSCRIPTION)


async def test_no_upgrade_without_one_bounded_empty_correlated_decision(github, bridge):
    admission, _, request, _ = github
    post, response = bridge
    for name, value in (
        (AUTH.upper(), _projection()),
        ("X-Request-ID", "example-request"),
        ("x-neurwerk-ws-proof", _proof(int(time.time()))),
        ("Transfer-Encoding", "chunked"),
        ("Content-Encoding", "gzip"),
    ):
        with patch.object(response, "headers", response.headers.copy()):
            response.headers.add(name, value)
            with pytest.raises(GatewayPolicyError):
                await admission.accept(request())
    for name, value in (
        ("Content-Length", "1"),
        ("x-request-id", "other"),
        (AUTH, ""),
        (AUTH, " " * 65536 + _projection()),
        (AUTH, '{"groups":[],' + _projection()[1:]),
    ):
        with patch.object(response, "headers", response.headers.copy()):
            response.headers[name] = value
            with pytest.raises(GatewayPolicyError):
                await admission.accept(request())
    for status in (204, 307, 403, 503):
        with patch.object(response, "status", status), pytest.raises(GatewayPolicyError):
            await admission.accept(request())
    post.side_effect = TimeoutError
    with pytest.raises(GatewayPolicyError):
        await admission.accept(request())


async def test_used_proof_cannot_reconnect_race_or_be_evicted_early(github, bridge, monkeypatch):
    admission, handoff, request, _ = github
    results = await asyncio.gather(
        admission.accept(request()), admission.accept(request()), return_exceptions=True
    )
    assert sum(isinstance(result, GatewayPolicyError) for result in results) == 1
    (connection,) = [result for result in results if not isinstance(result, BaseException)]
    with pytest.raises(GatewayPolicyError):
        await admission.accept(request())
    monkeypatch.setattr(websocket_admission, "_MAX_GITHUB_PROOFS", 1)
    with (
        patch.dict(handoff, github_proof=_proof(int(connection.expires_at) - 301)),
        pytest.raises(GatewayPolicyError),
    ):
        await admission.accept(request())
    with pytest.raises(GatewayPolicyError):
        await admission.accept(request())
    bridge[0].assert_called_once()
    with patch.object(websocket_admission, "time") as clock:
        clock.time.return_value = connection.expires_at
        with pytest.raises(GatewayPolicyError):
            await admission.revalidate(connection, destination=COPILOT_SUBSCRIPTION)
        handoff["github_proof"] = _proof(int(connection.expires_at))
        await admission.accept(request())
    assert bridge[0].call_count == 2


@pytest.mark.parametrize(
    ("deny_at", "scans", "upgrades", "sent"),
    [(2, 0, 0, 0), (3, 1, 0, 0), (4, 1, 1, 0), (7, 2, 1, 2)],
)
async def test_each_create_requires_fresh_authorization_and_one_outcome(
    github, bridge, engine_client, unused_tcp_port, caplog, deny_at, scans, upgrades, sent
):
    admission, handoff, _, file = github
    post, response = bridge
    grants = [*GRANTS, f"model:{EXPLICIT}:invoke"]
    handoff["request_context"]["permissions"] = grants
    response.headers[AUTH] = _projection(permissions=grants)
    events = []
    caplog.set_level("INFO", logger="agentgateway_extproc.lib.operation_events")

    def authorize(*_, **kwargs):
        events.append(kwargs["headers"]["x-neurwerk-destination"])
        if post.call_count == deny_at:
            response.status = 503 if deny_at == 2 else 403
        return post.return_value

    post.side_effect = authorize
    server = _ws_gateway("github", handoff, file, events, asyncio.Event())
    async with server, ClientSession(trust_env=False) as client, asyncio.timeout(10):
        settings = Settings(
            websocket=WebSocketSettings(
                enabled=True,
                port=unused_tcp_port,
                bindings_file=str(file),
                gateway_url=f"ws://127.0.0.1:{server.port}",
            )
        )
        listener = WebSocketListener(
            settings,
            engine_client,
            DoclingClient(settings.docling),
            NoticePreferencesClient(settings.notice_preferences),
        )
        # The provider is loopback; admission uses the independently mocked HTTPS peer.
        listener.admission = admission
        headers = {
            "x-neurwerk-ws-context": json.dumps(handoff),
            "Authorization": "Bearer " + "x" * 32,
        }
        url = f"ws://127.0.0.1:{unused_tcp_port}/responses"
        create = {"type": "response.create", "model": "provider-chat", "input": "Jane Doe"}
        with patch.object(
            engine_client, "analyze_request", wraps=engine_client.analyze_request
        ) as scan:
            try:
                await listener.start()
                async with client.ws_connect(url, headers=headers) as socket:
                    for turn in range(sent + 1):
                        await socket.send_json(create)
                        expected = "server_error" if turn < sent else "operation_rejected"
                        assert (await socket.receive_json())["error"]["code"] == expected
            finally:
                await listener.close()
            assert scan.await_count == scans
    assert events.count("upgrade") == upgrades and events.count("message") == sent
    assert events[0] == COPILOT_SUBSCRIPTION
    assert events.count(EXPLICIT) == deny_at - 1
    _check_dispatch_log(HOST, events, caplog, handoff)
    assert handoff["github_proof"] not in caplog.text and ACCOUNT not in caplog.text
    audit = [
        json.loads(record.message)
        for record in caplog.records
        if record.name == "agentgateway_extproc.lib.operation_events"
    ]
    assert len(audit) == sent + 2 and audit[0]["outcome"] == "accepted"
    assert len({row["id"] for row in audit[1:]}) == sent + 1
    for row in audit[1:-1]:
        assert row["inspection"] == "masked"
        usage = row["studio_websocket"]
        assert usage["id"] == row["id"] and usage["dimensions"]["destination_id"] == EXPLICIT
        assert usage["dimensions"]["principal_id"] == "example-subject"
    denied = audit[-1]
    assert denied["stage"] == "revalidation" and denied["dispatched"] is False
    assert denied["outcome"] == "permission_denied" and "studio_websocket" not in denied


@pytest.mark.parametrize("change", ["catalog", "expiry"])
async def test_inflight_policy_or_expiry_change_voids_bridge_approval(github, bridge, change):
    admission, _, request, file = github
    connection = await admission.accept(request())
    with patch.object(websocket_admission, "time") as clock:
        clock.time.return_value = time.time()

        async def change_during_check(*_):
            if change == "catalog":
                file.write_text(file.read_text() + "\n")
            else:
                clock.time.return_value = connection.expires_at

        bridge[0].return_value.__aexit__.side_effect = change_during_check
        with pytest.raises(GatewayPolicyError):
            await admission.revalidate(connection, destination=COPILOT_SUBSCRIPTION)
    assert bridge[0].call_count == 2
