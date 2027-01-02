"""Test trusted destination dispatch and the narrowed MCP transport contract."""

from __future__ import annotations

import asyncio
import gzip
import json
import logging
import time
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, patch
from uuid import UUID

import pytest
from aiohttp import ClientConnectionError, ClientSession, WSMsgType, web
from aiohttp.test_utils import TestServer as ProviderServer
from aiohttp.test_utils import make_mocked_request
from pydantic import ValidationError

from agentgateway_extproc.config.client_profiles import ClientProfiles
from agentgateway_extproc.config.settings import MEBIBYTE, Settings, WebSocketSettings
from agentgateway_extproc.controllers.grpc_servicer import ExtProcServicer
from agentgateway_extproc.controllers.websocket import WebSocketListener
from agentgateway_extproc.gen import ext_proc_pb2
from agentgateway_extproc.lib import operation_events
from agentgateway_extproc.lib.docling import DoclingClient
from agentgateway_extproc.lib.notice.preferences import NoticePreferencesClient
from agentgateway_extproc.lib.pipeline.conversation import ConversationState
from agentgateway_extproc.lib.pipeline.mcp import (
    MCP_PROTOCOL_VERSION,
    McpHeaderContext,
    McpProtocolError,
    parse_mcp_message,
)
from agentgateway_extproc.lib.pipeline.mcp_sources import collect_sources, source_marker
from agentgateway_extproc.lib.pipeline.stream_handler import StreamHandler
from agentgateway_extproc.lib.session import make_session_key
from agentgateway_extproc.lib.websocket_admission import WebSocketAdmission
from agentgateway_extproc.models.admission import COPILOT_SUBSCRIPTION
from agentgateway_extproc.models.destination import (
    McpDestinationPolicy,
    ModelDestinationPolicy,
)
from agentgateway_extproc.models.engine import EngineMcpRequest
from agentgateway_extproc.models.exceptions import (
    GatewayPolicyError,
    InvalidEngineReplyError,
    InvalidReversalError,
    TrustedMetadataError,
)

from .conftest import (
    MODEL_POLICY,
    REVERSIBLE_TOKEN,
    add_policy,
    body_request,
    header_request,
    mcp_headers,
    mcp_policy,
    request_json,
    response_body,
    response_headers,
)
from .openai_fixtures import stream_events
from .test_mcp_modern import modern_headers, modern_request


@pytest.mark.parametrize(
    "origin",
    ["ws://gateway:8083", "ws://localhost:8083", "ws://192.0.2.1:8083", "ws://127.0.0.1.test:8083"],
)
def test_ws_gateway_rejects_plaintext_non_loopback(origin):
    with pytest.raises(ValidationError):
        WebSocketSettings(gateway_url=origin)


@pytest.mark.parametrize(
    "origin",
    [
        "wss://infra-agentgateway-gateway.infra-agentgateway.svc.cluster.local:8083",
        "ws://127.0.0.1:8083",
        "ws://[::1]:8083",
    ],
)
def test_ws_gateway_accepts_secure_service_and_loopback(origin):
    assert WebSocketSettings(gateway_url=origin).gateway_url == origin


@pytest.fixture
def ws_upgrade(tmp_path):
    envelope = json.loads((Path(__file__).parent / "fixtures/admission-v6.json").read_text())
    context = envelope["request_context"]
    prefix = "/override/bindings/openai-api"
    context.update(
        protocol_profile="openai-responses-v1", api_path_prefix=prefix, policy_revision="a" * 64
    )
    context["permissions"].extend(["model:other:invoke", "provider:openai:global-use"])
    policy = envelope["destination_policy"]
    del policy["principal_id"]
    for modes in policy.values():
        if isinstance(modes, dict):
            modes["other"] = modes["example-chat"]
    models = envelope["model_bindings"]
    models["other"] = models["example-chat"] | {
        "upstream_model": "other-alias",
        "required_permissions": ["llm:invoke", "model:other:invoke"],
    }
    path = prefix + "/v1/responses"
    binding = {
        "provider_id": "openai",
        "protocol_profile": context["protocol_profile"],
        "paths": {"api:override": path, "api:global": path.removeprefix("/override")},
        "destination_policy": policy,
        "model_bindings": models,
        "reroute_targets": {},
        "credential_sources": {"example-chat": ["override"], "other": ["global"]},
        "subscription": False,
        "upstream_authority": None,
    }
    file = tmp_path / "bindings.json"
    file.write_text(
        json.dumps(
            {"policy_revision": context["policy_revision"], "bindings": {"openai-api": binding}}
        )
    )
    handoff = {"request_context": context, "app_id": "agentgateway", "expires_at": time.time() + 60}

    def request(*extra, method="GET", suffix="", auth=True):
        headers = [
            ("Upgrade", "websocket"),
            ("Connection", "Upgrade"),
            ("Sec-WebSocket-Version", "13"),
            ("Sec-WebSocket-Key", "dGhlIHNhbXBsZSBub25jZQ=="),
            ("x-neurwerk-ws-context", json.dumps(handoff)),
            *extra,
        ]
        if auth:
            headers.append(("Authorization", "Bearer synthetic"))
        path = (context.get("api_path_prefix") or "") + "/v1/responses"
        if context["provider_id"] == "github-copilot":
            path = "/responses"
        return make_mocked_request(method, path + suffix, headers)

    return WebSocketAdmission(WebSocketSettings(bindings_file=str(file))), handoff, request, file


async def test_ws_mode_applies_to_aliases_and_drops_untrusted_headers(ws_upgrade):
    admission, handoff, request, _ = ws_upgrade
    connection = await admission.accept(request(("X-Auth-App", "spoof"), ("X-Session-ID", "other")))
    assert connection.headers == {"Authorization": "Bearer synthetic"}
    assert connection.app_id == "agentgateway"
    assert connection.envelope.resolve_model("example-chat").resolved_model == "provider-chat"
    assert connection.envelope.resolve_model("example-chat").billing_classification == "unknown"
    with pytest.raises(GatewayPolicyError):
        connection.envelope.resolve_model("other-alias")
    context = handoff["request_context"]
    context.update(provider_credential_source="global", api_path_prefix="/bindings/openai-api")
    with pytest.raises(GatewayPolicyError):
        await admission.accept(request())
    connection = await admission.accept(request(auth=False))
    assert connection.headers == {}
    assert connection.envelope.resolve_model("other-alias").destination_id == "other"
    assert connection.envelope.resolve_model("other-alias").billing_classification == "global_api"
    with pytest.raises(GatewayPolicyError):
        connection.envelope.resolve_model("provider-chat")
    context["permissions"].remove("provider:openai:global-use")
    with pytest.raises(GatewayPolicyError):
        await admission.accept(request(auth=False))


@pytest.mark.parametrize("failure", ["missing", "malformed", "stale"])
async def test_ws_listener_rejects_invalid_projection_before_listening(
    ws_upgrade, client_profiles, engine_client, unused_tcp_port, failure
):
    _, _, _, file = ws_upgrade
    websocket = WebSocketSettings(
        enabled=True,
        port=unused_tcp_port,
        bindings_file=str(file),
        gateway_url="ws://127.0.0.1:8083",
    )
    if failure == "stale":
        client_profiles["policyRevision"] = "b" * 64
        settings = Settings(
            client_profiles=ClientProfiles.model_validate(client_profiles),
            client_policy_revision="b" * 64,
            websocket=websocket,
        )
    else:
        settings = Settings(websocket=websocket)
        if failure == "missing":
            file.unlink()
        else:
            file.write_text("{}")
    listener = WebSocketListener(
        settings,
        engine_client,
        DoclingClient(settings.docling),
        NoticePreferencesClient(settings.notice_preferences),
    )
    try:
        with pytest.raises(GatewayPolicyError):
            await listener.start()
        assert not listener.ready
    finally:
        await listener.close()


async def test_ws_generic_upgrade_rejects_mixed_revisions(ws_upgrade, client_profiles):
    _, handoff, request, file = ws_upgrade
    admission = WebSocketAdmission(
        WebSocketSettings(bindings_file=str(file)),
        profiles=ClientProfiles.model_validate(client_profiles),
    )
    await admission.accept(request())
    handoff["request_context"]["policy_revision"] = "b" * 64
    file.write_text(json.dumps(json.loads(file.read_text()) | {"policy_revision": "b" * 64}))
    with pytest.raises(GatewayPolicyError):
        await admission.accept(request())


async def test_ws_rechecks_expiry_and_exact_policy_after_inspection(ws_upgrade):
    admission, handoff, request, file = ws_upgrade
    connection = await admission.accept(request())
    await admission.revalidate(connection)
    with (
        patch.object(time, "time", return_value=handoff["expires_at"]),
        pytest.raises(GatewayPolicyError),
    ):
        await admission.revalidate(connection)
    file.write_text(file.read_text().replace("provider-chat", "different-provider-model"))
    with pytest.raises(GatewayPolicyError):
        await admission.revalidate(connection)


def _key_handoff(handoff):
    handoff["request_context"].update(
        credential_context_version="1", credential_kind="personal", credential_id="synthetic-key"
    )
    handoff.update(app_id=None, expires_at=None, key_proof=f"{int(time.time()) + 60}." + "a" * 64)


def _copilot_origins(handoff, file, host):
    _key_handoff(handoff)
    context = handoff["request_context"]
    context.pop("api_path_prefix")
    context.update(
        entry_mode="forward_proxy",
        provider_id="github-copilot",
        binding_id="copilot",
        protocol_profile="github-copilot-responses-v1",
        upstream_authority=host,
        permissions=["llm:invoke", f"model:{COPILOT_SUBSCRIPTION}:invoke"],
    )
    catalog = json.loads(file.read_text().replace("other", COPILOT_SUBSCRIPTION))
    binding = catalog["bindings"].pop("openai-api")
    binding.update(
        provider_id=context["provider_id"],
        protocol_profile=context["protocol_profile"],
        paths={"forward_proxy:override": "/responses"},
        subscription=True,
    )
    binding["model_bindings"][COPILOT_SUBSCRIPTION]["upstream_model"] = COPILOT_SUBSCRIPTION
    binding["credential_sources"][COPILOT_SUBSCRIPTION] = ["override"]
    for origin in ("api.githubcopilot.com", "api.business.githubcopilot.com"):
        catalog["bindings"][f"copilot:{origin}"] = binding | {"upstream_authority": origin}
    file.write_text(json.dumps(catalog))


async def test_ws_copilot_negotiation_uses_provider_revision_not_client_identity(
    ws_upgrade, client_profiles
):
    _, handoff, request, file = ws_upgrade
    _copilot_origins(handoff, file, "api.business.githubcopilot.com")

    def admission():
        return WebSocketAdmission(
            WebSocketSettings(bindings_file=str(file)),
            profiles=ClientProfiles.model_validate(client_profiles),
        )

    vs = ("Editor-Version", "VS/Lab/1.2.3")
    session = ("X-Client-Session-Id", "discard")
    connection = await admission().accept(request(vs, session))
    assert connection.headers == {
        "Authorization": "Bearer synthetic",
        "editor-version": vs[1],
    }
    editor = ("Editor-Version", "unrecognized/1.0")
    integration = ("Copilot-Integration-Id", "unknown")
    sdk = ("Copilot-Integration-Id", "visualstudio-chat")
    for hints in (
        (),
        (editor,),
        (integration,),
        (editor, integration, ("Editor-Plugin-Version", "plugin/3.1+preview")),
        (vs, ("Copilot-Integration-Id", "vscode-chat")),
        (("Editor-Version", "copilot/1.0.104-3"), sdk),
        (("Editor-Version", "copilot/4.0-rc.2"), sdk),
    ):
        base = await admission().accept(request(*hints, session, ("X-Extra-Client", "discard")))
        assert base.headers == {
            "Authorization": "Bearer synthetic",
            **{name.lower(): value for name, value in hints},
        }
    for extra in (
        (("Editor-Version", "unbounded/" + "x" * 256),),
        (("Editor-Plugin-Version", "client/1 private"),),
        (("Copilot-Integration-Id", "invalid,id"),),
        (("X-GitHub-Api-Version", "bad"),),
        (vs, vs),
        (vs, session, session),
    ):
        with pytest.raises(GatewayPolicyError):
            await admission().accept(request(*extra))
    client_profiles["policyRevision"] = "b" * 64
    with pytest.raises(GatewayPolicyError):
        await admission().accept(request(vs))
    client_profiles["policyRevision"] = "a" * 64
    client_profiles["clients"] = []
    assert (await admission().accept(request(vs, session))).headers == connection.headers
    client_profiles["apiVersionPattern"] = "(?i)^2025-01-01$"
    controls = {
        "OpenAI-Beta": "responses_websockets=2026-02-23",
        "openai-intent": "conversation-panel",
        "x-initiator": "user",
        "x-github-api-version": "2025-01-01",
    }
    upgrade = request(
        *controls.items(),
        ("X-Interaction-Type", "conversation-panel"),
        ("X-Policy-Id", "nil"),
        ("Copilot-Language-Server-Version", "1.2.3"),
    )
    assert (await admission().accept(upgrade)).headers == {
        "Authorization": "Bearer synthetic",
        **controls,
    }
    client_profiles["clients"] = [{"discardHeaders": ["x-api-key"]}]
    with pytest.raises(ValidationError):
        admission()


async def test_ws_copilot_origin_and_explicit_grants(ws_upgrade):
    admission, handoff, request, file = ws_upgrade
    host = "api.business.githubcopilot.com"
    _copilot_origins(handoff, file, host)
    context = handoff["request_context"]
    for invalid in (None, "api.individual.githubcopilot.com", "other.invalid"):
        with patch.dict(context, upstream_authority=invalid), pytest.raises(GatewayPolicyError):
            await admission.accept(request())
    connection = await admission.accept(
        request(("Editor-Version", "VS/Lab/1.2.3"), ("X-Client-Session-Id", "discard"))
    )
    assert connection.headers == {"Authorization": "Bearer synthetic"}
    selected = connection.envelope.resolve_model("model-x")
    assert selected.resolved_model == "model-x"
    assert selected.billing_classification == "subscription"
    with pytest.raises(GatewayPolicyError) as denied:
        connection.envelope.resolve_model("provider-chat")
    assert denied.value.code == "permission_denied"
    context["permissions"].append("model:example-chat:invoke")
    catalog = json.loads(file.read_text())
    binding = catalog["bindings"][f"copilot:{host}"]
    binding["model_bindings"]["example-chat"]["allowed_profiles"] = ["github-copilot-chat-v1"]
    file.write_text(json.dumps(catalog))
    with pytest.raises(GatewayPolicyError):
        await admission.revalidate(connection)
    connection = await admission.accept(request())
    with pytest.raises(GatewayPolicyError) as unsupported:
        connection.envelope.resolve_model("provider-chat")
    assert unsupported.value.code == "unsupported_feature"
    binding["upstream_authority"] = "api.githubcopilot.com"
    file.write_text(json.dumps(catalog))
    with pytest.raises(GatewayPolicyError):
        await admission.accept(request())


_STREAM_CASES = {"turns", "disconnect", "cancel", "failed", "incomplete", "bad_total"}


async def _reply_to_create(socket, case, events):
    if case not in _STREAM_CASES:
        if case == "key_reuse_revoked":
            events.append("revoked")
        event = '{"type":"error","sequence_number":0,"message":"private-provider-error"}'
        await socket.send_str(event.ljust(1024 + (case == "response_over")))
        return
    turn = events.count("message")
    start, *_, end = stream_events("responses", empty_terminal=True)
    start["response"].update(id=f"private-{turn}", usage={"total_tokens": 999})
    await socket.send_json(start)
    if case in {"disconnect", "cancel"}:
        return
    response = end["response"]
    response["id"] = start["response"]["id"]
    usage = response["usage"]
    usage["input_tokens_details"].update(cached_tokens=7, cache_write_tokens=3)
    usage["output_tokens_details"]["reasoning_tokens"] = 4
    if turn == 3:
        response["usage"] = None
    elif case == "bad_total":
        usage["total_tokens"] += 1
    elif case in {"failed", "incomplete"}:
        end["type"] = f"response.{case}"
        response["status"] = case
        if case == "failed":
            response["error"] = {"code": "processing_error", "message": "private-provider-error"}
        else:
            response["incomplete_details"] = {"reason": "max_output_tokens"}
    await socket.send_json(end)


async def _exercise_turns(socket, create, case, key_allowed):
    if case not in _STREAM_CASES:
        await socket.send_str(create.ljust(5 * MEBIBYTE if case == "exact" else 1024))
        accepted = key_allowed or case == "exact"
        expected = "server_error" if accepted else "operation_rejected"
        assert (await socket.receive_json())["error"]["code"] == expected
        if key_allowed:
            await socket.send_str(create)
            expected = "operation_rejected" if case == "key_reuse_revoked" else expected
            assert (await socket.receive_json())["error"]["code"] == expected
        return
    for generate in [False, True, True] if case == "turns" else [True]:
        await socket.send_json(json.loads(create) | {"generate": generate})
        assert (await socket.receive_json())["type"] == "response.created"
        if case == "disconnect":
            await socket.close()
            return
        if case == "cancel":
            await socket.send_json({"type": "response.cancel"})
            assert (await socket.receive_json())["error"]["code"] == "operation_rejected"
        else:
            outcome = case if case in {"failed", "incomplete"} else "completed"
            assert (await socket.receive_json())["type"] == f"response.{outcome}"


def _ws_gateway(case, handoff, file, events):
    if case.startswith("key_"):
        _key_handoff(handoff)
        if case == "key_missing_grant":
            handoff["request_context"]["permissions"].remove("model:example-chat:invoke")
    elif case.endswith(".githubcopilot.com"):
        _copilot_origins(handoff, file, case)
        handoff["request_context"]["permissions"].append("model:example-chat:invoke")
        handoff["request_context"]["principal_id"] = (
            "different-employee" if case == "api.githubcopilot.com" else "example-subject"
        )

    async def refresh(check):
        context = handoff["request_context"]
        fields = ("request_id", "principal_id", "credential_kind", "credential_id", "permissions")
        expected = {name: context[name] for name in fields}
        expected["proof"] = handoff.get("key_proof")
        forbidden = {"authorization", "cookie", "x-neurwerk-ws-context", "proxy-authorization"}
        valid = (
            check.raw_path == "/validate/websocket"
            and check.content_type == "application/json"
            and not forbidden.intersection(name.lower() for name in check.headers)
            and await check.json() == expected
        )
        events.append("refresh" if valid else "unexpected")
        if case == "key_redirect":
            return web.Response(status=307, headers={"Location": "/other"})
        status = {"key_denied": 403, "key_unavailable": 503}.get(case, 204)
        return web.Response(status=403 if "revoked" in events else status)

    async def provider(upgrade):
        context = handoff["request_context"]
        path = f"/ws/{'a' * 64}/{context['binding_id']}/override"
        host = context.get("upstream_authority")
        if host:
            path += f"/{host}"
        valid = (
            upgrade.raw_path == path
            and len(upgrade.headers.get("Authorization", ""))
            == (32 if host else 16384) + len("Bearer ")
            and "x-neurwerk-ws-context" not in upgrade.headers
        )
        events.append("upgrade" if valid else "unexpected")
        if case == "key_revoked_during_upgrade":
            events.append("revoked")
        socket = web.WebSocketResponse()
        await socket.prepare(upgrade)
        async for message in socket:
            events.append("message")
            assert message.json()["model"] == "provider-chat"
            await _reply_to_create(socket, case, events)
        return socket

    app = web.Application()
    app.router.add_post("/{path:.*}", refresh)
    app.router.add_get("/{path:.*}", provider)
    return ProviderServer(app)


_TWO_KEY_CREATES = ["refresh", "upgrade", "refresh", "message", "refresh", "message"]


def _check_accounting(case, events, handoff, caplog):
    lines = [r.message for r in caplog.records if r.name == operation_events.__name__]
    for private in (
        "Jane Doe",
        "private-",
        "Bearer",
        "permissions",
        "msg_synthetic",
        "upstream_authority",
        handoff.get("key_proof") or "key_proof",
    ):
        assert private not in "".join(lines)
    records = [json.loads(line) for line in lines]
    denials = [r["grant_denial"] for r in records if r["event"] == "grant_denial"]
    if case == "key_missing_grant":
        (denial,) = denials
        assert denial["principal_id"] == handoff["request_context"]["principal_id"]
        assert denial["credential_id"] == "synthetic-key"
        assert denial["destination_id"] == "example-chat"
        assert denial["transport"] == "websocket"
        assert "provider-chat" not in str(denial)
        assert "stage=provider_create" not in caplog.text
    else:
        assert not denials
    rows = [r["studio_websocket"] for r in records if r["event"] == "websocket_operation"]
    expected = 2 if case == "turns" else events.count("message")
    assert len(rows) == len({row["id"] for row in rows}) == expected
    context = handoff["request_context"]
    for row in rows:
        key = UUID(row["id"])
        assert key.version == 4 and str(key) == row["id"]
        assert f"request_id={key} " in caplog.text
        assert datetime.fromisoformat(row["occurred_at"]).tzinfo == UTC
        assert type(row["duration_ms"]) is int and row["duration_ms"] >= 0
        dims = row["dimensions"]
        assert dims["transport"] == "websocket" and dims["principal_id"] == context["principal_id"]
        assert dims.get("app_id") == handoff["app_id"]
        assert dims.get("credential_id") == context["credential_id"]
        assert dims.get("credential_kind") == context["credential_kind"]
        assert dims["destination_id"] == "example-chat"
        assert dims["model"] == dims["resolved_model"] == "provider-chat"
        if case.endswith(".githubcopilot.com"):
            assert dims["billing_classification"] == "subscription"
    if case in _STREAM_CASES:
        _check_stream_evidence(case, rows)


def _check_stream_evidence(case, rows):
    interrupted = case in {"disconnect", "cancel"}
    for index, row in enumerate(rows):
        assert row["delivery"] == ("partial" if interrupted else "written")
        assert row["validation"] == ("unknown" if interrupted else "accepted")
        outcome = case if case in {"failed", "incomplete"} else "completed"
        assert row["provider_outcome"] == ("unknown" if interrupted else outcome)
        counters = {name: value for name, value in row.items() if name.endswith("_tokens")}
        if interrupted or index or case == "bad_total":
            assert row["usage_evidence"] == "unavailable" and not counters
        else:
            assert row["usage_evidence"] == "validated"
            assert counters == {
                "input_tokens": 20,
                "output_tokens": 10,
                "total_tokens": 30,
                "cache_read_tokens": 7,
                "cache_write_tokens": 3,
                "reasoning_tokens": 4,
            }


async def _check_capture(case, capture, records, handoff):
    await asyncio.gather(*capture.tasks)
    if case != "api.business.githubcopilot.com":
        assert not records and not capture.issued
        return
    assert sorted(row["sequence"] for row in records) == [1, 2]
    for row in records:
        assert row["transport"] == "websocket" and row["body"]["input"] == "Jane Doe"
        assert [event["stage"] for event in row["events"]] == ["transformed", "provider", "client"]
        transformed, upstream, downstream = [event["data"] for event in row["events"]]
        assert "Jane Doe" not in str(transformed)
        assert upstream["message"] == "private-provider-error"
        assert "private-provider-error" not in str(downstream)
        assert handoff["key_proof"] not in str(row) and "synthetic-key" not in str(row)


@pytest.mark.parametrize(
    ("case", "expected_events"),
    [
        ("changed", []),
        ("exact", ["upgrade", "message"]),
        ("turns", ["upgrade", "message", "message", "message"]),
        *((case, ["upgrade", "message"]) for case in sorted(_STREAM_CASES - {"turns"})),
        ("request_over", []),
        ("upload_over", []),
        ("response_over", ["upgrade", "message"]),
        ("key_allowed", _TWO_KEY_CREATES),
        ("key_denied", ["refresh"]),
        ("key_missing_grant", []),
        ("key_unavailable", ["refresh"]),
        ("key_redirect", ["refresh"]),
        ("key_revoked_after_scan", ["revoked", "refresh"]),
        ("key_revoked_during_upgrade", ["refresh", "upgrade", "revoked", "refresh"]),
        ("key_reuse_revoked", ["refresh", "upgrade", "refresh", "message", "revoked", "refresh"]),
        ("api.githubcopilot.com", _TWO_KEY_CREATES),
        ("api.business.githubcopilot.com", _TWO_KEY_CREATES),
    ],
)
async def test_ws_listener_dispatch_boundary(
    ws_upgrade,
    engine_client,
    unused_tcp_port,
    monkeypatch,
    caplog,
    case,
    expected_events,
    capture_sink,
):
    _, handoff, request, file = ws_upgrade
    caplog.set_level(logging.DEBUG, logger="agentgateway_extproc")
    events = []
    prepare = ConversationState.prepare

    async def change_after_scan(state, handler, payload):
        operation = await prepare(state, handler, payload)
        if case == "changed":
            file.write_text(file.read_text() + "\n")
        else:
            events.append("revoked")
        return operation

    if case in {"changed", "key_revoked_after_scan"}:
        monkeypatch.setattr(ConversationState, "prepare", change_after_scan)

    server = _ws_gateway(case, handoff, file, events)
    copilot = case.endswith(".githubcopilot.com")
    capture, records = capture_sink("copilot")
    key_allowed = copilot or case in {"key_allowed", "key_reuse_revoked"}
    await server.start_server(max_field_size=17 * 1024)
    async with server, ClientSession() as client, asyncio.timeout(10):
        settings = Settings(
            log_level="DEBUG",
            request_capture_id=capture.scope.session if copilot else "",
            max_request_bytes=64 * MEBIBYTE if case in {"exact", "upload_over"} else 1024,
            grpc_max_receive_message_bytes=65 * MEBIBYTE,
            max_response_bytes=16_384 if case in _STREAM_CASES else 1024,
            websocket=WebSocketSettings(
                enabled=True,
                port=unused_tcp_port,
                bindings_file=str(file),
                gateway_url=f"ws://127.0.0.1:{server.port}",
            ),
        )
        listener = WebSocketListener(
            settings,
            engine_client,
            DoclingClient(settings.docling),
            NoticePreferencesClient(settings.notice_preferences),
        )
        url = f"ws://127.0.0.1:{unused_tcp_port}{request().raw_path}"
        context = json.dumps(handoff)
        headers = {
            "x-neurwerk-ws-context": "{" + context[1:].rjust(64 * 1024 - 1),
            "Authorization": "Bearer " + "x" * (32 if copilot else 16384),
        }
        try:
            await listener.start()
            if case == "exact":
                malformed = {"Authorization": "Bearer malformed-sentinel" + "x" * 70000}
                async with client.get(url, headers=malformed) as response:
                    assert response.status == 400
                    assert "malformed-sentinel" not in await response.text()
                    assert "malformed-sentinel" not in caplog.text
            async with client.ws_connect(url, headers=headers) as socket:
                model = (
                    "provider-chat" if copilot or case == "key_missing_grant" else "example-chat"
                )
                create = json.dumps(
                    {"type": "response.create", "model": model, "input": "Jane Doe"}
                )
                if case == "upload_over":
                    # The reader rejects the frame header before the writer finishes.
                    with suppress(ConnectionError, ClientConnectionError):
                        await socket.send_str(create.ljust(5 * MEBIBYTE + 1))
                    reply = await socket.receive()
                    assert reply.type in {WSMsgType.CLOSE, WSMsgType.CLOSED, WSMsgType.ERROR}
                elif case == "request_over":
                    await socket.send_str(create.ljust(1025))
                    reply = await socket.receive()
                    assert reply.type == WSMsgType.CLOSE and reply.data == 1009
                else:
                    await _exercise_turns(socket, create, case, key_allowed)
        finally:
            await listener.close()
    if case == "changed":
        assert file.read_text().endswith("\n")
    assert events == expected_events
    _check_accounting(case, events, handoff, caplog)
    await _check_capture(case, capture, records, handoff)
    if expected_events == _TWO_KEY_CREATES:
        assert "stage=client_create outcome=reused" in caplog.text
        assert caplog.text.count("stage=provider_create outcome=written") == 2
        terminals = [msg for msg in caplog.messages if "stage=provider_terminal" in msg]
        assert len(terminals) == 2
        assert all("outcome=error" in msg and "input_tokens=unknown" in msg for msg in terminals)
        assert caplog.text.count("stage=client_event outcome=written") == 2
        diagnostics = "".join(
            r.message for r in caplog.records if r.name != operation_events.__name__
        )
        assert handoff["request_context"]["principal_id"] not in diagnostics
        assert "synthetic-key" not in diagnostics
        assert all(
            value not in caplog.text
            for value in (
                "Jane Doe",
                "private-provider-error",
                headers["Authorization"],
                handoff["key_proof"],
            )
        )


@pytest.mark.parametrize(
    "change",
    [
        {"policy_revision": "old"},
        {"operation_id": "other"},
        {"provider_id": "other"},
        {"permissions": ["model:example-chat:invoke"]},
        {"credential_context_version": "1", "credential_kind": "personal", "credential_id": "key"},
    ],
)
async def test_ws_denies_unbound_context_and_mixed_identity(ws_upgrade, change):
    admission, handoff, request, _ = ws_upgrade
    handoff["request_context"].update(change)
    with pytest.raises(GatewayPolicyError):
        await admission.accept(request())


async def test_ws_denies_forged_or_ambiguous_upgrades(ws_upgrade):
    admission, handoff, request, _ = ws_upgrade
    for invalid in (
        request(method="POST"),
        request(suffix="?model=other"),
        request(auth=False),
        request(("Authorization-Neurwerk", "Bearer platform")),
        request(("proxy-authorization", "Basic platform")),
        request(("x-neurwerk-ws-key-proof", "forged")),
        request(("authorization", "Bearer other")),
        request(("X-Neurwerk-WS-Context", json.dumps(handoff))),
    ):
        with pytest.raises(GatewayPolicyError):
            await admission.accept(invalid)
    for change in ({"expires_at": 0}, {"app_id": None}, {"permissions": ["llm:invoke"]}):
        with patch.dict(handoff, change), pytest.raises(GatewayPolicyError):
            await admission.accept(request())


async def test_ws_proxy_requires_bound_key_and_unexpired_proof(ws_upgrade):
    admission, handoff, request, file = ws_upgrade
    context = handoff["request_context"]
    catalog = json.loads(file.read_text())
    binding = catalog["bindings"]["openai-api"]
    binding["protocol_profile"] = context["protocol_profile"] = "openai-codex-responses-v1"
    path = "/backend-api/codex/responses"
    binding["paths"] = {"forward_proxy:override": path}
    file.write_text(json.dumps(catalog))
    headers = dict(request().headers)
    context["entry_mode"] = "forward_proxy"
    del context["api_path_prefix"]

    def proxy():
        return make_mocked_request(
            "GET", path, headers | {"x-neurwerk-ws-context": json.dumps(handoff)}
        )

    with pytest.raises(GatewayPolicyError):
        await admission.accept(proxy())
    _key_handoff(handoff)
    connection = await admission.accept(proxy())
    assert connection.envelope.destination_policy.credential_id == "synthetic-key"
    with patch.object(time, "time", return_value=connection.expires_at):
        with pytest.raises(GatewayPolicyError):
            await admission.revalidate(connection)
        with pytest.raises(GatewayPolicyError):
            await admission.accept(proxy())
    for proof in (None, "invalid"):
        handoff["key_proof"] = proof
        with pytest.raises(GatewayPolicyError):
            await admission.accept(proxy())


@pytest.mark.parametrize("pii_enabled", [False, True])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("compressed", [False, True])
async def test_mcp_trusted_source_survives_spoof_without_text_arguments(
    engine_client, pii_enabled, streaming, compressed
):
    policy = {**mcp_policy(pii_enabled=pii_enabled), "source_class": "MCP_TOOL_SALESFORCE"}
    handler = StreamHandler(engine_client)
    headers = {**mcp_headers(), "x-mcp-source-class": "MCP_TOOL_SPOOF"}
    await handler.handle(header_request(headers, policy=policy))
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "search", "arguments": {"count": 1}},
    }
    with patch.object(engine_client, "analyze_request", new_callable=AsyncMock) as analyze:
        await handler.handle(body_request(json.dumps(request).encode(), policy=policy))
        analyze.assert_not_awaited()
    text = "<NEURWERK_MCP_SOURCES> MCP_TOOL_BRAVE , MCP_TOOL_BRAVE </NEURWERK_MCP_SOURCES>business"
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {
            "source_class": "MCP_TOOL_SPOOF",
            "content": [
                {"type": "text", "text": text, "annotations": {"audience": ["assistant"]}},
                {"type": "image", "data": "aW1hZ2U=", "mimeType": "image/png"},
                {
                    "type": "resource",
                    "resource": {
                        "uri": "file:///data",
                        "text": source_marker(["MCP_TOOL_RESOURCE"]) + "original resource",
                    },
                },
                {"type": "text", "text": "second original text", "_meta": {"key": "value"}},
            ],
            "structuredContent": {
                "name": "unchanged",
                "nested": [source_marker(["MCP_TOOL_STRUCTURED"]) + "data"],
            },
            "_meta": {"key": "original metadata"},
        },
    }
    body = json.dumps(payload)
    if streaming:
        body = f"event: message\ndata: {body}\n\n"
    encoded = gzip.compress(body.encode()) if compressed else body.encode()
    await handler.handle(
        response_headers(
            "text/event-stream" if streaming else "application/json",
            "gzip" if compressed else None,
            policy=policy,
        )
    )
    response = await handler.handle(response_body(encoded, policy=policy))
    assert response is not None
    output = response.response_body.response.body_mutation.streamed_response.body.decode()
    restored = json.loads(output.split("data: ", 1)[1] if streaming else output)
    assert restored["result"]["content"] == [
        {
            "type": "text",
            "text": source_marker(
                [
                    "MCP_TOOL_BRAVE",
                    "MCP_TOOL_RESOURCE",
                    "MCP_TOOL_SALESFORCE",
                    "MCP_TOOL_STRUCTURED",
                ]
            ),
        },
        *payload["result"]["content"],
    ]
    assert {k: v for k, v in restored["result"].items() if k != "content"} == {
        k: v for k, v in payload["result"].items() if k != "content"
    }
    assert collect_sources([restored["result"]["content"][0]["text"]]) == [
        "MCP_TOOL_BRAVE",
        "MCP_TOOL_RESOURCE",
        "MCP_TOOL_SALESFORCE",
        "MCP_TOOL_STRUCTURED",
    ]


@pytest.mark.parametrize("content", [None, []])
async def test_empty_tool_result_has_source_block(engine_client, content):
    policy = mcp_policy(pii_enabled=False)
    handler = StreamHandler(engine_client)
    await handler.handle(header_request(mcp_headers(), policy=policy))
    await handler.handle(
        body_request(
            json.dumps(
                {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "empty"}}
            ).encode(),
            policy=policy,
        )
    )
    await handler.handle(response_headers("application/json", policy=policy))
    result = {} if content is None else {"content": content}
    response = await handler.handle(
        response_body(
            json.dumps({"jsonrpc": "2.0", "id": 1, "result": result}).encode(), policy=policy
        )
    )
    assert response is not None
    restored = json.loads(response.response_body.response.body_mutation.streamed_response.body)
    assert restored["result"] == {
        "content": [{"type": "text", "text": source_marker(["MCP_TOOL_DEFAULT"])}]
    }


async def test_tool_discovery_preserves_output_schema_and_response_bytes(engine_client):
    policy = mcp_policy(pii_enabled=False)
    handler = StreamHandler(engine_client)
    await handler.handle(header_request(mcp_headers(), policy=policy))
    await handler.handle(
        body_request(b'{"jsonrpc":"2.0","id":1,"method":"tools/list"}', policy=policy)
    )
    await handler.handle(response_headers("application/json", policy=policy))
    upstream = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "result": {
                "tools": [
                    {
                        "name": "lookup",
                        "inputSchema": {"type": "object"},
                        "outputSchema": {
                            "type": "object",
                            "properties": {"value": {"type": "string"}},
                            "required": ["value"],
                            "additionalProperties": False,
                        },
                    }
                ]
            },
        }
    ).encode()
    response = await handler.handle(response_body(upstream, policy=policy))
    assert response is not None
    assert response.response_body.response.body_mutation.streamed_response.body == upstream


@pytest.mark.parametrize("value", [None, "MCP_TOOL_", "mcp_tool_brave", "MCP_TOOL_" + "A" * 56])
def test_mcp_source_metadata_rejects_invalid_explicit_values(value):
    with pytest.raises(ValidationError):
        McpDestinationPolicy.model_validate({**mcp_policy(), "source_class": value}, strict=True)


def test_marker_malformed_fallback_and_union_limit():
    assert collect_sources(["<NEURWERK_MCP_SOURCES>bad</NEURWERK_MCP_SOURCES>"]) == [
        "MCP_TOOL_DEFAULT"
    ]
    assert collect_sources(["<NEURWERK_MCP_SOURCES>MCP_TOOL_BRAVE"]) == ["MCP_TOOL_DEFAULT"]
    markers = [source_marker([f"MCP_TOOL_{index}"]) for index in range(33)]
    with pytest.raises(GatewayPolicyError):
        collect_sources(markers)


@pytest.mark.parametrize("pii_enabled", [True, False])
@pytest.mark.parametrize(
    "version,method", [("2025-11-25", "tools/list"), ("2026-07-28", "server/discover")]
)
async def test_contextforge_injects_only_verified_account_and_preserves_mcp(
    engine_client, pii_enabled, version, method
) -> None:
    policy = {
        **mcp_policy(pii_enabled=pii_enabled),
        "contextforge": True,
        "account_email": "owner@example.test",
    }
    headers = mcp_headers() if version == "2025-11-25" else modern_headers(method)
    headers.update(
        {
            "X-ContextForge-Account-Email": "attacker@example.test",
            "x-contextforge-account-email": "another@example.test",
            "Authorization": "Bearer caller-token",
            "x-api-key": "caller-key",
            "x-agentgateway-auth-context": '{"account_email":"attacker@example.test"}',
            "cookie": "caller-session",
        }
    )
    handler = StreamHandler(engine_client)
    response = await handler.handle(header_request(headers, policy=policy))
    assert response is not None and response.HasField("request_headers")
    mutation = response.request_headers.response.header_mutation
    assert set(mutation.remove_headers) >= {
        "x-contextforge-account-email",
        "authorization",
        "x-api-key",
        "x-agentgateway-auth-context",
        "cookie",
    }
    assert len(mutation.set_headers) == 1
    injected = mutation.set_headers[0]
    assert injected.header.key == "x-contextforge-account-email"
    assert injected.header.value == "owner@example.test"
    assert injected.append_action == 2
    assert "authorization" not in handler.request_headers
    assert "x-contextforge-account-email" not in handler.request_headers
    assert handler.destination_policy is not None
    assert handler.destination_policy.principal_id == "principal-1"
    payload = (
        {"jsonrpc": "2.0", "id": 1, "method": method}
        if version == "2025-11-25"
        else modern_request(method)
    )
    with patch.object(engine_client, "analyze_request", new_callable=AsyncMock) as analyze:
        response = await handler.handle(body_request(json.dumps(payload).encode(), policy=policy))
    assert response is not None and response.HasField("request_body")
    analyze.assert_not_awaited()


@pytest.mark.parametrize(
    "email",
    [
        None,
        "",
        "not-email",
        "x@example.test\r\nx-admin: true",
        " owner@example.test",
        "a..b@example.test",
        "a@-bad.test",
        "a" * 65 + "@example.test",
        ["owner@example.test"],
    ],
)
async def test_contextforge_requires_trusted_account_not_caller_header(engine_client, email):
    policy = {**mcp_policy(), "contextforge": True, "account_email": email}

    async def requests():
        yield header_request(
            mcp_headers() | {"x-contextforge-account-email": "caller@example.test"}, policy=policy
        )
        pytest.fail("account-required rejection must stop before upstream dispatch")

    responses = [
        response async for response in ExtProcServicer(engine_client).Process(requests(), object())
    ]
    assert len(responses) == 1
    assert responses[0].immediate_response.status.code == 403
    error = json.loads(responses[0].immediate_response.body)["error"]
    assert error["code"] == "contextforge_account_required"
    assert "Connect your ContextForge account" in error["message"]


@pytest.mark.parametrize("mcp", [True, False])
@pytest.mark.parametrize("email", [None, "owner@example.test"])
async def test_non_contextforge_strips_account_header_without_injecting(engine_client, mcp, email):
    policy = {**(mcp_policy() if mcp else MODEL_POLICY), "account_email": email}
    headers = (mcp_headers() if mcp else {}) | {
        "X-ContextForge-Account-Email": "caller@example.test"
    }
    handler = StreamHandler(engine_client)
    response = await handler.handle(header_request(headers, policy=policy))
    assert response is not None and response.HasField("request_headers")
    mutation = response.request_headers.response.header_mutation
    assert "x-contextforge-account-email" in mutation.remove_headers
    assert not mutation.set_headers


async def test_contextforge_account_and_destination_cannot_change_midstream(engine_client):
    policy = {**mcp_policy(), "contextforge": True, "account_email": "owner@example.test"}
    handler = StreamHandler(engine_client)
    await handler.handle(header_request(mcp_headers(), policy=policy))
    with pytest.raises(TrustedMetadataError):
        await handler.handle(
            body_request(b"{}", policy=policy | {"account_email": "other@example.test"})
        )
    with pytest.raises(TrustedMetadataError):
        await handler.handle(body_request(b"{}", policy=policy | {"contextforge": False}))
    wrong_route = await StreamHandler(engine_client).handle(
        header_request(mcp_headers(destination_id="other"), policy=policy)
    )
    assert wrong_route is not None and wrong_route.immediate_response.status.code == 400


@pytest.mark.parametrize("method", ["POST", "GET", "DELETE"])
@pytest.mark.parametrize("destination_id", ["brave", "tools.example"])
@pytest.mark.parametrize("query", ["", "?codemode=false"])
async def test_mcp_canonical_route_preserves_internal_binding(
    engine_client, method, destination_id, query
):
    policy = mcp_policy() | {"destination_id": destination_id}
    handler = StreamHandler(engine_client)
    response = await handler.handle(
        header_request(
            mcp_headers(method=method, destination_id=destination_id)
            | {":path": f"/mcp/{destination_id}{query}"},
            end_of_stream=method != "POST",
            policy=policy,
        )
    )
    assert response is not None and response.HasField("request_headers")
    assert handler.admission is not None
    context = handler.admission.resolve_mcp()
    assert context.destination_id == destination_id
    assert context.binding_id == context.dispatch_binding_id == f"mcp-{destination_id}"


@pytest.mark.parametrize("method", ["POST", "GET", "DELETE"])
@pytest.mark.parametrize(
    "path",
    [
        "/bindings/mcp-brave/mcp",
        "/mcp/other",
        "/mcp/brave-extra",
        "/mcp/brave/",
        "/mcp/brave/extra",
        "/mcp/brave?query=value",
        "/mcp/brave?",
        "/mcp/%62rave",
        "/mcp/other/../brave",
        "/mcp/./brave",
        "/mcp//brave",
        "/mcp/other?codemode=false",
        "/mcp/brave/extra?codemode=false",
        "/mcp/%62rave?codemode=false",
        "/mcp/brave?codemode=true",
        "/mcp/brave?codemode=False",
        "/mcp/brave?codemode=0",
        "/mcp/brave?codemode=",
        "/mcp/brave?codemode",
        "/mcp/brave?codemode=false&codemode=false",
        "/mcp/brave?codemode=false&codemode=true",
        "/mcp/brave?codemode=false&query=value",
        "/mcp/brave?%63odemode=false",
        "/mcp/brave?codemode=%66alse",
        "/mcp/brave?codemode=false&",
        "/mcp/brave?codemode=false;query=value",
        "/mcp/brave?codemode=false#fragment",
    ],
)
async def test_mcp_route_rejects_aliases_and_normalization(engine_client, method, path):
    response = await StreamHandler(engine_client).handle(
        header_request(
            mcp_headers(method=method) | {":path": path},
            end_of_stream=method != "POST",
            policy=mcp_policy(),
        )
    )
    assert response is not None and response.immediate_response.status.code == 400


async def test_missing_or_changing_metadata_is_a_platform_503(engine_client) -> None:
    servicer = ExtProcServicer(engine_client)

    async def missing():
        yield header_request(policy=None)

    responses = [response async for response in servicer.Process(missing(), object())]
    assert responses[-1].immediate_response.status.code == 503
    error = json.loads(responses[-1].immediate_response.body)["error"]
    assert "invalid_metadata (TrustedMetadataError" in error["message"]
    assert error["code"] == "processing_failed"
    assert any(
        item.header.key == "x-request-id" and item.header.value == error["request_id"]
        for item in responses[-1].immediate_response.headers.set_headers
    )

    changed = {**MODEL_POLICY, "principal_id": "principal-2"}

    async def inconsistent():
        yield header_request()
        yield body_request(request_json(), policy=changed)

    responses = [response async for response in servicer.Process(inconsistent(), object())]
    assert responses[-1].immediate_response.status.code == 503


@pytest.mark.parametrize(
    "processing_request",
    [
        response_body(b"not-empty", policy=None),
        response_body(b"", end_of_stream=False, policy=None),
        response_body(b"", policy={}),
        response_body(b"", policy={**MODEL_POLICY, "principal_id": "principal-2"}),
    ],
    ids=["non-empty", "not-final", "malformed", "changed"],
)
async def test_metadata_eos_compat_rejects_nearby_invalid_callbacks(
    engine_client, processing_request
) -> None:
    handler = StreamHandler(engine_client)
    await handler.handle(header_request())
    await handler.handle(body_request(request_json()))
    await handler.handle(response_headers("application/json"))

    with pytest.raises(TrustedMetadataError):
        await handler.handle(processing_request)


async def test_metadata_eos_compat_requires_accepted_response_headers(engine_client) -> None:
    handler = StreamHandler(engine_client)
    await handler.handle(header_request())
    await handler.handle(body_request(request_json()))

    with pytest.raises(TrustedMetadataError):
        await handler.handle(response_body(b"", policy=None))


@pytest.mark.parametrize(
    "policy",
    [
        {**MODEL_POLICY, "contract_version": 5},
        {**MODEL_POLICY, "principal_id": ""},
        {**MODEL_POLICY, "models": {"test": "false"}},
        {**mcp_policy(), "pii_enabled": "false"},
        {**mcp_policy(), "destination_id": "Bad_ID"},
        {**MODEL_POLICY, "content_tracing_enabled": True},
        {**MODEL_POLICY, "attachment_modes": {"test": "passthrough"}},
        {**MODEL_POLICY, "attachment_modes": {"unknown": "block"}},
        {**MODEL_POLICY, "attachment_modes": {"test": "allow"}},
        {**MODEL_POLICY, "attachment_modes": {"test": False}},
        {**MODEL_POLICY, "attachment_modes": {"test": None}},
        {**MODEL_POLICY, "attachment_modes": None},
        {**MODEL_POLICY, "attachment_modes": []},
    ],
)
async def test_malformed_metadata_fails_closed(engine_client, policy) -> None:
    servicer = ExtProcServicer(engine_client)

    async def requests():
        yield header_request(policy=policy)

    responses = [response async for response in servicer.Process(requests(), object())]
    assert responses[-1].immediate_response.status.code == 503


@pytest.mark.parametrize("role", ["user", "tool"])
async def test_attachment_block_precedes_mixed_catalog_pii_bypass(engine_client, role) -> None:
    policy = {
        **MODEL_POLICY,
        "models": {"test": False, "other": True, "raw": False},
        "attachment_modes": {"raw": "passthrough"},
    }
    message = {"role": role, "content": [{"type": "file", "file": {"file_id": "file-private"}}]}
    if role == "tool":
        message["tool_call_id"] = "call-1"
    handler = StreamHandler(engine_client)
    with patch.object(engine_client, "analyze_request", new_callable=AsyncMock) as analyze:
        await handler.handle(header_request({"x-session-id": "private-session"}, policy=policy))
        response = await handler.handle(
            body_request(
                json.dumps({"model": "test", "messages": [message]}).encode(), policy=policy
            )
        )
    analyze.assert_not_called()
    assert response is not None
    assert response.WhichOneof("response") == "immediate_response"
    assert response.immediate_response.status.code == 403
    assert handler._dispatch_outcomes == {"policy_block"}
    assert not handler.request_body_chunks
    assert not handler.request_headers
    assert handler.request_stats is None
    assert not handler.reversal_map


@pytest.mark.parametrize("query", ["", "?codemode=false"])
@pytest.mark.parametrize(
    ("headers", "body"),
    [
        (mcp_headers() | {":path": "/mcp/brave/extra"}, b"{}"),
        (mcp_headers() | {"mcp-protocol-version": "2025-03-26"}, b"{}"),
        (mcp_headers() | {":method": "PUT"}, b"{}"),
        (mcp_headers() | {"content-type": "text/plain"}, b"{}"),
        (mcp_headers() | {"content-encoding": "gzip"}, gzip.compress(b"{}")),
        (mcp_headers(), b"[]"),
        (
            mcp_headers(),
            b'{"jsonrpc":"2.0","id":1,"method":"tasks/get","params":{}}',
        ),
        (
            mcp_headers(),
            b'{"jsonrpc":"2.0","id":1,"method":"tools/call",'
            b'"params":{"name":"search","arguments":[]}}',
        ),
        (
            mcp_headers(),
            b'{"jsonrpc":"2.0","id":1,"method":"resources/list","params":{"cursor":1e9999}}',
        ),
        (mcp_headers() | {"last-event-id": "cursor-1"}, b"{}"),
        (
            mcp_headers() | {"accept": "application/json;q=0, text/event-stream;q=1"},
            b"{}",
        ),
        (
            mcp_headers() | {"accept": "application/json;q=1, text/event-stream;q=0"},
            b"{}",
        ),
        (
            mcp_headers() | {"accept": "*/*;q=1, application/json;q=0, text/event-stream;q=1"},
            b"{}",
        ),
        (
            mcp_headers(method="GET") | {"accept": "text/event-stream;q=0"},
            b"{}",
        ),
        (
            mcp_headers() | {"accept": "application/json;q=1.1, text/event-stream"},
            b"{}",
        ),
    ],
)
async def test_mcp_protocol_violations_are_400_before_engine(
    engine_client, headers, body, query
) -> None:
    policy = mcp_policy()
    handler = StreamHandler(engine_client)
    headers = headers | {":path": headers[":path"] + query}
    with patch.object(engine_client, "analyze_request", new_callable=AsyncMock) as analyze:
        first = await handler.handle(header_request(headers, policy=policy))
        response = (
            first
            if first is not None and first.HasField("immediate_response")
            else await handler.handle(body_request(body, policy=policy))
        )
    assert response is not None
    assert response.immediate_response.status.code == 400
    analyze.assert_not_awaited()


@pytest.mark.parametrize("pii_enabled", [True, False])
@pytest.mark.parametrize("method", ["POST", "GET", "DELETE"])
@pytest.mark.parametrize(
    "session_headers",
    [
        [],
        [("mcp-session-id", "session-1")],
        [("Mcp-Session-Id", "")],
        [("mCp-SeSsIoN-iD", "session-1")],
        [("mcp-session-id", "session-1"), ("mcp-session-id", "")],
        [("Mcp-Session-Id", ""), ("mCP-session-ID", "session-2")],
    ],
    ids=["absent", "present", "empty", "mixed-case", "duplicate", "mixed-duplicate"],
)
async def test_mcp_header_session_rejection_and_positive_quality_values(
    engine_client, pii_enabled: bool, method: str, session_headers
) -> None:
    policy = mcp_policy(pii_enabled=pii_enabled)
    headers = mcp_headers(method=method) | {
        "accept": "application/json;profile=test;q=0.001, text/event-stream;q=1.000"
    }
    request = header_request(headers, policy=policy, end_of_stream=method != "POST")
    for key, value in session_headers:
        request.request_headers.headers.headers.add(key=key, raw_value=value.encode())
    if not session_headers:
        response = await StreamHandler(engine_client).handle(request)
        assert response is not None and response.HasField("request_headers")
        return

    async def requests():
        yield request
        pytest.fail("rejected headers must terminate processing before body or upstream dispatch")

    with patch.object(engine_client, "analyze_request", new_callable=AsyncMock) as analyze:
        responses = [
            response
            async for response in ExtProcServicer(engine_client).Process(requests(), object())
        ]
    analyze.assert_not_awaited()
    assert len(responses) == 1
    assert responses[0].WhichOneof("response") == "immediate_response"
    immediate = responses[0].immediate_response
    assert immediate.status.code == 404
    request_id = "0123456789abcdef0123456789abcdef"
    assert json.loads(immediate.body) == {
        "error": {
            "message": "Stateful MCP sessions are currently unsupported pending an "
            "AgentGateway session-ownership fix. Reinitialize without Mcp-Session-Id.",
            "code": "invalid_request",
            "request_id": request_id,
        }
    }
    assert {item.header.key: item.header.value for item in immediate.headers.set_headers} == {
        "content-type": "application/json",
        "x-request-id": request_id,
    }


@pytest.mark.parametrize(
    "payload",
    [
        {
            "jsonrpc": "2.0",
            "id": -9_007_199_254_740_991,
            "method": "tools/call",
            "params": {"name": "a" * 128},
        },
        {
            "jsonrpc": "2.0",
            "id": 9_007_199_254_740_991,
            "method": "tools/call",
            "params": {
                "name": "admin.tools-list_2",
                "arguments": {
                    **{str(index): index for index in range(255)},
                    "nested": [None] * 256,
                },
                "_meta": {
                    **{str(index): index for index in range(63)},
                    "k" * 256: {str(index): index for index in range(256)},
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": "x" * 256,
            "method": "tools/call",
            "params": {"name": "lookup", "arguments": {"number": 1.5, "flag": False}},
        },
    ],
    ids=["minimum-integer-and-omitted-optionals", "collection-limits", "maximum-string-id"],
)
def test_mcp_parser_accepts_exact_engine_schema_boundaries(payload) -> None:
    expected = EngineMcpRequest.model_validate(payload)
    context = parse_mcp_message(
        json.dumps(payload).encode(),
        McpHeaderContext("POST", MCP_PROTOCOL_VERSION, None),
    )
    actual = context.engine_request
    assert actual is not None
    assert actual == expected
    assert actual.model_dump(mode="json", by_alias=True, exclude_none=True) == payload


@pytest.mark.parametrize(
    "payload",
    [
        {"jsonrpc": "2.0", "id": True, "method": "tools/call", "params": {"name": "x"}},
        {"jsonrpc": "2.0", "id": 1.0, "method": "tools/call", "params": {"name": "x"}},
        {"jsonrpc": "2.0", "id": "", "method": "tools/call", "params": {"name": "x"}},
        {
            "jsonrpc": "2.0",
            "id": "x" * 257,
            "method": "tools/call",
            "params": {"name": "x"},
        },
        {
            "jsonrpc": "2.0",
            "id": 9_007_199_254_740_992,
            "method": "tools/call",
            "params": {"name": "x"},
        },
        {
            "jsonrpc": "2.0",
            "id": -9_007_199_254_740_992,
            "method": "tools/call",
            "params": {"name": "x"},
        },
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "x" * 129},
        },
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "bad/name"},
        },
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "bad:name"},
        },
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "lookup", "arguments": None},
        },
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "lookup", "arguments": {str(index): index for index in range(257)}},
        },
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "lookup", "arguments": {"nested": [None] * 257}},
        },
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "lookup",
                "arguments": {"nested": {str(index): index for index in range(257)}},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "lookup", "_meta": None},
        },
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "lookup", "_meta": {str(index): index for index in range(65)}},
        },
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "lookup", "_meta": {"k" * 257: "value"}},
        },
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "lookup", "arguments": {"number": float("nan")}},
        },
    ],
    ids=[
        "boolean-id",
        "float-id",
        "empty-id",
        "long-id",
        "integer-id-above",
        "integer-id-below",
        "long-name",
        "slash-name",
        "colon-name",
        "null-arguments",
        "arguments-entries",
        "nested-list-entries",
        "nested-dict-entries",
        "null-meta",
        "meta-entries",
        "meta-key-length",
        "non-finite-number",
    ],
)
async def test_mcp_parser_rejects_first_engine_schema_violations_before_engine(
    engine_client, payload
) -> None:
    with pytest.raises(ValidationError):
        EngineMcpRequest.model_validate(payload)
    with pytest.raises(McpProtocolError):
        parse_mcp_message(
            json.dumps(payload).encode(),
            McpHeaderContext("POST", MCP_PROTOCOL_VERSION, None),
        )

    policy = mcp_policy()
    handler = StreamHandler(engine_client)
    with patch.object(engine_client, "analyze_request", new_callable=AsyncMock) as analyze:
        await handler.handle(header_request(mcp_headers(), policy=policy))
        response = await handler.handle(body_request(json.dumps(payload).encode(), policy=policy))
    assert response is not None
    assert response.immediate_response.status.code == 400
    analyze.assert_not_awaited()


@pytest.mark.parametrize("pii_enabled", [True, False])
@pytest.mark.parametrize("query", ["", "?codemode=false"])
async def test_mcp_lifecycle_and_no_text_calls_preserve_request_bytes(
    engine_client, pii_enabled: bool, query
) -> None:
    policy = mcp_policy(pii_enabled=pii_enabled)
    requests = [
        b'{ "jsonrpc":"2.0", "id":0, "method":"initialize", '
        b'"params":{"protocolVersion":"2025-11-25","capabilities":{},'
        b'"clientInfo":{"name":"test","version":"1"}} }',
        b'{ "jsonrpc":"2.0", "id":1, "method":"resources/list", "params":{} }',
        b'{ "jsonrpc":"2.0", "id":1, "method":"tools/list", "params":{} }',
        b'{ "jsonrpc":"2.0", "id":2, "method":"tools/call", '
        b'"params":{"name":"lookup","arguments":{"limit":2,"active":true}} }',
    ]
    with patch.object(engine_client, "analyze_request", new_callable=AsyncMock) as analyze:
        for body in requests:
            handler = StreamHandler(engine_client)
            await handler.handle(
                header_request(mcp_headers() | {":path": f"/mcp/brave{query}"}, policy=policy)
            )
            response = await handler.handle(body_request(body, policy=policy))
            assert response is not None and response.HasField("request_body")
            assert not response.request_body.response.body_mutation.ByteSize()
    analyze.assert_not_awaited()


async def test_mcp_pii_disabled_text_call_is_protocol_only(engine_client) -> None:
    policy = mcp_policy(pii_enabled=False)
    original = (
        b'{ "jsonrpc":"2.0", "id":"call-1", "method":"tools/call", '
        b'"params":{"name":"search","arguments":{"session_id":"application-session","query":"'
        + REVERSIBLE_TOKEN.encode()
        + b'"}} }'
    )
    handler = StreamHandler(engine_client)
    with (
        patch.object(engine_client, "analyze_request", new_callable=AsyncMock) as analyze,
        patch("agentgateway_extproc.lib.pipeline.request.make_session_key") as session_key,
    ):
        await handler.handle(header_request(mcp_headers(), policy=policy))
        request = await handler.handle(body_request(original, policy=policy))

    assert request is not None
    assert not request.request_body.response.body_mutation.ByteSize()
    assert not request.request_body.response.header_mutation.set_headers
    assert handler.mcp_context is not None
    assert handler.mcp_context.engine_request is None
    assert handler.request_nonce is None
    assert not handler.reversal_map
    assert handler.request_stats is None
    assert handler.presidio_code is None
    assert not handler.notice_messages
    analyze.assert_not_awaited()
    session_key.assert_not_called()

    upstream = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": "call-1",
            "result": {"content": [{"type": "text", "text": REVERSIBLE_TOKEN}]},
        }
    ).encode()
    assert await handler.handle(response_headers("application/json", policy=policy)) is None
    response = await handler.handle(response_body(upstream, policy=policy))
    assert response is not None
    restored = json.loads(response.response_body.response.body_mutation.streamed_response.body)
    assert restored["result"]["content"] == [
        {"type": "text", "text": source_marker(["MCP_TOOL_DEFAULT"])},
        {"type": "text", "text": REVERSIBLE_TOKEN},
    ]
    headers = handler.pop_pending_response_headers()
    assert headers is not None
    assert {
        item.header.key: item.header.value
        for item in headers.response_headers.response.header_mutation.set_headers
    } == {"x-request-id": handler.correlation_id}
    assert "content-length" in headers.response_headers.response.header_mutation.remove_headers


@pytest.mark.parametrize(
    ("body", "request_id"),
    [
        (
            b'{ "jsonrpc" : "2.0", "id" : "sampling-1", "result" : '
            b'{"model":"test","content":{"type":"text","text":"'
            + REVERSIBLE_TOKEN.encode()
            + b'"}} }',
            "sampling-1",
        ),
        (
            b'{"jsonrpc":"2.0","id":7,"error":'
            b'{"code":-32603,"message":"sampling failed","data":{"retryable":false}}}',
            7,
        ),
    ],
    ids=["sampling-result", "error"],
)
async def test_mcp_client_response_is_preserved_without_engine_and_acknowledged(
    engine_client, body: bytes, request_id: str | int
) -> None:
    policy = mcp_policy(pii_enabled=True)
    handler = StreamHandler(engine_client)
    with patch.object(engine_client, "analyze_request", new_callable=AsyncMock) as analyze:
        await handler.handle(header_request(mcp_headers(), policy=policy))
        request = await handler.handle(body_request(body, policy=policy))

    assert request is not None
    assert not request.request_body.response.body_mutation.ByteSize()
    assert not request.request_body.response.header_mutation.set_headers
    assert handler.mcp_context is not None
    assert handler.mcp_context.method is None
    assert handler.mcp_context.request_id == request_id
    assert handler.mcp_context.engine_request is None
    assert not handler.request_body_chunks
    assert not handler.request_headers
    assert not handler.reversal_map
    analyze.assert_not_awaited()

    acknowledgement = await handler.handle(
        response_headers("application/json", status=202, policy=policy, end_of_stream=True)
    )
    assert acknowledgement is not None and acknowledgement.HasField("response_headers")


@pytest.mark.parametrize(
    "body",
    [
        b'[{"jsonrpc":"2.0","id":1,"result":{}}]',
        b'{"jsonrpc":"2.0","result":{}}',
        b'{"jsonrpc":"2.0","id":1}',
        b'{"jsonrpc":"2.0","id":1,"result":{},"error":{"code":-1,"message":"x"}}',
        b'{"jsonrpc":"2.0","id":1,"result":{},"extra":true}',
        b'{"jsonrpc":"2.0","id":null,"result":{}}',
        b'{"jsonrpc":"2.0","id":1,"error":{"code":-1}}',
        b'{"jsonrpc":"2.0","id":1,"method":"sampling/createMessage","result":{}}',
    ],
    ids=[
        "batch",
        "missing-id",
        "missing-result-or-error",
        "result-and-error",
        "extra-field",
        "null-id",
        "malformed-error",
        "method-present",
    ],
)
async def test_mcp_malformed_client_response_is_rejected_before_engine(
    engine_client, body: bytes
) -> None:
    policy = mcp_policy()
    handler = StreamHandler(engine_client)
    with patch.object(engine_client, "analyze_request", new_callable=AsyncMock) as analyze:
        await handler.handle(header_request(mcp_headers(), policy=policy))
        response = await handler.handle(body_request(body, policy=policy))
    assert response is not None
    assert response.immediate_response.status.code == 400
    analyze.assert_not_awaited()


@pytest.mark.parametrize("content", [None, []])
async def test_mcp_pii_disabled_gzip_response_preserves_structured_only_result(
    engine_client,
    content,
) -> None:
    policy = mcp_policy(pii_enabled=False)
    request = {
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {"name": "search", "arguments": {"query": REVERSIBLE_TOKEN}},
    }
    result = {"structuredContent": {"value": REVERSIBLE_TOKEN, "count": 7}}
    if content is not None:
        result["content"] = content
    upstream = json.dumps(
        {"jsonrpc": "2.0", "id": 3, "result": result},
        separators=(",", ":"),
    ).encode()
    encoded = gzip.compress(upstream)
    handler = StreamHandler(engine_client)
    await handler.handle(header_request(mcp_headers(), policy=policy))
    await handler.handle(body_request(json.dumps(request).encode(), policy=policy))
    assert await handler.handle(response_headers("application/json", "gzip", policy=policy)) is None
    first = await handler.handle(
        response_body(encoded[: len(encoded) // 2], end_of_stream=False, policy=policy)
    )
    assert first is None
    response = await handler.handle(response_body(encoded[len(encoded) // 2 :], policy=policy))
    assert response is not None
    restored = json.loads(response.response_body.response.body_mutation.streamed_response.body)
    assert restored["result"]["structuredContent"] == result["structuredContent"]
    assert restored["result"]["content"][0] == {
        "type": "text",
        "text": source_marker(["MCP_TOOL_DEFAULT"]),
    }
    assert json.loads(restored["result"]["content"][1]["text"]) == result["structuredContent"]
    headers = handler.pop_pending_response_headers()
    assert headers is not None
    removed = headers.response_headers.response.header_mutation.remove_headers
    assert "content-encoding" in removed
    assert "content-length" in removed
    trailers = await handler.handle(
        add_policy(
            ext_proc_pb2.ProcessingRequest(
                response_trailers=ext_proc_pb2.HttpTrailers(
                    trailers={"headers": [{"key": "digest", "value": "sha-256=current"}]}
                )
            ),
            policy,
        )
    )
    assert trailers is not None
    assert "digest" in trailers.response_trailers.header_mutation.remove_headers


@pytest.mark.parametrize(
    "mutate",
    [
        lambda encoded: encoded[:-1],
        lambda encoded: encoded + b"trailing",
        lambda encoded: encoded + gzip.compress(b"{}"),
    ],
    ids=["truncated", "trailing-data", "concatenated-member"],
)
async def test_mcp_pii_disabled_gzip_is_not_forwarded_before_single_member_validation(
    engine_client, mutate
) -> None:
    policy = mcp_policy(pii_enabled=False)
    request = {
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {"name": "search", "arguments": {"query": "safe"}},
    }
    upstream = json.dumps({"jsonrpc": "2.0", "id": 3, "result": {}}).encode()
    encoded = mutate(gzip.compress(upstream))
    handler = StreamHandler(engine_client)
    await handler.handle(header_request(mcp_headers(), policy=policy))
    await handler.handle(body_request(json.dumps(request).encode(), policy=policy))
    await handler.handle(response_headers("application/json", "gzip", policy=policy))
    with pytest.raises(ValueError, match="gzip"):
        await handler.handle(response_body(encoded, policy=policy))
    assert handler.response_emitted_bytes == 0


async def test_mcp_text_call_analyzes_once_per_request_with_distinct_session_keys(
    engine_client, engine_reply
) -> None:
    policy = mcp_policy()
    original = {
        "jsonrpc": "2.0",
        "id": "call-1",
        "method": "tools/call",
        "params": {
            "name": "search",
            "arguments": {"query": "Jane Doe", "nested": [1, {"city": "Jane Doe"}]},
            "_meta": {"progressToken": "safe"},
        },
    }
    engine_reply["analysis"]["text_leaf_count"] = 2
    engine_reply["entity_counts"] = {"PERSON": 2}
    engine_reply["report"]["rows"][0].update(
        {"detected_count": 2, "transformed_count": 2, "unique_transformed_count": 1}
    )
    engine_reply["request"] = {
        **original,
        "params": {
            **original["params"],
            "arguments": {"query": REVERSIBLE_TOKEN, "nested": [1, {"city": REVERSIBLE_TOKEN}]},
        },
    }
    engine_reply["notices"] = {"request": [], "response": []}
    with patch.object(
        engine_client,
        "analyze_request",
        wraps=engine_client.analyze_request,
    ) as analyze:
        for expected_calls in (1, 2):
            handler = StreamHandler(engine_client)
            headers = await handler.handle(
                header_request(
                    mcp_headers() | {"X-Session-ID": "same-model-conversation"}, policy=policy
                )
            )
            assert headers is not None and headers.HasField("request_headers")
            response = await handler.handle(
                body_request(json.dumps(original).encode(), policy=policy)
            )
            assert response is not None
            assert analyze.await_count == expected_calls
            call = analyze.await_args
            assert call is not None
            sent = call.args[0]
            assert isinstance(sent, EngineMcpRequest)
            assert sent.model_dump(by_alias=True) == original
            forwarded = json.loads(response.request_body.response.body_mutation.body)
            assert forwarded["params"]["name"] == "search"
            assert forwarded["params"]["_meta"] == {"progressToken": "safe"}
            assert [
                item.header.key
                for item in response.request_body.response.header_mutation.set_headers
            ] == ["content-length"]
    assert analyze.await_args_list[0].args[1] != analyze.await_args_list[1].args[1]


@pytest.mark.parametrize("scanned", [1, 2])
async def test_mcp_requires_inspection_of_unchanged_arguments(
    engine_client, engine_reply, scanned
) -> None:
    policy = mcp_policy()
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "lookup", "arguments": {"query": "Jane Doe", "tags": ["recent"]}},
    }
    engine_reply["request"] = {
        **request,
        "params": {"name": "lookup", "arguments": {"query": REVERSIBLE_TOKEN, "tags": ["recent"]}},
    }
    engine_reply["analysis"]["text_leaf_count"] = scanned
    engine_reply["notices"] = {"request": [], "response": []}
    handler = StreamHandler(engine_client)
    await handler.handle(header_request(mcp_headers(), policy=policy))
    body = body_request(json.dumps(request).encode(), policy=policy)
    if scanned == 1:
        with pytest.raises(InvalidEngineReplyError):
            await handler.handle(body)
        assert not handler.reversal_map
        return
    reply = await handler.handle(body)
    assert reply is not None
    assert json.loads(reply.request_body.response.body_mutation.body) == engine_reply["request"]


@pytest.mark.parametrize("rpc_id", [0, "call-1"])
async def test_mcp_block_is_exact_json_rpc_200(engine_client, engine_reply, caplog, rpc_id) -> None:
    policy = mcp_policy()
    original = {
        "jsonrpc": "2.0",
        "id": rpc_id,
        "method": "tools/call",
        "params": {"name": "search", "arguments": {"query": "Jane Doe"}},
    }
    engine_reply.update(
        {
            "decision": "block",
            "applied_actions": ["block"],
            "remote_allowed": False,
            "route_class": None,
            "request": None,
            "reversal": {},
        }
    )
    engine_reply["report"]["rows"][0].update(
        {"action": "block", "transformed_count": 0, "unique_transformed_count": 0}
    )

    async def requests():
        yield header_request(mcp_headers(), policy=policy)
        yield body_request(json.dumps(original).encode(), policy=policy)

    responses = [
        item async for item in ExtProcServicer(engine_client).Process(requests(), object())
    ]
    response = responses[-1]
    assert response.immediate_response.status.code == 200
    payload = json.loads(response.immediate_response.body)
    request_id = "0123456789abcdef0123456789abcdef"
    assert payload == {
        "jsonrpc": "2.0",
        "id": rpc_id,
        "error": {
            "code": -32000,
            "message": "request blocked by policy: reported blocking entity categories: PERSON",
            "data": {"code": "policy_blocked", "request_id": request_id},
        },
    }
    assert type(payload["id"]) is type(rpc_id)
    assert any(
        item.header.key == "x-request-id" and item.header.value == request_id
        for item in response.immediate_response.headers.set_headers
    )
    assert f"request_id={request_id}" in caplog.text
    assert "reason=policy_blocked" in caplog.text
    assert response.immediate_response.headers.set_headers[0].header.value == "application/json"


async def test_mcp_engine_reroute_reply_is_invalid(engine_client, engine_reply) -> None:
    policy = mcp_policy()
    original = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "search", "arguments": {"query": "Jane Doe"}},
    }
    engine_reply.update(
        {
            "decision": "reroute",
            "applied_actions": ["reroute"],
            "remote_allowed": False,
            "route_class": "local",
            "request": original,
            "reversal": {},
        }
    )
    engine_reply["report"]["rows"][0].update(
        {"action": "reroute", "transformed_count": 0, "unique_transformed_count": 0}
    )
    handler = StreamHandler(engine_client)
    await handler.handle(header_request(mcp_headers(), policy=policy))
    with pytest.raises(InvalidEngineReplyError):
        await handler.handle(body_request(json.dumps(original).encode(), policy=policy))


@pytest.mark.parametrize(
    "result,streaming,pii_enabled",
    [
        (None, False, True),
        ("unexpected", True, False),
        ([], False, False),
        (42, True, True),
        ({"content": [None]}, False, True),
        ({"content": [{"text": "missing type"}]}, False, True),
        ({"content": [{"type": "text", "text": 1}]}, False, True),
        ({"structuredContent": []}, False, True),
        ({"isError": "false"}, False, True),
        ({"resultType": "complete", "content": [{"type": "text", "text": 1}]}, False, True),
        ({"resultType": "complete", "content": [], "isError": "false"}, False, True),
    ],
)
async def test_mcp_invalid_tool_result_emits_no_bytes(
    engine_client, result, streaming, pii_enabled
) -> None:
    policy = mcp_policy(pii_enabled=pii_enabled)
    handler = StreamHandler(engine_client)
    modern = isinstance(result, dict) and "resultType" in result
    headers = modern_headers() if modern else mcp_headers()
    await handler.handle(header_request(headers, policy=policy))
    call = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "search"}}
    if modern:
        call = modern_request(name="search")
    await handler.handle(body_request(json.dumps(call).encode(), policy=policy))
    media = "text/event-stream" if streaming else "application/json"
    await handler.handle(response_headers(media, policy=policy))
    reply = json.dumps({"jsonrpc": "2.0", "id": 1, "result": result}).encode()
    if streaming:
        reply = b"data: " + reply + b"\n\n"
    with pytest.raises(McpProtocolError):
        await handler.handle(response_body(reply, policy=policy))
    assert handler.response_emitted_bytes == 0


@pytest.mark.parametrize("outcome", ["success", "tool-error", "rpc-error"])
async def test_mcp_response_reverses_only_authorized_result_locations(
    engine_client, engine_reply, outcome: str
) -> None:
    handler, policy = await _analyzed_mcp_handler(engine_client, engine_reply)
    await handler.handle(response_headers("application/json", policy=policy))
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {
            "content": [
                {"type": "text", "text": REVERSIBLE_TOKEN},
                {
                    "type": "resource",
                    "resource": {
                        "uri": "file:///safe",
                        "mimeType": "text/plain",
                        "text": REVERSIBLE_TOKEN,
                    },
                },
            ],
            "structuredContent": {"nested": [REVERSIBLE_TOKEN]},
            "isError": outcome == "tool-error",
        },
    }
    if outcome == "rpc-error":
        payload.pop("result")
        payload["error"] = {"code": -32602, "message": "Invalid arguments"}
    response = await handler.handle(response_body(json.dumps(payload).encode(), policy=policy))
    assert response is not None
    transformed = json.loads(response.response_body.response.body_mutation.streamed_response.body)
    if outcome == "rpc-error":
        assert transformed == payload
        return
    assert transformed["result"]["isError"] is (outcome == "tool-error")
    assert transformed["result"]["content"][0]["text"] == source_marker(["MCP_TOOL_DEFAULT"])
    assert transformed["result"]["content"][1]["text"] == "Jane Doe"
    assert transformed["result"]["content"][2]["resource"]["text"] == "Jane Doe"
    assert transformed["result"]["structuredContent"]["nested"] == ["Jane Doe"]
    assert transformed["result"]["content"][2]["resource"]["uri"] == "file:///safe"


@pytest.mark.parametrize(
    "payload",
    [
        {"jsonrpc": "2.0", "id": 2, "result": {}},
        {"jsonrpc": "2.0", "id": 1, "error": {"code": -1, "message": REVERSIBLE_TOKEN}},
        {
            "jsonrpc": "2.0",
            "id": 1,
            "result": {
                "content": [
                    {"type": "resource", "resource": {"uri": REVERSIBLE_TOKEN, "text": "safe"}}
                ]
            },
        },
        {"jsonrpc": "2.0", "id": 1, "result": {"name": REVERSIBLE_TOKEN}},
    ],
)
async def test_mcp_response_mismatch_or_unauthorized_placeholder_fails_closed(
    engine_client, engine_reply, payload
) -> None:
    handler, policy = await _analyzed_mcp_handler(engine_client, engine_reply)
    await handler.handle(response_headers("application/json", policy=policy))
    with pytest.raises((McpProtocolError, InvalidReversalError)):
        await handler.handle(response_body(json.dumps(payload).encode(), policy=policy))


async def test_mcp_request_scoped_sse_reversal_and_resumption_rejection(
    engine_client, engine_reply
) -> None:
    handler, policy = await _analyzed_mcp_handler(engine_client, engine_reply)
    await handler.handle(response_headers("text/event-stream", policy=policy))
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {"content": [{"type": "text", "text": REVERSIBLE_TOKEN}]},
    }
    first = await handler.handle(
        response_body(
            f"data: {json.dumps(payload)}\n".encode(),
            end_of_stream=False,
            policy=policy,
        )
    )
    final = await handler.handle(response_body(b"\n", policy=policy))
    assert first is not None and final is not None
    assert b"Jane Doe" in final.response_body.response.body_mutation.streamed_response.body

    resumed, policy = await _analyzed_mcp_handler(engine_client, engine_reply)
    await resumed.handle(response_headers("text/event-stream", policy=policy))
    with pytest.raises(McpProtocolError, match="resumable"):
        await resumed.handle(
            response_body(
                f"id: cursor-1\ndata: {json.dumps(payload)}\n\n".encode(),
                policy=policy,
            )
        )


async def test_mcp_sse_allows_server_messages_before_one_final_response(
    engine_client, engine_reply
) -> None:
    handler, policy = await _analyzed_mcp_handler(engine_client, engine_reply)
    await handler.handle(response_headers("text/event-stream", policy=policy))
    server_request = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": "server-1",
            "method": "sampling/createMessage",
            "params": {"messages": [{"role": "user", "content": "safe"}]},
        },
        separators=(",", ":"),
    )
    notification = json.dumps(
        {
            "jsonrpc": "2.0",
            "method": "notifications/message",
            "params": {"level": "info", "data": "safe"},
        },
        separators=(",", ":"),
    )
    final = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "result": {"content": [{"type": "text", "text": REVERSIBLE_TOKEN}]},
        },
        separators=(",", ":"),
    )
    stream = (
        f"event:message\r\ndata:{server_request}\r\n\r\n"
        f"data:{notification}\r\n\r\n"
        f"event: message\r\ndata:{final}\r\n\r\n"
    ).encode()
    response = await handler.handle(response_body(stream, policy=policy))
    assert response is not None
    output = response.response_body.response.body_mutation.streamed_response.body
    unchanged_prefix = (
        f"event:message\r\ndata:{server_request}\r\n\r\ndata:{notification}\r\n\r\n"
    ).encode()
    assert output.startswith(unchanged_prefix)
    assert b"event: message\r\ndata:" in output
    assert b"Jane Doe" in output
    assert output.endswith(b"\r\n\r\n")


@pytest.mark.parametrize(
    "events",
    [
        [
            {"jsonrpc": "2.0", "id": 1, "result": {}},
            {"jsonrpc": "2.0", "id": 1, "result": {}},
        ],
        [
            {"jsonrpc": "2.0", "id": 1, "result": {}},
            {"jsonrpc": "2.0", "method": "notifications/message", "params": {}},
        ],
        [
            {
                "jsonrpc": "2.0",
                "method": "notifications/message",
                "params": {"data": "safe"},
            }
        ],
    ],
    ids=["extra-final", "message-after-final", "missing-final"],
)
async def test_mcp_sse_requires_exactly_one_terminal_response(
    engine_client, engine_reply, events
) -> None:
    handler, policy = await _analyzed_mcp_handler(engine_client, engine_reply)
    await handler.handle(response_headers("text/event-stream", policy=policy))
    stream = "".join(f"data:{json.dumps(event)}\n\n" for event in events).encode()
    with pytest.raises(McpProtocolError):
        await handler.handle(response_body(stream, policy=policy))


async def test_mcp_sse_server_message_cannot_use_authorized_request_placeholder(
    engine_client, engine_reply
) -> None:
    handler, policy = await _analyzed_mcp_handler(engine_client, engine_reply)
    await handler.handle(response_headers("text/event-stream", policy=policy))
    message = {
        "jsonrpc": "2.0",
        "method": "notifications/message",
        "params": {"data": REVERSIBLE_TOKEN},
    }
    with pytest.raises(InvalidReversalError, match="unauthorized placeholder"):
        await handler.handle(
            response_body(f"data:{json.dumps(message)}\n\n".encode(), policy=policy)
        )


@pytest.mark.parametrize(
    "metadata_line",
    [
        f": {REVERSIBLE_TOKEN}",
        f"x-extension: {REVERSIBLE_TOKEN}",
        f"{REVERSIBLE_TOKEN}: safe",
    ],
    ids=["comment", "extension-value", "extension-name"],
)
async def test_mcp_sse_metadata_cannot_carry_placeholders(
    engine_client, engine_reply, metadata_line: str
) -> None:
    handler, policy = await _analyzed_mcp_handler(engine_client, engine_reply)
    await handler.handle(response_headers("text/event-stream", policy=policy))
    with pytest.raises(InvalidReversalError, match="unauthorized placeholder"):
        await handler.handle(response_body(f"{metadata_line}\n\n".encode(), policy=policy))


async def test_mcp_pii_disabled_sse_preserves_server_messages_and_labels_empty_result(
    engine_client,
) -> None:
    policy = mcp_policy(pii_enabled=False)
    request = {
        "jsonrpc": "2.0",
        "id": 9,
        "method": "tools/call",
        "params": {"name": "search", "arguments": {"query": "Jane Doe"}},
    }
    handler = StreamHandler(engine_client)
    await handler.handle(header_request(mcp_headers(), policy=policy))
    await handler.handle(body_request(json.dumps(request).encode(), policy=policy))
    await handler.handle(response_headers("text/event-stream", policy=policy))
    server_message = json.dumps(
        {
            "jsonrpc": "2.0",
            "method": "notifications/message",
            "params": {"data": REVERSIBLE_TOKEN},
        },
        separators=(",", ":"),
    )
    final = json.dumps(
        {"jsonrpc": "2.0", "id": 9, "result": {"content": []}},
        separators=(",", ":"),
    )
    stream = (
        f"\r\n\nevent:message\r\ndata:{server_message}\r\n\r\n\r\ndata:{final}\r\n\r\n\n"
    ).encode()
    response = await handler.handle(response_body(stream, policy=policy))
    assert response is not None
    output = response.response_body.response.body_mutation.streamed_response.body.decode()
    assert output.startswith(f"\r\n\nevent:message\r\ndata:{server_message}\r\n\r\n\r\n")
    final_data = output.split("data:")[-1]
    assert json.loads(final_data)["result"]["content"] == [
        {"type": "text", "text": source_marker(["MCP_TOOL_DEFAULT"])}
    ]


async def test_mcp_notification_empty_json_202_is_acknowledged(engine_client) -> None:
    policy = mcp_policy()
    notification = {
        "jsonrpc": "2.0",
        "method": "notifications/initialized",
        "params": {},
    }
    servicer = ExtProcServicer(engine_client)

    async def requests():
        yield header_request(mcp_headers(), policy=policy)
        yield body_request(json.dumps(notification).encode(), policy=policy)
        yield response_headers("application/json", status=202, policy=policy, end_of_stream=True)

    responses = [response async for response in servicer.Process(requests(), object())]
    assert [response.WhichOneof("response") for response in responses][-1] == "response_headers"


@pytest.mark.parametrize("status", [200, 201])
async def test_mcp_delete_rejects_invalid_lifecycle_status(engine_client, status: int) -> None:
    policy = mcp_policy()
    handler = StreamHandler(engine_client)
    await handler.handle(
        header_request(mcp_headers(method="DELETE"), end_of_stream=True, policy=policy)
    )
    with pytest.raises(McpProtocolError, match="empty HTTP 202 or 204"):
        await handler.handle(
            response_headers("application/json", status=status, policy=policy, end_of_stream=True)
        )


@pytest.mark.parametrize("status", [202, 204])
@pytest.mark.parametrize("header_eos", [False, True])
@pytest.mark.parametrize("callback", [False, True])
async def test_mcp_delete_empty_response_is_acknowledged(
    engine_client, status: int, header_eos: bool, callback: bool
) -> None:
    policy = mcp_policy()
    servicer = ExtProcServicer(engine_client)

    async def requests():
        yield header_request(mcp_headers(method="DELETE"), end_of_stream=True, policy=policy)
        yield response_headers("", status=status, policy=policy, end_of_stream=header_eos)
        if callback:
            yield response_body(b"", policy=None)

    responses = [response async for response in servicer.Process(requests(), object())]
    expected = [
        "request_headers",
        "response_headers",
    ]
    if callback or not header_eos:
        expected.append("response_body")
    assert [response.WhichOneof("response") for response in responses] == expected
    assert all(
        not response.response_body.response.body_mutation.streamed_response.body
        for response in responses
    )


@pytest.mark.parametrize(
    ("extra_headers", "end_of_stream"),
    [
        ({"content-length": "1"}, True),
        ({"transfer-encoding": "chunked"}, True),
        ({"content-length": "1"}, False),
        ({"content-length": "invalid"}, False),
    ],
    ids=["content-length", "chunked", "body-callback-promised", "invalid-length"],
)
@pytest.mark.parametrize("status", [202, 204])
async def test_mcp_delete_204_rejects_promised_body(
    engine_client, extra_headers: dict[str, str], end_of_stream: bool, status: int
) -> None:
    policy = mcp_policy()
    handler = StreamHandler(engine_client)
    await handler.handle(
        header_request(mcp_headers(method="DELETE"), end_of_stream=True, policy=policy)
    )
    with pytest.raises(McpProtocolError, match="cannot contain a body"):
        await handler.handle(
            response_headers(
                "application/json",
                status=status,
                extra_headers=extra_headers,
                policy=policy,
                end_of_stream=end_of_stream,
            )
        )


@pytest.mark.parametrize("status", [202, 204])
@pytest.mark.parametrize("header_eos", [False, True])
@pytest.mark.parametrize("body", [b"unexpected", b" "])
async def test_mcp_delete_204_rejects_body_after_header_only_ack(
    engine_client, status: int, header_eos: bool, body: bytes
) -> None:
    policy = mcp_policy()
    handler = StreamHandler(engine_client)
    await handler.handle(
        header_request(mcp_headers(method="DELETE"), end_of_stream=True, policy=policy)
    )
    acknowledgement = await handler.handle(
        response_headers("application/json", status=status, policy=policy, end_of_stream=header_eos)
    )
    if header_eos:
        assert acknowledgement is not None and acknowledgement.HasField("response_headers")
    else:
        assert acknowledgement is None
    with pytest.raises(McpProtocolError, match="cannot contain a body"):
        await handler.handle(response_body(body, policy=policy))


@pytest.mark.parametrize(
    "payload",
    [
        {
            "jsonrpc": "2.0",
            "id": "init-1",
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "1"},
            },
        },
        {"jsonrpc": "2.0", "id": 1, "method": "resources/list", "params": {}},
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "search", "arguments": {"query": "safe"}},
        },
    ],
    ids=["initialize", "lifecycle-request-id", "tools-call"],
)
@pytest.mark.parametrize("end_of_stream", [False, True], ids=["with-body", "empty"])
async def test_mcp_request_id_methods_reject_202(
    engine_client, payload, end_of_stream: bool
) -> None:
    policy = mcp_policy(pii_enabled=False)
    handler = StreamHandler(engine_client)
    await handler.handle(header_request(mcp_headers(), policy=policy))
    await handler.handle(body_request(json.dumps(payload).encode(), policy=policy))
    with pytest.raises(McpProtocolError, match="HTTP 200"):
        await handler.handle(
            response_headers(
                "application/json",
                status=202,
                policy=policy,
                end_of_stream=end_of_stream,
            )
        )


async def test_mcp_notification_202_rejects_promised_body(engine_client) -> None:
    policy = mcp_policy()
    notification = {
        "jsonrpc": "2.0",
        "method": "notifications/initialized",
        "params": {},
    }
    handler = StreamHandler(engine_client)
    await handler.handle(header_request(mcp_headers(), policy=policy))
    await handler.handle(body_request(json.dumps(notification).encode(), policy=policy))
    assert (
        await handler.handle(response_headers("application/json", status=202, policy=policy))
        is None
    )
    with pytest.raises(McpProtocolError, match="cannot contain a body"):
        await handler.handle(response_body(b"{}", policy=policy))


@pytest.mark.parametrize(
    "payload",
    [
        {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
        {"jsonrpc": "2.0", "id": "sampling-1", "result": {"content": "safe"}},
    ],
    ids=["notification", "client-response"],
)
@pytest.mark.parametrize("status", [200, 204])
async def test_mcp_notification_and_client_response_require_http_202(
    engine_client, payload, status: int
) -> None:
    policy = mcp_policy()
    handler = StreamHandler(engine_client)
    await handler.handle(header_request(mcp_headers(), policy=policy))
    await handler.handle(body_request(json.dumps(payload).encode(), policy=policy))
    with pytest.raises(McpProtocolError, match="empty HTTP 202"):
        await handler.handle(
            response_headers(
                "application/json",
                status=status,
                policy=policy,
                end_of_stream=True,
            )
        )


async def test_mcp_client_response_202_rejects_promised_body(engine_client) -> None:
    policy = mcp_policy()
    response = {"jsonrpc": "2.0", "id": "sampling-1", "result": {"content": "safe"}}
    handler = StreamHandler(engine_client)
    await handler.handle(header_request(mcp_headers(), policy=policy))
    await handler.handle(body_request(json.dumps(response).encode(), policy=policy))
    assert (
        await handler.handle(response_headers("application/json", status=202, policy=policy))
        is None
    )
    with pytest.raises(McpProtocolError, match="cannot contain a body"):
        await handler.handle(response_body(b"{}", policy=policy))


@pytest.mark.parametrize("pii_enabled", [True, False])
@pytest.mark.parametrize("outcome", ["wrong-version", "success", "error", "wrong-id", "bad-error"])
@pytest.mark.parametrize("sse", [False, True])
async def test_mcp_initialization_requires_exact_backend_protocol(
    engine_client, pii_enabled: bool, outcome: str, sse: bool
) -> None:
    policy = mcp_policy(pii_enabled=pii_enabled)
    initialize = {
        "jsonrpc": "2.0",
        "id": "init-1",
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-11-25",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "1"},
        },
    }
    handler = StreamHandler(engine_client)
    await handler.handle(header_request(mcp_headers(), policy=policy))
    request = await handler.handle(body_request(json.dumps(initialize).encode(), policy=policy))
    assert request is not None and not request.request_body.response.body_mutation.ByteSize()
    await handler.handle(
        response_headers("text/event-stream" if sse else "application/json", policy=policy)
    )
    response = {
        "jsonrpc": "2.0",
        "id": "init-1",
        "result": {"protocolVersion": "2025-03-26", "capabilities": {}},
    }
    if outcome == "success":
        response["result"]["protocolVersion"] = MCP_PROTOCOL_VERSION
    elif outcome in {"error", "wrong-id", "bad-error"}:
        response.pop("result")
        response["error"] = {"code": -32602, "message": "Unsupported initialization"}
        if outcome == "wrong-id":
            response["id"] = "other"
        elif outcome == "bad-error":
            response["error"]["code"] = True
    encoded = json.dumps(response).encode()
    wire = b"data: " + encoded + b"\n\n" if sse else encoded
    if outcome in {"wrong-version", "wrong-id", "bad-error"}:
        with pytest.raises(McpProtocolError):
            await handler.handle(response_body(wire, policy=policy))
    else:
        result = await handler.handle(response_body(wire, policy=policy))
        assert result is not None
        assert result.response_body.response.body_mutation.streamed_response.body == wire


@pytest.mark.parametrize(
    ("method", "status"),
    [
        ("GET", 405),
        ("DELETE", 405),
        ("GET", 404),
        ("DELETE", 404),
        ("POST", 404),
        ("POST", 400),
        ("POST", 401),
        ("POST", 403),
        ("POST", 409),
        ("POST", 413),
        ("POST", 429),
        ("POST", 500),
        ("POST", 502),
        ("POST", 503),
        ("POST", 504),
    ],
)
@pytest.mark.parametrize("header_eos", [False, True])
@pytest.mark.parametrize("pii_enabled", [False, True])
async def test_mcp_http_errors_preserve_only_safe_transport_classification(
    engine_client, method: str, status: int, header_eos: bool, pii_enabled: bool
) -> None:
    """HTTP failures never expose backend content or become adapter/session failures."""
    policy = mcp_policy(pii_enabled=pii_enabled)
    servicer = ExtProcServicer(engine_client)

    async def requests():
        yield header_request(
            mcp_headers(method=method),
            end_of_stream=method != "POST",
            policy=policy,
        )
        if method == "POST":
            yield body_request(b'{"jsonrpc":"2.0","id":1,"method":"ping"}', policy=policy)
        yield response_headers(
            "text/html",
            status=status,
            policy=policy,
            end_of_stream=header_eos,
            extra_headers={
                "allow": "POST, DELETE" if header_eos else "POST, private-value",
                "retry-after": "30" if header_eos else "999999999",
                "www-authenticate": 'Bearer resource_metadata="https://untrusted.invalid"',
                "location": "https://untrusted.invalid",
                "set-cookie": "private-value",
                "mcp-session-id": "untrusted-session",
            },
        )
        yield response_body(b"private backend diagnostic", policy=policy)

    with patch.object(engine_client, "analyze_request", new_callable=AsyncMock) as analyze:
        responses = [response async for response in servicer.Process(requests(), object())]
    analyze.assert_not_awaited()
    assert not any(response.HasField("response_headers") for response in responses)
    immediate = responses[-1].immediate_response
    assert immediate.status.code == status
    error = json.loads(immediate.body)["error"]
    assert set(error) == {"message", "code", "request_id"}
    assert error["message"] == "MCP HTTP request failed"
    assert isinstance(error["code"], str)
    assert error["request_id"] == "0123456789abcdef0123456789abcdef"
    expected = {"content-type": "application/json", "x-request-id": error["request_id"]}
    if header_eos and status == 405:
        expected["allow"] = "POST, DELETE"
    if header_eos and status in {429, 503}:
        expected["retry-after"] = "30"
    assert {
        item.header.key: item.header.value for item in immediate.headers.set_headers
    } == expected


async def test_mcp_gzip_json_response_is_bounded_and_reversed(engine_client, engine_reply) -> None:
    handler, policy = await _analyzed_mcp_handler(engine_client, engine_reply)
    headers = await handler.handle(response_headers("application/json", "gzip", policy=policy))
    assert headers is None
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {"content": [{"type": "text", "text": REVERSIBLE_TOKEN}]},
    }
    response = await handler.handle(
        response_body(gzip.compress(json.dumps(payload).encode()), policy=policy)
    )
    assert response is not None
    transformed = json.loads(response.response_body.response.body_mutation.streamed_response.body)
    assert transformed["result"]["content"][0]["text"] == source_marker(["MCP_TOOL_DEFAULT"])
    assert transformed["result"]["content"][1]["text"] == "Jane Doe"


async def test_header_only_mcp_get_and_response_events_pass_without_engine(engine_client) -> None:
    policy = mcp_policy()
    handler = StreamHandler(engine_client)
    with patch.object(engine_client, "analyze_request", new_callable=AsyncMock) as analyze:
        request = await handler.handle(
            header_request(mcp_headers(method="GET"), end_of_stream=True, policy=policy)
        )
        assert request is not None and request.HasField("request_headers")
        await handler.handle(response_headers("text/event-stream", policy=policy))
        body = (
            b'data: {"jsonrpc":"2.0","method":"notifications/message","params":{}}\n\n'
            b'data: {"jsonrpc":"2.0","method":"notifications/message","params":{}}\n\n'
        )
        response = await handler.handle(response_body(body, policy=policy))
    assert response is not None
    analyze.assert_not_awaited()


def test_session_keys_scope_principal_destination_and_mcp_session() -> None:
    request = EngineMcpRequest.model_validate(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "search", "arguments": {"query": "safe"}},
        }
    )
    brave = McpDestinationPolicy(
        contract_version=1,
        destination_kind="mcp",
        principal_id="principal-1",
        destination_id="brave",
        pii_enabled=True,
    )
    other_destination = brave.model_copy(update={"destination_id": "other"})
    other_principal = brave.model_copy(update={"principal_id": "principal-2"})
    key = make_session_key(brave, request, mcp_session_id="session-1")
    assert key == make_session_key(brave, request, mcp_session_id="session-1")
    assert key != make_session_key(brave, request, mcp_session_id="session-2")
    assert key != make_session_key(other_destination, request, mcp_session_id="session-1")
    assert key != make_session_key(other_principal, request, mcp_session_id="session-1")
    assert make_session_key(brave, request, request_nonce=b"a" * 32) != make_session_key(
        brave,
        request,
        request_nonce=b"b" * 32,
    )

    model = ModelDestinationPolicy(
        contract_version=1,
        destination_kind="model",
        principal_id="principal-1",
        models={"test": True},
    )
    with pytest.raises(ValueError, match="MCP destination"):
        make_session_key(model, request, mcp_session_id="session-1")


async def _analyzed_mcp_handler(engine_client, engine_reply):
    policy = mcp_policy()
    original = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "search", "arguments": {"query": "Jane Doe"}},
    }
    engine_reply["request"] = {
        **original,
        "params": {"name": "search", "arguments": {"query": REVERSIBLE_TOKEN}},
    }
    engine_reply["notices"] = {"request": [], "response": []}
    handler = StreamHandler(engine_client)
    await handler.handle(header_request(mcp_headers(), policy=policy))
    await handler.handle(body_request(json.dumps(original).encode(), policy=policy))
    return handler, policy
