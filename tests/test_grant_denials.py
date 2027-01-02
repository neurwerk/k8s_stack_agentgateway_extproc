"""Missing grants have private attribution but never generate provider usage."""

import json
import logging

import pytest

from agentgateway_extproc import main
from agentgateway_extproc.config.settings import Settings
from agentgateway_extproc.controllers.grpc_servicer import ExtProcServicer
from agentgateway_extproc.lib import operation_events
from agentgateway_extproc.models.admission import COPILOT_SUBSCRIPTION
from agentgateway_extproc.models.destination import DESTINATION_POLICY_NAMESPACE

from .conftest import body_request, header_request, mcp_policy
from .test_native_profiles import copilot_route, encoded, subscription_turn
from .test_native_profiles import native_engine as native_engine


async def _reject(client, admission, headers, payload):
    async def requests():
        yield header_request(headers, policy=admission)
        yield body_request(encoded(payload), policy=admission)

    replies = [reply async for reply in ExtProcServicer(client).Process(requests(), object())]
    assert replies[-1].HasField("immediate_response")
    assert all(
        not reply.HasField("request_body") and not reply.dynamic_metadata.fields
        for reply in replies
    )
    return replies[-1].immediate_response


async def test_http_only_denial_is_one_private_json_line(
    native_engine, monkeypatch, capsys, caplog
):
    client, calls = native_engine
    admission, headers, payload = subscription_turn("responses")
    payload["model"] = "uninspected-alias"
    context = admission["request_context"]
    context["permissions"] = ["llm:invoke", "model:unrelated:invoke"]
    logger = logging.getLogger(operation_events.__name__)
    for key in ("handlers", "propagate", "level"):
        monkeypatch.setattr(logger, key, getattr(logger, key))

    async def serve(settings, server, engine, listener):
        assert listener is None
        response = await _reject(client, admission, headers, payload)
        assert response.status.code == 403
        assert json.loads(response.body)["error"]["code"] == "permission_denied"
        assert context["principal_id"] not in str(response)
        assert context["credential_id"] not in str(response)

    monkeypatch.setattr(main, "_serve", serve)
    monkeypatch.setattr(main, "EngineClient", lambda _: client)
    monkeypatch.setattr(main, "create_grpc_server", lambda *_: None)
    await main._run(Settings())
    assert not calls and context["credential_id"] not in caplog.text
    (line,) = capsys.readouterr().err.splitlines()
    assert json.loads(line) == {
        "event": "grant_denial",
        "grant_denial": {
            "request_id": context["request_id"],
            "principal_id": context["principal_id"],
            "credential_id": context["credential_id"],
            "credential_kind": "personal",
            "binding_id": context["binding_id"],
            "entry_mode": "forward_proxy",
            "operation_id": context["operation_id"],
            "provider_id": "github-copilot",
            "destination_kind": "model",
            "destination_id": COPILOT_SUBSCRIPTION,
            "protocol_profile": "github-copilot-responses-v1",
            "policy_revision": context["policy_revision"],
            "transport": "http",
            "decision": "permission_denied",
            "stage": "request_admission",
        },
    }


@pytest.mark.parametrize("reason", ["inspection_disabled", "unknown_model", "invalid_metadata"])
async def test_other_failures_never_claim_a_missing_grant(reason, native_engine, caplog):
    client, calls = native_engine
    caplog.set_level(logging.INFO, logger=operation_events.__name__)
    admission, headers = copilot_route("responses")
    payload = {"model": "provider-chat", "input": "Jane Doe"}
    if reason == "inspection_disabled":
        admission["destination_policy"]["models"]["example-chat"] = False
    elif reason == "unknown_model":
        payload["model"] = "uninspected-alias"
    else:
        admission["request_context"].update(principal_id="conflicting-identity", permissions=[])
    response = await _reject(client, admission, headers, payload)
    if reason == "inspection_disabled":
        assert json.loads(response.body)["error"]["code"] == "permission_denied"
    if reason == "invalid_metadata":
        assert response.status.code == 503
    assert not calls and not any(r.name == operation_events.__name__ for r in caplog.records)


@pytest.mark.parametrize("kind", ["mcp", "inline"])
async def test_header_grant_denials_stop_before_upload(kind, native_engine, caplog):
    client, calls = native_engine
    caplog.set_level(logging.INFO, logger=operation_events.__name__)
    if kind == "inline":
        admission, headers = copilot_route(kind)
        first = header_request(headers, policy=admission)
    else:
        first = header_request({":method": "POST", ":path": "/mcp/brave"}, policy=mcp_policy())
    context = first.metadata_context.filter_metadata[DESTINATION_POLICY_NAMESPACE][
        "request_context"
    ]
    context.update(
        {
            "credential_id": "managed-key",
            "credential_kind": "managed",
            "credential_context_version": "1",
            "permissions": ["llm:invoke"],
        }
    )

    async def requests():
        yield first
        pytest.fail("the body should not have been requested")

    (reply,) = [item async for item in ExtProcServicer(client).Process(requests(), object())]
    assert reply.immediate_response.status.code == 403 and not calls
    assert not reply.dynamic_metadata.fields
    (event,) = [
        json.loads(r.message) for r in caplog.records if r.name == operation_events.__name__
    ]
    assert event["event"] == "grant_denial"
    denial = event["grant_denial"]
    assert denial["destination_id"] == ("brave" if kind == "mcp" else "example-chat")
    assert denial["binding_id"] == context["binding_id"]
    assert denial["principal_id"] == context["principal_id"]
    assert denial["credential_id"] == "managed-key"
    assert denial["decision"] == "permission_denied"
