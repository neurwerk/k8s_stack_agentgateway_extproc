"""Verify the admission and state boundaries shared by model transports."""

import json
from copy import deepcopy
from unittest.mock import patch

import httpx
import pytest
from google.protobuf.json_format import MessageToDict

from agentgateway_extproc.config.settings import Settings
from agentgateway_extproc.lib.notice.preferences import DEFAULT_PREFERENCES, NoticePreferencesClient
from agentgateway_extproc.lib.pipeline.conversation import ConversationState
from agentgateway_extproc.lib.pipeline.reasoning import reasoning_scope
from agentgateway_extproc.lib.pipeline.stream_handler import StreamHandler
from agentgateway_extproc.lib.session import make_session_key
from agentgateway_extproc.models.admission import COPILOT_SUBSCRIPTION, metadata_from_request
from agentgateway_extproc.models.engine import EngineResponsesRequest
from agentgateway_extproc.models.exceptions import (
    GatewayPolicyError,
    InvalidReversalError,
    TrustedMetadataError,
)

from .conftest import (
    REVERSIBLE_TOKEN,
    body_request,
    header_request,
    mock_http_session,
    response_body,
    response_headers,
)
from .openai_fixtures import reasoning_value, response_payload, stream_events
from .test_admission import admission as admission
from .test_admission import websocket_events, websocket_handler
from .test_native_profiles import copilot_route, subscription_turn
from .test_native_profiles import native as native
from .test_native_profiles import native_engine as native_engine
from .test_notice_preferences import STUDIO_SETTINGS
from .test_reasoning import reasoning_engine as reasoning_engine

ACCOUNT = "gh:v1:" + "a" * 64


def github_turn(mode="linked", kind="responses"):
    envelope, headers, payload = subscription_turn(kind)
    context = envelope["request_context"]
    context.update(
        identity_source="github-account",
        identity_assurance="provider-attributed",
        identity_mode=mode,
        client_user_id=ACCOUNT,
        credential_context_version=None,
        credential_id=None,
        credential_kind=None,
    )
    if mode == "provider":
        context["principal_id"] = envelope["destination_policy"]["principal_id"] = ACCOUNT
    headers.pop("proxy-authorization")
    return envelope, headers, payload


def test_v7_requires_explicit_platform_evidence(admission):
    with pytest.raises(TrustedMetadataError):
        metadata_from_request(header_request(policy=admission | {"contract_version": 6}))
    for field in (
        "identity_version",
        "identity_source",
        "identity_assurance",
        "identity_mode",
        "client_user_id",
    ):
        changed = deepcopy(admission)
        del changed["request_context"][field]
        with pytest.raises(TrustedMetadataError):
            metadata_from_request(header_request(policy=changed))
    for change in (
        {"identity_source": "neurwerk-api-key"},
        {"identity_assurance": "provider-attributed"},
        {"identity_mode": "linked"},
        {"client_user_id": ACCOUNT},
        {"principal_id": "gh:other"},
        {"principal_id": ACCOUNT},
    ):
        changed = deepcopy(admission)
        changed["request_context"].update(change)
        changed["destination_policy"]["principal_id"] = changed["request_context"]["principal_id"]
        with pytest.raises(TrustedMetadataError):
            metadata_from_request(header_request(policy=changed))


@pytest.mark.parametrize(
    "change",
    [
        {"identity_version": 2},
        {"identity_version": "1"},
        {"identity_assurance": "authenticated"},
        {"identity_mode": None},
        {"identity_mode": "provider"},
        {"principal_id": ACCOUNT},
        {"client_user_id": None},
        {"client_user_id": "gh:v1:" + "A" * 64},
        {"client_user_id": "gh:v1:" + "a" * 63},
        {"credential_context_version": "1", "credential_id": "key", "credential_kind": "managed"},
        {"provider_credential_source": "global"},
        {"entry_mode": "api"},
        {"provider_id": "openai"},
        {"protocol_profile": "openai-responses-v1"},
        {"permissions": ["llm:invoke", "provider:github-copilot:global-use"]},
    ],
)
def test_github_rejects_mixed_evidence_and_unqualified_bindings(change):
    envelope, headers, _ = github_turn()
    context = envelope["request_context"]
    context.update(change)
    envelope["destination_policy"]["principal_id"] = context["principal_id"]
    with pytest.raises(TrustedMetadataError):
        metadata_from_request(header_request(headers, policy=envelope))


@pytest.mark.parametrize("change", ["trace", "reroute", "observe", "key", "email"])
def test_github_requires_enforcement_without_platform_identity_or_routing(change):
    envelope, headers, _ = github_turn()
    binding = envelope["model_bindings"][COPILOT_SUBSCRIPTION]
    policy = envelope["destination_policy"]
    if change == "trace":
        binding["content_tracing_enabled"] = True
    elif change == "reroute":
        envelope["reroute_targets"] = {
            "local": {
                "binding_id": "local",
                "upstream_model": "local",
                "content_tracing_enabled": False,
                "required_permissions": ["llm:invoke", "model:local:invoke"],
            }
        }
        binding["allowed_reroutes"] = ["local"]
    elif change == "observe":
        policy["models"][COPILOT_SUBSCRIPTION] = "observe"
    elif change == "key":
        policy.update(
            credential_context_version="1", credential_id="key", credential_kind="personal"
        )
    else:
        policy["account_email"] = "subject@example.test"
    with pytest.raises(TrustedMetadataError):
        metadata_from_request(header_request(headers, policy=envelope))


@pytest.mark.parametrize("mode", ["linked", "provider"])
async def test_github_uses_subscription_without_private_preferences_or_capture(
    mode, admission, native_engine
):
    client, calls = native_engine
    envelope, headers, payload = github_turn(mode, "messages")
    lookups = []

    def lookup(request):
        lookups.append(request)
        return httpx.Response(200, json=DEFAULT_PREFERENCES.model_dump() | {"show_pass": False})

    async with mock_http_session(transport=httpx.MockTransport(lookup)) as http:
        preferences = NoticePreferencesClient(STUDIO_SETTINGS, http)
        platform = metadata_from_request(header_request(policy=admission)).request_context
        assert not (await preferences.get(platform)).show_pass
        handler = StreamHandler(
            client, Settings(request_capture_expires=4_000_000_000), preferences_client=preferences
        )
        await handler.handle(header_request(headers, policy=envelope))
        assert handler.notice_preferences == DEFAULT_PREFERENCES and len(lookups) == 1
        with patch("agentgateway_extproc.lib.pipeline.stream_handler.capture_input") as capture:
            result = await handler.handle(
                body_request(json.dumps(payload).encode(), policy=envelope)
            )
            capture.assert_not_called()
    assert result is not None and result.HasField("request_body")
    resolved = MessageToDict(result.dynamic_metadata)["neurwerk.request_context"]
    assert resolved["identity_assurance"] == "provider-attributed"
    assert resolved["principal_id"] == (ACCOUNT if mode == "provider" else platform.principal_id)
    assert resolved["client_user_id"] == ACCOUNT and resolved["credential_id"] is None
    assert resolved["resolved_model"] == payload["model"]
    assert calls[0]["destination_model"] == resolved["destination_id"] == COPILOT_SUBSCRIPTION
    assert ACCOUNT not in str(calls) and ACCOUNT not in str(result.request_body)


def add_explicit_model(envelope):
    explicit, _ = copilot_route("responses")
    envelope["model_bindings"].update(explicit["model_bindings"])
    for field, value in explicit["destination_policy"].items():
        if isinstance(value, dict):
            envelope["destination_policy"][field].update(value)


async def test_explicit_copilot_model_cannot_borrow_subscription_grant(native_engine):
    client, calls = native_engine
    envelope, headers, payload = github_turn()
    add_explicit_model(envelope)
    handler = StreamHandler(client)
    await handler.handle(header_request(headers, policy=envelope))
    with pytest.raises(GatewayPolicyError) as denied:
        await handler.handle(body_request(json.dumps(payload).encode(), policy=envelope))
    assert denied.value.code == "permission_denied"
    assert not calls


async def test_explicit_socket_model_cannot_borrow_subscription_controls(native_engine):
    client, calls = native_engine
    envelope, headers, payload = subscription_turn("responses")
    add_explicit_model(envelope)
    envelope["request_context"]["permissions"].append("model:example-chat:invoke")
    handler = StreamHandler(client)
    await handler.handle(header_request(headers, policy=envelope))
    with pytest.raises(GatewayPolicyError) as denied:
        await ConversationState().prepare(
            handler, payload | {"type": "response.create", "initiator": "user"}
        )
    assert denied.value.code == "unsupported_feature"
    assert not calls


def test_same_principal_and_conversation_cannot_share_sessions_or_receipts():
    linked, _, payload = github_turn()
    key, _, _ = subscription_turn("responses")
    request = EngineResponsesRequest.model_validate(payload)
    sessions, receipts = set(), set()
    for envelope, changes in (
        (linked, {}),
        (linked, {"client_user_id": "gh:v1:" + "b" * 64}),
        (linked, {"binding_id": "another-binding"}),
        (key, {}),
        (key, {"credential_kind": "managed"}),
    ):
        updated = deepcopy(envelope)
        updated["request_context"].update(changes)
        context = metadata_from_request(header_request(policy=updated)).resolve_model(request.model)
        sessions.add(make_session_key(context, request, conversation_id="same"))
        receipts.add(reasoning_scope(context, "same"))
    assert len(sessions) == len(receipts) == 5


async def test_native_session_follows_the_validated_provider_key(native, reasoning_engine):
    kind, envelope, headers, payload = native
    client, state = reasoning_engine
    credential = "x-api-key" if kind == "anthropic" else "x-goog-api-key"
    headers["x-session-id"] = "same"
    for key in ("first", "first", "second"):
        handler = StreamHandler(client)
        await handler.handle(header_request(headers | {credential: key}, policy=envelope))
        result = await handler.handle(body_request(json.dumps(payload).encode(), policy=envelope))
        assert result is not None and result.HasField("request_body")
    first, repeated, changed = state["sessions"]
    assert first == repeated != changed


async def test_github_receipts_follow_the_verified_account_across_token_rotation(reasoning_engine):
    client, state = reasoning_engine
    envelope, headers, payload = github_turn()
    headers["x-session-id"] = "same"
    for account, token in (
        (ACCOUNT, "first"),
        (ACCOUNT, "second"),
        ("gh:v1:" + "b" * 64, "second"),
    ):
        envelope["request_context"]["client_user_id"] = account
        headers["authorization"] = f"Bearer {token}"
        handler = StreamHandler(client)
        await handler.handle(header_request(headers, policy=envelope))
        await handler.handle(body_request(json.dumps(payload).encode(), policy=envelope))
        await handler.handle(response_headers("application/json", policy=envelope))
        await handler.handle(
            response_body(
                json.dumps(response_payload("responses", reasoning=True)).encode(), policy=envelope
            )
        )
    first, rotated, changed = (receipt["scope"] for receipt in state["receipts"])
    assert first == rotated != changed


async def test_reasoning_receipt_belongs_to_the_committed_socket_root(admission, reasoning_engine):
    client, _ = reasoning_engine
    state = ConversationState()

    async def prepare(**fields):
        return await state.prepare(
            websocket_handler(admission, client),
            {"type": "response.create", "model": "example-chat", **fields},
        )

    root = await prepare(input="Jane Doe")
    await websocket_events(root, "first", reasoning=True)
    history = [reasoning_value("responses")]
    await prepare(input=history, previous_response_id="first")
    with pytest.raises(GatewayPolicyError) as denied:
        await prepare(input=history)
    assert denied.value.code == "unverified_reasoning"


@pytest.fixture
async def copilot_continuation(reasoning_engine):
    client, _ = reasoning_engine
    envelope, headers = copilot_route("responses")
    state = ConversationState()

    async def prepare(**fields):
        handler = StreamHandler(client)
        await handler.handle(header_request(headers, policy=envelope))
        operation = await state.prepare(
            handler, {"type": "response.create", "model": "provider-chat", **fields}
        )
        return operation, handler

    root, _ = await prepare(input="Jane Doe")
    handle = "resp-" + "a" * 512
    for event in stream_events("responses"):
        if "response" in event:
            event["response"]["id"] = handle
        await root.feed(event)
    child, handler = await prepare(input="Continue", previous_response_id=handle)
    assert child.payload["previous_response_id"] == handle
    assert child.payload["input"] == "Continue"
    return prepare, child, handle, handler


async def test_copilot_exact_parent_restores_and_commits_child(copilot_continuation):
    prepare, child, handle, _ = copilot_continuation
    output = []
    for event in stream_events("responses"):
        if "response" in event:
            event["response"]["previous_response_id"] = handle
        output.extend(await child.feed(event))
    assert "Jane Doe" in str(output) and REVERSIBLE_TOKEN not in str(output)
    third, _ = await prepare(input="Again", previous_response_id=output[-1]["response"]["id"])
    assert third.payload["input"] == "Again"


@pytest.mark.parametrize(
    "parent", ["missing", "null", "mismatch", "unrelated", "changed-at-completion"]
)
async def test_copilot_invalid_parent_never_restores_or_commits_child(parent, copilot_continuation):
    prepare, child, handle, handler = copilot_continuation
    events = stream_events("responses", text="Safe")
    created = events[0]["response"]
    if parent == "missing":
        del created["previous_response_id"]
    elif parent == "mismatch":
        created["previous_response_id"] = handle[:-1] + "b"
    elif parent == "unrelated":
        created["previous_response_id"] = "another"
    elif parent == "changed-at-completion":
        created["previous_response_id"] = handle
        for event in events[:-1]:
            await child.feed(event)
        events[-1]["response"]["previous_response_id"] = "another"
    rejected = events[-1] if parent == "changed-at-completion" else events[0]
    rejected["response"]["metadata"] = {"probe": REVERSIBLE_TOKEN}
    with pytest.raises(InvalidReversalError):
        await child.feed(rejected)
    assert rejected["response"]["metadata"]["probe"] == REVERSIBLE_TOKEN
    assert not handler.restored_counts and not child.processor.terminal
    with pytest.raises(GatewayPolicyError):
        await prepare(input="Continue", previous_response_id=created["id"])
