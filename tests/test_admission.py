"""Exercise admission, credential isolation and a single canonical dispatch decision."""

import base64
import json
import operator
from copy import deepcopy
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
from google.protobuf.json_format import MessageToDict
from pydantic import ValidationError

from agentgateway_extproc.config.settings import (
    MEBIBYTE,
    EngineSettings,
    NativeSettings,
    NoticePreferencesSettings,
    Settings,
)
from agentgateway_extproc.controllers.grpc_servicer import ExtProcServicer
from agentgateway_extproc.gen import ext_proc_pb2
from agentgateway_extproc.lib.docling import DoclingClient
from agentgateway_extproc.lib.engine.client import EngineClient
from agentgateway_extproc.lib.native_admission import NATIVE_ADMISSION, NATIVE_PROOF
from agentgateway_extproc.lib.notice.preferences import DEFAULT_PREFERENCES, NoticePreferencesClient
from agentgateway_extproc.lib.pipeline.conversation import ConversationState
from agentgateway_extproc.lib.pipeline.stream_handler import StreamHandler
from agentgateway_extproc.models.admission import AdmissionEnvelope, metadata_from_request
from agentgateway_extproc.models.exceptions import (
    GatewayPolicyError,
    InvalidEngineReplyError,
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
    mock_http_session,
    request_json,
    response_body,
    response_headers,
    segment_reply,
)
from .openai_fixtures import event_bytes, response_payload, stream_events
from .test_fail_closed import FakeAioContext, StreamAbortedError

SECRET = "credential-sentinel"


@pytest.fixture
def admission():
    return json.loads((Path(__file__).parent / "fixtures/admission-v7.json").read_text())


def headers(**changes):
    return {
        ":method": "POST",
        ":path": "/bindings/openai-api/v1/chat/completions",
        "content-type": "application/json",
        "authorization": f"Bearer {SECRET}",
    } | changes


def body(model="example-chat", *, responses=False, stream=False):
    return json.dumps(
        {"model": model, "stream": stream}
        | (
            {"input": "Jane Doe"}
            if responses
            else {"messages": [{"role": "user", "content": "Jane Doe"}]}
        )
    ).encode()


async def exchange(client, messages, *, settings=None):
    async def requests():
        for message in messages:
            yield message

    return [
        reply async for reply in ExtProcServicer(client, settings).Process(requests(), object())
    ]


def websocket_handler(admission, engine_client):
    admission["request_context"]["protocol_profile"] = "openai-responses-v1"
    handler = StreamHandler(engine_client)
    handler.admission = AdmissionEnvelope.model_validate(admission)
    handler.destination_policy = handler.admission.destination_policy
    handler.request_headers[":path"] = "/bindings/openai-api/v1/responses"
    return handler


async def websocket_events(operation, response_id, *, failed=False, **options):
    events = stream_events("responses", **options)
    if not operation.generate or failed:
        events = [events[0], events[-1]]
        events[-1]["response"]["output"] = []
        events[-1]["sequence_number"] = 1
    if failed:
        events[-1]["type"] = "response.failed"
        events[-1]["response"].update(
            status="failed", error={"code": "server_error", "message": "unavailable"}
        )
    output = []
    for event in events:
        if "response" in event:
            event["response"].update(
                id=response_id, previous_response_id=operation.payload.get("previous_response_id")
            )
        if "stream_id" in operation.payload:
            event["stream_id"] = operation.payload["stream_id"]
        output.extend(await operation.feed(event))
    return output


async def test_websocket_warmup_and_forks_isolate_verified_history(
    admission, engine_client, engine_reply
):
    state = ConversationState()
    create: dict[str, object] = {"type": "response.create", "model": "example-chat", "store": False}
    marker = "<NEURWERK_MCP_SOURCES>MCP_TOOL_SEARCH</NEURWERK_MCP_SOURCES>"
    original = deepcopy(engine_reply)
    engine_reply["entities"].insert(0, "MCP_TOOL_SEARCH")
    engine_reply["entity_counts"]["MCP_TOOL_SEARCH"] = 1
    engine_reply["applied_actions"].insert(0, "pass")
    engine_reply["report"]["rows"].insert(
        0,
        {
            "entity_type": "MCP_TOOL_SEARCH",
            "action": "pass",
            "detected_count": 1,
            "transformed_count": 0,
            "unique_transformed_count": 0,
        },
    )
    lane = "Lane_1.a"
    engine_reply["analysis"]["text_leaf_count"] = 3
    engine_reply["request"] = {
        "model": "test",
        "instructions": marker + REVERSIBLE_TOKEN,
        "input": [{"role": "user", "content": ""}, {"role": "user", "content": lane}],
    }
    handler = websocket_handler(admission, engine_client)
    warmup = await state.prepare(
        handler,
        create | {"generate": False, "instructions": marker + "Jane Doe", "stream_id": lane},
    )
    assert "input" not in warmup.payload
    assert warmup.payload["generate"] is False and warmup.payload["store"] is False
    assert "Jane Doe" not in str(warmup.payload) and REVERSIBLE_TOKEN in str(warmup.payload)
    assert warmup.payload["stream_id"] == lane
    assert all(event["stream_id"] == lane for event in await websocket_events(warmup, "root"))
    handler.clear_sensitive_state()

    second = REVERSIBLE_TOKEN.replace("0123456789abcdef", "1111111111111111")
    engine_reply["analysis"]["text_leaf_count"] = 2
    engine_reply.update(
        request={
            "model": "test",
            "input": [{"role": "user", "content": second}, {"role": "user", "content": lane}],
        },
        reversal={second: "Tom Doe"},
    )
    fork = create | {"previous_response_id": "root", "input": "Tom Doe"}
    handler = websocket_handler(admission, engine_client)
    child = await state.prepare(handler, fork | {"stream_id": lane})
    assert child.payload["stream_id"] == lane
    assert handler.mcp_sources == ["MCP_TOOL_SEARCH"]
    output = await websocket_events(child, "child")
    assert "Jane Doe" in str(output) and all(event["stream_id"] == lane for event in output)
    handler.clear_sensitive_state()

    engine_reply["analysis"]["text_leaf_count"] = 1
    engine_reply.update(
        request={"model": "test", "input": REVERSIBLE_TOKEN},
        reversal={REVERSIBLE_TOKEN: "Jane Doe"},
    )
    for previous, expected in (("root", False), ("child", True), (None, False)):
        if previous is None:
            engine_reply.update(original)
        handler = websocket_handler(admission, engine_client)
        operation = await state.prepare(
            handler, fork | {"previous_response_id": previous, "input": "Jane Doe"}
        )
        assert (second in handler.reversal_map) is expected
        assert handler.mcp_sources == (["MCP_TOOL_SEARCH"] if previous else [])
        await websocket_events(operation, f"next-{previous}")


@pytest.mark.parametrize("mode", [True, "observe"])
async def test_websocket_fresh_scans_share_only_verified_root_session(
    admission, engine_reply, mode
):
    admission["destination_policy"]["models"]["example-chat"] = mode
    state = ConversationState()
    keys = []
    engine_reply.update(
        decision="pass",
        entities=[],
        entity_counts={},
        applied_actions=[],
        request={"model": "test", "input": "Hello"},
        report={"rows": []},
        reversal={},
    )

    def analyze(request):
        wire = json.loads(request.content)
        assert wire["scope"] == "request"
        if mode is True:
            assert wire["stable_placeholders"] is True
        else:
            assert wire["text_pii_observe"] is True
            assert "stable_placeholders" not in wire
        keys.append(request.headers["x-pii-session-key"])
        return httpx.Response(200, json=segment_reply(engine_reply))

    async with mock_http_session(transport=httpx.MockTransport(analyze)) as http:
        client = EngineClient(EngineSettings(base_url="https://engine.example.test"), http)
        for index, previous in enumerate((None, "r0", "r1", "r0", None)):
            handler = websocket_handler(admission, client)
            handler.request_headers["x-session-id"] = "untrusted"
            operation = await state.prepare(
                handler,
                {
                    "type": "response.create",
                    "model": "example-chat",
                    "input": "Hello",
                    "previous_response_id": previous,
                },
            )
            await websocket_events(operation, f"r{index}", text="Hi")
            handler.clear_sensitive_state()
    assert len(keys) == 5
    assert keys[0] == keys[1] == keys[2] == keys[3] != keys[4]


async def test_websocket_restores_both_engine_aliases_on_a_clean_turn(
    admission, engine_client, engine_reply
):
    state = ConversationState()
    create: dict[str, object] = {
        "type": "response.create",
        "model": "example-chat",
        "input": "Jane Doe",
    }
    root = await state.prepare(websocket_handler(admission, engine_client), create)
    await websocket_events(root, "first")
    fresh = REVERSIBLE_TOKEN.replace("0123456789abcdef", "1111111111111111")
    engine_reply.update(request={"model": "test", "input": fresh}, reversal={fresh: "Jane Doe"})
    repeat = await state.prepare(
        websocket_handler(admission, engine_client), create | {"previous_response_id": "first"}
    )
    assert repeat.payload["input"] == fresh
    await websocket_events(repeat, "second", text=fresh)
    engine_reply.update(
        decision="pass",
        entities=[],
        entity_counts={},
        applied_actions=[],
        request={"model": "test", "input": "Continue"},
        report={"rows": []},
        reversal={},
    )
    clean = await state.prepare(
        websocket_handler(admission, engine_client),
        create | {"previous_response_id": "second", "input": "Continue"},
    )
    output = await websocket_events(clean, "third", text=f"{REVERSIBLE_TOKEN} and {fresh}")
    assert "Jane Doe and Jane Doe" in str(output)
    assert REVERSIBLE_TOKEN not in str(output) and fresh not in str(output)


async def test_websocket_rejects_reference_only_reasoning(admission, engine_client):
    state = ConversationState()
    admission["destination_policy"]["models"]["example-chat"] = False
    reasoning = {"type": "reasoning", "id": "rs-example", "summary": []}

    async def prepare(**fields):
        return await state.prepare(
            websocket_handler(admission, engine_client),
            {"type": "response.create", "model": "example-chat", "input": [reasoning | fields]},
        )

    with pytest.raises(GatewayPolicyError) as exc:
        await prepare()
    assert exc.value.code == "unverified_reasoning"
    with pytest.raises(GatewayPolicyError):
        await prepare(content=[{"type": "reasoning_text", "text": " "}], encrypted_content="")
    readable = [{"type": "summary_text", "text": "Checked the inputs"}]
    operation = await prepare(summary=readable)
    assert operation.payload["input"] == [reasoning | {"summary": readable}]
    with patch.object(engine_client, "reasoning_receipts", new_callable=AsyncMock) as receipts:
        await prepare(encrypted_content="opaque-responses-state")
        receipts.assert_awaited_once()
        assert receipts.await_args is not None and receipts.await_args.kwargs["record"] is False


async def test_websocket_rejects_unqualified_provider_model_before_publishing_id(
    admission, engine_client
):
    state = ConversationState()
    for model in ("example-chat", "provider-chat-2026-01-01", "another-model"):
        operation = await state.prepare(
            websocket_handler(admission, engine_client),
            {"type": "response.create", "model": "example-chat", "input": "Jane Doe"},
        )
        event = stream_events("responses")[0]
        event["response"]["model"] = model
        with pytest.raises(InvalidEngineReplyError):
            await operation.feed(event)
        assert operation.processor.response_id is None


async def test_websocket_rejects_changed_scope_policy_and_conflicting_reversal(
    admission, engine_client, engine_reply
):
    state = ConversationState()
    create: dict[str, object] = {
        "type": "response.create",
        "model": "example-chat",
        "input": "Jane Doe",
    }
    root = await state.prepare(websocket_handler(admission, engine_client), create)
    await websocket_events(root, "root")
    continuation = create | {"previous_response_id": "root"}
    for change in (
        {"principal_id": "different"},
        {
            "identity_source": "neurwerk-api-key",
            "credential_id": "key",
            "credential_kind": "personal",
            "credential_context_version": "1",
        },
        {"binding_id": "different"},
        {"policy_revision": "new"},
    ):
        changed = deepcopy(admission)
        changed["request_context"].update(change)
        if "principal_id" in change:
            changed["destination_policy"].update(change)
        with pytest.raises(GatewayPolicyError):
            await state.prepare(websocket_handler(changed, engine_client), continuation)
    engine_reply["analysis"]["policy_version"] = "changed"
    with pytest.raises(GatewayPolicyError):
        await state.prepare(websocket_handler(admission, engine_client), continuation)
    engine_reply["analysis"]["policy_version"] = "test"
    engine_reply["reversal"][REVERSIBLE_TOKEN] = "Tom Doe"
    with pytest.raises(InvalidEngineReplyError):
        await state.prepare(
            websocket_handler(admission, engine_client), continuation | {"input": "Tom Doe"}
        )


async def test_websocket_only_accepts_results_for_distinct_verified_calls(admission, engine_client):
    state = ConversationState()
    admission["destination_policy"]["models"]["example-chat"] = False
    create = {"type": "response.create", "model": "example-chat", "input": "Hello"}

    async def prepare(**fields):
        return await state.prepare(websocket_handler(admission, engine_client), create | fields)

    await websocket_events(await prepare(), "failed", failed=True)
    with pytest.raises(GatewayPolicyError):
        await prepare(previous_response_id="failed")
    await websocket_events(await prepare(), "tools", tools=True, tool_count=2, text="lookup")
    results = [
        {"type": "function_call_output", "call_id": f"call-{index}", "output": "ok"}
        for index in (1, 0)
    ]
    for items in (results * 2, [results[0]], [results[0] | {"call_id": "other"}, results[1]]):
        with pytest.raises(GatewayPolicyError):
            await prepare(previous_response_id="tools", input=items)
    child = await prepare(previous_response_id="tools", input=results)
    await websocket_events(child, "child", text="done")
    with pytest.raises(GatewayPolicyError):
        await prepare(previous_response_id="child", input=results)
    call = {"type": "function_call", "name": "lookup", "call_id": "call-1", "arguments": "{}"}
    with pytest.raises(GatewayPolicyError):
        await prepare(input=[call, results[0], call, results[0]])
    history = await prepare(input=[call, results[0]])
    assert history.payload["input"] == [call, results[0]]


@pytest.mark.parametrize("responses", [False, True])
async def test_canonical_source_selector_and_session_ignore_spoofed_hints(
    admission, engine_reply, responses
):
    engine_reply["route_class"] = "general"
    if responses:
        admission["request_context"]["protocol_profile"] = "openai-responses-v1"
    admission["destination_policy"]["models"]["second-chat"] = True
    for values in admission["destination_policy"].values():
        if isinstance(values, dict) and "example-chat" in values:
            values["second-chat"] = values["example-chat"]
    admission["model_bindings"]["second-chat"] = deepcopy(
        admission["model_bindings"]["example-chat"]
    )
    binding = admission["model_bindings"]["second-chat"]
    binding["upstream_model"] = "second-provider"
    binding["required_permissions"] = ["llm:invoke", "model:second-chat:invoke"]
    admission["request_context"]["permissions"].append("model:second-chat:invoke")
    calls = []

    def analyze(request):
        calls.append((json.loads(request.content), request.headers["x-pii-session-key"]))
        return httpx.Response(200, json=segment_reply(engine_reply))

    async with mock_http_session(transport=httpx.MockTransport(analyze)) as http:
        client = EngineClient(EngineSettings(base_url="https://engine.example.test"), http)
        for requested in ("example-chat", "provider-chat", "second-provider"):
            handler = StreamHandler(client)
            head = headers(
                **{
                    ":path": "/bindings/openai-api/v1/"
                    + ("responses" if responses else "chat/completions"),
                    "x-conversation-id": "same-conversation",
                    "x-destination-model": "local/spoofed",
                    "destination-model": "local/spoofed",
                }
            )
            await handler.handle(header_request(head, policy=admission))
            result = await handler.handle(
                body_request(body(requested, responses=responses), policy=admission)
            )
            assert result is not None and result.HasField("request_body")
    assert [wire["destination_model"] for wire, _ in calls] == [
        "example-chat",
        "example-chat",
        "second-chat",
    ]
    assert all("stable_placeholders" not in wire for wire, _ in calls)
    assert calls[0][1] == calls[1][1]
    assert calls[0][1] != calls[2][1]


@pytest.mark.parametrize("responses", [False, True])
@pytest.mark.parametrize("requested", ["example-chat", "provider-chat"])
@pytest.mark.parametrize("pii", [True, False])
async def test_one_resolution_drives_permissions_policy_and_final_provider_model(
    admission, engine_reply, responses, requested, pii
):
    engine_reply["route_class"] = "general"
    if responses:
        admission["request_context"]["protocol_profile"] = "openai-responses-v1"
    admission["destination_policy"]["models"]["example-chat"] = pii
    calls = []

    def analyze(request):
        calls.append(json.loads(request.content))
        assert SECRET not in str(request.headers) + request.content.decode()
        return httpx.Response(200, json=segment_reply(engine_reply))

    async with mock_http_session(transport=httpx.MockTransport(analyze)) as http:
        client = EngineClient(EngineSettings(base_url="https://engine.example.test"), http)
        handler = StreamHandler(client)
        original = headers(
            **{
                ":path": "/bindings/openai-api/v1/"
                + ("responses" if responses else "chat/completions")
            }
        )
        header_reply = await handler.handle(header_request(original, policy=admission))
        assert header_reply is not None
        assert (
            "authorization"
            not in header_reply.request_headers.response.header_mutation.remove_headers
        )
        assert SECRET not in repr(vars(handler))
        result = await handler.handle(
            body_request(body(requested, responses=responses), policy=admission)
        )
        assert result is not None
        mutation = result.request_body.response.body_mutation
        forwarded = json.loads(mutation.body or body(requested, responses=responses))
        assert forwarded["model"] == "example-chat"
        context = handler.request_context
        assert context is not None
        assert context.destination_id == "example-chat"
        assert context.requested_model == requested
        assert context.resolved_model == "provider-chat"
        metadata = MessageToDict(result.dynamic_metadata)["neurwerk.request_context"]
        assert metadata == context.model_dump(mode="json")
        assert metadata["billing_classification"] == "unknown"
        assert metadata["usage_completeness"] == "unknown"
        assert metadata["request_text_inspection"] == ("scanned" if pii else "disabled")
        assert metadata["target_credential_mode"] == "override"
        if not responses and requested != "provider-chat" and pii:
            expected = json.loads(
                (Path(__file__).parent / "fixtures/resolved-context-v7.json").read_text()
            )
            assert MessageToDict(result.dynamic_metadata) == expected
        assert (context.binding_id, context.provider_id) == ("openai-api", "openai")
        assert context.pii_policy.enabled is pii
        assert context.content_tracing_enabled is False
        assert len(calls) == int(pii)
        assert handler.admission is not None
        assert handler.admission.request_context.model_dump(mode="json") == {
            "api_path_prefix": None,
            **admission["request_context"],
        }
        with pytest.raises(ValidationError):
            context.resolved_model = "another-provider-model"  # ty: ignore[invalid-assignment]
        response = json.dumps(response_payload("responses" if responses else "chat")).encode()
        await handler.handle(response_headers("application/json", policy=admission))
        reply = await handler.handle(response_body(response, policy=admission))
        assert reply is not None
        restored = reply.response_body.response.body_mutation.streamed_response.body
        assert (b"Jane Doe" in restored) is pii
        assert handler.reversal_map == {}


@pytest.mark.parametrize(
    "changed",
    [
        "principal",
        "credential",
        "kind",
        "coverage",
        "collision",
        "canonical_collision",
        "permissions",
        "mode",
        "provider",
        "profile",
        "unpaired",
    ],
)
async def test_invalid_admission_fails_before_engine(admission, engine_client, changed):  # noqa: C901
    context = admission["request_context"]
    if changed == "principal":
        context["principal_id"] = "another-subject"
    elif changed == "credential":
        context.update(
            identity_source="neurwerk-api-key",
            credential_context_version="1",
            credential_id="personal-1",
            credential_kind="personal",
        )
        admission["destination_policy"].update(
            credential_context_version="1", credential_id="personal-2", credential_kind="personal"
        )
    elif changed == "kind":
        context["destination_kind"] = "application"
    elif changed == "coverage":
        admission["model_bindings"] = {}
    elif changed in {"collision", "canonical_collision"}:
        admission["destination_policy"] = {
            **MODEL_POLICY,
            "principal_id": context["principal_id"],
            "models": {"example-chat": True, "other": False},
        }
        admission["model_bindings"]["other"] = {
            "upstream_model": "provider-chat" if changed == "collision" else "example-chat",
            "required_permissions": ["llm:invoke", "model:other:invoke"],
            "content_tracing_enabled": False,
        }
    elif changed == "permissions":
        context["permissions"].append("llm:invoke")
    elif changed == "mode":
        context["provider_credential_source"] = "caller"
    elif changed == "provider":
        context["provider_id"] = None
    elif changed == "profile":
        context["protocol_profile"] = "caller-selected-code"
    elif changed == "unpaired":
        context["credential_id"] = "personal-1"
    with patch.object(engine_client, "analyze_request", new_callable=AsyncMock) as analyze:
        replies = await exchange(
            engine_client,
            [header_request(headers(), policy=admission), body_request(body(), policy=admission)],
        )
    analyze.assert_not_awaited()
    assert replies[-1].immediate_response.status.code == 503


@pytest.mark.parametrize(
    "field,value",
    [
        ("binding_id", "other-binding"),
        ("provider_id", "other-provider"),
        ("permissions", ["llm:invoke"]),
        ("policy_revision", "other-revision"),
        ("provider_credential_source", "global"),
        ("api_path_prefix", "/openai/api"),
        ("api_path_prefix", None),
    ],
)
async def test_envelope_is_locked_including_binding_and_permissions(
    admission, engine_client, field, value
):
    handler = StreamHandler(engine_client)
    await handler.handle(header_request(headers(), policy=admission))
    changed = deepcopy(admission)
    changed["request_context"][field] = value
    with pytest.raises(TrustedMetadataError):
        await handler.handle(body_request(body(), policy=changed))


@pytest.mark.parametrize(
    "model,permissions,status,operation",
    [
        (
            "model-on-another-binding",
            ["llm:invoke", "model:model-on-another-binding:invoke"],
            400,
            None,
        ),
        ("provider-chat", ["llm:invoke"], 403, None),
        ("ok", None, None, "audio-transcriptions"),
        ("missing", None, 400, "audio-transcriptions"),
        ("duplicate", None, 400, "audio-transcriptions"),
        ("conflict", None, 400, "audio-transcriptions"),
        ("unknown", None, 400, "audio-transcriptions"),
        ("no-grant", ["llm:invoke", "model:other:invoke"], 403, "audio-transcriptions"),
        ("ok", None, None, "document-file"),
        ("ok", None, None, "document-file-async"),
        ("ok", None, None, "document-source"),
        ("ok", None, None, "document-source-async"),
        ("ok", None, None, "document-status"),
        ("ok", None, None, "document-result"),
        ("file-limit", None, 413, "document-file"),
        ("total-limit", None, 413, "document-file"),
        ("file-limit", None, 413, "document-source"),
        ("total-limit", None, 413, "document-source"),
        ("invalid-base64", None, 400, "document-source"),
        ("ok", None, None, "audio-speech"),
        ("native-model", None, 400, "audio-speech"),
        ("duplicate", None, 400, "audio-speech"),
        ("ok", None, None, "audio-voices"),
        ("reserved-subject", None, 403, "audio-voices"),
        ("no-grant", ["llm:invoke", "model:other:invoke"], 403, "audio-voices"),
        ("ok", None, None, "audio-speech-timestamps"),
        ("model-in-vad", None, 400, "audio-speech-timestamps"),
        ("ok", None, None, "audio-diarization-stream"),
        ("legacy-stream", None, None, "audio-diarization-stream"),
        ("owner-aware-stream", None, None, "audio-diarization-stream"),
        ("owner-aware-query", None, 403, "audio-diarization-stream"),
        ("no-upgrade", None, 400, "audio-diarization-stream"),
        ("ner-german", None, None, "ner-predict"),
        ("ner-english", None, None, "ner-predict"),
        ("ner-multilingual", None, 403, "ner-predict"),
        ("wrong-path", None, 403, "ner-predict"),
        ("ner-german", None, None, "ner-extract"),
        ("ner-english", None, None, "ner-extract"),
        ("ner-multilingual", None, None, "ner-extract"),
        ("labels", None, 400, "ner-extract"),
    ],
)
async def test_selection_outside_binding_or_grant_never_reaches_analysis(  # noqa: C901
    admission, engine_client, model, permissions, status, operation
):
    if operation is None:
        admission["request_context"]["permissions"] = permissions
        with patch.object(engine_client, "analyze_request", new_callable=AsyncMock) as analyze:
            replies = await exchange(
                engine_client,
                [
                    header_request(headers(), policy=admission),
                    body_request(body(model), policy=admission),
                ],
            )
        analyze.assert_not_awaited()
        assert replies[-1].immediate_response.status.code == status
        return

    whisper = operation == "audio-transcriptions"
    vad = operation == "audio-speech-timestamps"
    document = operation.startswith("document-")
    owner = {
        "audio-transcriptions": "stt-general",
        "audio-speech": "tts-german",
        "audio-voices": "tts-german",
        "audio-speech-timestamps": "vad-general",
        "audio-diarization-stream": "diarization-general",
    }.get(
        operation,
        "docling-standard" if document else model if model.startswith("ner-") else "ner-german",
    )
    destination = f"self-hosted/{owner}"
    request_limit, file_limit, total_limit = (
        (26, 25, 25) if whisper or vad else (56, 20, 40) if document else (1, 1, 1)
    )
    metadata = {
        "contract_version": 1,
        "request_id": "native-request",
        "principal_id": "gh:v1:" + "a" * 64 if model == "reserved-subject" else "app-principal",
        "binding_id": "self-hosted",
        "destination_id": destination,
        "operation_id": operation,
        "policy_revision": "example-revision",
        "permissions": permissions or ["llm:invoke", f"model:{destination}:invoke"],
        "upstream_model": {
            "audio-transcriptions": "different/native-stt",
            "audio-speech": "tts-german",
            "audio-voices": "tts-german",
        }.get(operation, None if document else ""),
        "max_request_bytes": request_limit * MEBIBYTE,
        "max_file_bytes": file_limit * MEBIBYTE,
        "max_total_file_bytes": total_limit * MEBIBYTE,
    }
    path_owner = "ner-english" if model == "wrong-path" else owner
    method, path = {
        "audio-transcriptions": ("POST", "/self-hosted/api/v1/audio/transcriptions?example=1"),
        "document-file": ("POST", "/self-hosted/api/v1/document/file"),
        "document-file-async": ("POST", "/v1/convert/file/async"),
        "document-source": ("POST", "/v1/convert/source"),
        "document-source-async": ("POST", "/self-hosted/api/v1/document/source/async"),
        "document-status": ("GET", "/self-hosted/api/v1/document/status/safe-job?wait=1"),
        "document-result": ("GET", "/v1/result/safe-job"),
        "audio-speech": ("POST", "/self-hosted/api/v1/audio/speech"),
        "audio-voices": ("GET", "/self-hosted/api/v1/audio/voices"),
        "audio-speech-timestamps": ("POST", "/v1/audio/speech/timestamps"),
        "audio-diarization-stream": ("GET", "/self-hosted/api/v1/audio/diarization/stream"),
        "ner-predict": ("POST", f"/self-hosted/api/v1/models/{path_owner}:predict"),
        "ner-extract": ("POST", f"/self-hosted/api/v1/models/{owner}:extract"),
    }[operation]
    if operation == "audio-diarization-stream":
        path = {
            "legacy-stream": "/v1/diarization/stream",
            "owner-aware-stream": "/v1/diarization/gateway/stream",
            "owner-aware-query": "/v1/diarization/gateway/stream?unexpected=1",
        }.get(model, path)
    multipart = "multipart/form-data; boundary=example-boundary"
    content_type = (
        "application/json"
        if operation.startswith(("document-source", "ner-")) or operation == "audio-speech"
        else multipart
    )
    expected_body = b""
    payload = b""
    if whisper:
        file_part = (
            b'--example-boundary\r\nContent-Disposition: form-data; name="file"; filename="a.wav"'
            b"\r\n\r\n\xffself-hosted/stt-general\x00\r\n"
        )
        option = b'--example-boundary\r\nContent-Disposition: form-data; name="prompt"\r\n\r\n'
        model_header = b'--example-boundary\r\nContent-Disposition: form-data; name="model"\r\n\r\n'
        suffix = option + b"second\r\n--example-boundary--\r\n"
        prefix = option + b"first\r\n" + file_part
        canonical = b"self-hosted/stt-general\r\n"
        canonical_field = model_header + canonical
        other_field = model_header + b"other-model\r\n"
        field = {
            "missing": b"",
            "duplicate": canonical_field + canonical_field,
            "conflict": canonical_field + other_field,
            "unknown": other_field,
        }.get(model, canonical_field)
        payload = prefix + field + suffix
        expected_body = prefix + model_header + b"different/native-stt\r\n" + suffix
    elif vad:
        payload = (
            b'--example-boundary\r\nContent-Disposition: form-data; name="file"; filename="a.wav"'
            b"\r\n\r\nRIFF\x00WAVE\r\n"
        )
        if model == "model-in-vad":
            payload += (
                b'--example-boundary\r\nContent-Disposition: form-data; name="model"'
                b"\r\n\r\nself-hosted/vad-general\r\n"
            )
        payload += b"--example-boundary--\r\n"
    elif operation == "audio-speech":
        payload = (
            b' { "input": "self-hosted/tts-german", "model" : "self-hosted/tts-german",'
            b' "speed":1.125, "response_format":"wav" }\n'
        )
        expected_body = payload.replace(
            b'"model" : "self-hosted/tts-german"', b'"model" : "tts-german"'
        )
        payload = {
            "native-model": expected_body,
            "duplicate": b'{"model":"self-hosted/tts-german","model":"self-hosted/tts-german"}',
        }.get(model, payload)
    elif operation == "ner-predict":
        payload = b'{"instances":["Example"]}'
    elif operation == "ner-extract":
        payload = (
            b'{"text":"Example","labels":["extra"]}' if model == "labels" else b'{"text":"Example"}'
        )
    elif method == "POST":
        sizes = {
            "file-limit": (20 * MEBIBYTE + 1,),
            "total-limit": (20 * MEBIBYTE, 20 * MEBIBYTE, MEBIBYTE),
        }.get(model, (20 * MEBIBYTE,) * 2 if not operation.endswith("-async") else (4,))
        if content_type == multipart:
            part = (
                b'--example-boundary\r\nContent-Disposition: form-data; name="files";'
                b' filename="example.txt"\r\n\r\n'
            )
            payload = b"".join(part + b"x" * size + b"\r\n" for size in sizes)
            payload += b"--example-boundary--\r\n"
        else:
            encoded = (
                ["invalid!"]
                if model == "invalid-base64"
                else [base64.b64encode(b"x" * size).decode() for size in sizes]
            )
            payload = json.dumps(
                {
                    "sources": [
                        {"kind": "file", "filename": "example.txt", "base64_string": item}
                        for item in encoded
                    ]
                }
            ).encode()
    request_headers = {
        ":method": method,
        ":path": path,
        "authorization": f"Bearer {SECRET}",
        "content-type": content_type,
        "content-length": str(len(payload)),
    }
    if operation == "audio-diarization-stream" and model != "no-upgrade":
        request_headers |= {
            "upgrade": "websocket",
            "connection": "keep-alive, Upgrade",
            "sec-websocket-version": "13",
            "sec-websocket-key": "dGhlIHNhbXBsZSBub25jZQ==",
        }
    initial = header_request(request_headers, end_of_stream=method == "GET", policy=None)
    messages = [initial, body_request(payload, policy=None)] if method == "POST" else [initial]
    for message in messages:
        message.metadata_context.filter_metadata[NATIVE_ADMISSION].update(metadata)
    context = Mock()
    context.invocation_metadata.return_value = (("x-request-id", "native-request"),)
    settings = Settings(
        native=NativeSettings(enabled=True),
        grpc_max_receive_message_bytes=56 * MEBIBYTE + 65_536,
    )
    docling = Mock(spec=DoclingClient)
    servicer = ExtProcServicer(engine_client, settings, docling)

    async def requests():
        for message in messages:
            yield message

    with patch.object(engine_client, "analyze_request", new_callable=AsyncMock) as analyze:
        replies = [reply async for reply in servicer.Process(requests(), context)]
    analyze.assert_not_awaited()
    assert docling.mock_calls == []
    assert all(SECRET not in str(reply.dynamic_metadata) for reply in replies)
    if status:
        assert replies[-1].immediate_response.status.code == status
        assert all(NATIVE_PROOF not in reply.dynamic_metadata.fields for reply in replies)
        return
    assert len(replies) == (2 if method == "POST" else 1)
    assert len(replies[0].request_headers.response.header_mutation.set_headers) == 0
    proof = MessageToDict(replies[-1].dynamic_metadata)[NATIVE_PROOF]
    assert proof == {
        key: metadata[key]
        for key in (
            "contract_version",
            "request_id",
            "principal_id",
            "binding_id",
            "destination_id",
            "operation_id",
            "policy_revision",
        )
    }
    assert method == "GET" or NATIVE_PROOF not in replies[0].dynamic_metadata.fields
    mutation = replies[-1].request_body.response
    if expected_body:
        assert mutation.body_mutation.body == expected_body
        assert [
            (item.header.key, item.header.value) for item in mutation.header_mutation.set_headers
        ] == [("content-length", str(len(expected_body)))]
    else:
        assert not mutation.HasField("body_mutation")


@pytest.mark.parametrize(
    "source,grant,status",
    [
        ("global", None, 403),
        ("global", "company-use", 403),
        ("global", "global-use", None),
        ("none", None, None),
    ],
)
async def test_global_use_requires_extra_permission_and_strips_credentials(
    admission, engine_client, source, grant, status
):
    context = admission["request_context"]
    context["provider_credential_source"] = source
    if source == "none":
        context["provider_id"] = None
    if grant:
        context["permissions"].append(f"provider:openai:{grant}")
    original = headers()
    if source == "none":
        del original["authorization"]
    handler = StreamHandler(engine_client)
    reply = await handler.handle(header_request(original, policy=admission))
    assert reply is not None
    if source == "global":
        assert "authorization" in reply.request_headers.response.header_mutation.remove_headers
    assert SECRET not in repr(vars(handler))
    if status:
        with pytest.raises(GatewayPolicyError) as rejected:
            await handler.handle(body_request(body(), policy=admission))
        assert rejected.value.status_code == status
    else:
        result = await handler.handle(body_request(body(), policy=admission))
        assert result is not None
        assert result.HasField("request_body")
        context = MessageToDict(result.dynamic_metadata)["neurwerk.request_context"]
        assert context["billing_classification"] == (
            "global_api" if source == "global" else "unknown"
        )
        assert context["usage_completeness"] == "unknown"
        assert context["target_credential_mode"] == source


@pytest.mark.parametrize("source", ["company", "caller_supplied"])
async def test_legacy_sources_fail_before_analysis(admission, engine_client, source):
    admission["request_context"]["provider_credential_source"] = source
    with patch.object(engine_client, "analyze_request", new_callable=AsyncMock) as analyze:
        replies = await exchange(engine_client, [header_request(headers(), policy=admission)])
    analyze.assert_not_awaited()
    assert replies[-1].immediate_response.status.code == 503


def test_old_admission_version_is_rejected(admission):
    admission["contract_version"] = 5
    with pytest.raises(ValidationError):
        AdmissionEnvelope.model_validate(admission)


@pytest.mark.parametrize(
    "field,value",
    [
        (":method", "GET"),
        (":path", "/v1/chat/completions?key=credential-sentinel"),
        ("content-type", "multipart/form-data"),
        ("content-encoding", "gzip"),
        ("x-api-key", SECRET),
        ("x-goog-api-key", SECRET),
        ("cookie", SECRET),
        ("authorization", "Basic credential-sentinel"),
    ],
)
async def test_wrong_transport_or_credential_location_is_rejected_without_retention(
    admission, engine_client, field, value
):
    handler = StreamHandler(engine_client)
    if field in {"x-api-key", "x-goog-api-key", "cookie"}:
        reply = await handler.handle(header_request(headers(**{field: value}), policy=admission))
        assert reply is not None
        assert field in reply.request_headers.response.header_mutation.remove_headers
        assert SECRET not in repr(vars(handler)) + str(reply)
        return
    with pytest.raises(GatewayPolicyError):
        await handler.handle(header_request(headers(**{field: value}), policy=admission))
    assert handler.request_headers == {}
    assert SECRET not in repr(vars(handler))


@pytest.mark.parametrize("codex", [False, True])
@pytest.mark.parametrize("legacy_form", ["single", "duplicate", "combined"])
async def test_sensitive_headers_are_preserved_or_removed_without_value_copies(
    admission, engine_client, caplog, codex, legacy_form
):
    caplog.set_level("DEBUG")
    if codex:
        admission["request_context"]["protocol_profile"] = "openai-codex-responses-v1"
    original = headers(
        **{
            "x-neurwerk-authorization": f"Bearer {SECRET}",
            "Authorization-Neurwerk": f"Bearer {SECRET}",
            "proxy-authorization": SECRET,
            "x-agentgateway-auth-context": SECRET,
            "X-Neurwerk-Credential-Mode": SECRET,
        }
    )
    if codex:
        original.update(
            {":path": "/bindings/openai-api/v1/responses", "chatgpt-account-id": "account-1"}
        )
    event = header_request(original, policy=admission)
    for item in list(event.request_headers.headers.headers):
        if item.key.lower() in {
            "authorization-neurwerk",
            "x-neurwerk-authorization",
            "x-neurwerk-credential-mode",
        }:
            if legacy_form == "duplicate":
                event.request_headers.headers.headers.add(
                    key=item.key.swapcase(), raw_value=item.raw_value
                )
            elif legacy_form == "combined":
                item.raw_value += b", " + item.raw_value
    handler = StreamHandler(engine_client)
    reply = await handler.handle(event)
    assert reply is not None
    mutation = reply.request_headers.response.header_mutation
    upstream = {
        name: value
        for name, value in original.items()
        if name.lower() not in mutation.remove_headers
    }
    assert upstream["authorization"] == original["authorization"]
    if codex:
        assert upstream["chatgpt-account-id"] == "account-1"
    assert set(mutation.remove_headers) == {
        "x-neurwerk-authorization",
        "authorization-neurwerk",
        "proxy-authorization",
        "x-agentgateway-auth-context",
        "x-neurwerk-credential-mode",
    }
    assert not mutation.set_headers
    assert SECRET not in repr(vars(handler)) + str(reply)
    with patch.object(
        engine_client, "analyze_request", wraps=engine_client.analyze_request
    ) as analyze:
        reply = await handler.handle(
            body_request(body(responses=codex, stream=True), policy=admission)
        )
        analyze.assert_awaited_once()
        assert SECRET not in repr(analyze.call_args)
    assert SECRET not in str(reply) + repr(vars(handler)) + caplog.text
    response = await handler.handle(
        response_headers(
            "text/event-stream",
            extra_headers={
                "set-cookie": SECRET,
                "authorization": SECRET,
                "Authorization-Neurwerk": SECRET,
                "X-Neurwerk-Credential-Mode": SECRET,
            },
            policy=admission,
        )
    )
    assert response is not None
    assert {
        "set-cookie",
        "authorization",
        "authorization-neurwerk",
        "x-neurwerk-credential-mode",
    } <= set(response.response_headers.response.header_mutation.remove_headers)
    assert SECRET not in repr(vars(handler)) + str(response) + caplog.text


@pytest.mark.parametrize(
    "source,selector", [("global", "override"), ("none", "global"), ("override", "global")]
)
async def test_selector_cannot_replace_trusted_credential_source(
    admission, engine_client, source, selector
):
    context = admission["request_context"]
    context["provider_credential_source"] = source
    if source == "global":
        context["permissions"].append("provider:openai:global-use")
    admission["destination_policy"]["models"]["example-chat"] = False
    original = headers(**{"x-neurwerk-credential-mode": selector})
    del original["authorization"]
    handler = StreamHandler(engine_client)
    with patch.object(engine_client, "analyze_request", new_callable=AsyncMock) as analyze:
        if source == "override":
            with pytest.raises(GatewayPolicyError) as rejected:
                await handler.handle(header_request(original, policy=admission))
            assert rejected.value.code == "provider_credential_required"
        else:
            reply = await handler.handle(header_request(original, policy=admission))
            assert reply is not None
            assert "x-neurwerk-credential-mode" in (
                reply.request_headers.response.header_mutation.remove_headers
            )
            result = await handler.handle(body_request(body(), policy=admission))
            assert result is not None
            resolved = MessageToDict(result.dynamic_metadata)["neurwerk.request_context"]
            assert resolved["provider_credential_source"] == source
            assert resolved["target_credential_mode"] == source
        analyze.assert_not_awaited()


async def test_mcp_selector_is_stripped_without_retention(engine_client, caplog):
    caplog.set_level("DEBUG")
    handler = StreamHandler(engine_client)
    original = mcp_headers() | {"X-Neurwerk-Credential-Mode": SECRET}
    reply = await handler.handle(header_request(original, policy=mcp_policy()))
    assert reply is not None and reply.HasField("request_headers")
    assert "x-neurwerk-credential-mode" in (
        reply.request_headers.response.header_mutation.remove_headers
    )
    assert SECRET not in repr(vars(handler)) + str(reply) + caplog.text
    assert handler.admission is not None
    assert handler.admission.request_context.provider_credential_source == "none"


@pytest.mark.parametrize("status", [401, 403, 429])
async def test_provider_rejection_keeps_status_without_consuming_or_echoing_credentials(
    admission, engine_client, caplog, status
):
    async def requests():
        yield header_request(headers(), policy=admission)
        yield body_request(body(), policy=admission)
        yield response_headers(
            "application/json",
            status=status,
            extra_headers={"set-cookie": SECRET, "www-authenticate": SECRET},
            policy=admission,
        )
        pytest.fail("provider error body must not be consumed")

    replies = [
        reply async for reply in ExtProcServicer(engine_client).Process(requests(), object())
    ]
    assert replies[-1].immediate_response.status.code == status
    assert SECRET not in str(replies) + caplog.text


@pytest.mark.parametrize(
    "reason", ["limit", "invalid_json", "permission", "changed_metadata", "overload"]
)
async def test_v5_rejections_do_not_disclose_content(admission, engine_client, caplog, reason):
    settings = Settings(max_request_bytes=1024)
    servicer = ExtProcServicer(engine_client, settings)
    payload = body()
    body_policy = deepcopy(admission)
    if reason == "limit":
        payload = SECRET.encode() * 200
    elif reason == "invalid_json":
        payload = SECRET.encode()
    elif reason == "permission":
        admission["request_context"]["permissions"] = []
        body_policy = deepcopy(admission)
    elif reason == "changed_metadata":
        body_policy = MODEL_POLICY
    elif reason == "overload":
        servicer._buffered_bytes = 4 * settings.max_request_bytes

    async def requests():
        yield header_request(headers(), policy=admission)
        yield body_request(payload, policy=body_policy)

    replies = [reply async for reply in servicer.Process(requests(), object())]
    assert replies[-1].HasField("immediate_response")
    assert SECRET not in str(replies) + caplog.text


@pytest.mark.parametrize(
    "change",
    [
        "profile",
        "operation",
        "reasoning",
        "partial_body",
        "background",
        "history",
        "raw_attachment",
    ],
)
async def test_unqualified_features_stop_before_analysis(admission, engine_client, change):
    payload = body()
    request_headers = headers()
    if change == "profile":
        admission["request_context"]["protocol_profile"] = "chatgpt-web-v1"
    elif change == "operation":
        admission["request_context"]["operation_id"] = "history"
    elif change == "reasoning":
        data = json.loads(payload)
        data["messages"].append(
            {
                "role": "assistant",
                "content": "text",
                "reasoning_details": [{"type": "unqualified", "text": SECRET}],
            }
        )
        payload = json.dumps(data).encode()
    elif change in {"background", "history"}:
        admission["request_context"]["protocol_profile"] = "openai-responses-v1"
        request_headers[":path"] = "/bindings/openai-api/v1/responses"
        data = json.loads(body(responses=True))
        data["background" if change == "background" else "previous_response_id"] = (
            True if change == "background" else "provider-history"
        )
        payload = json.dumps(data).encode()
    elif change == "raw_attachment":
        admission["destination_policy"] = {
            **MODEL_POLICY,
            "principal_id": "example-subject",
            "models": {"example-chat": False},
            "attachment_modes": {"example-chat": "passthrough"},
        }
        payload = json.dumps(
            {
                "model": "example-chat",
                "messages": [
                    {"role": "user", "content": [{"type": "input_audio", "data": SECRET}]}
                ],
            }
        ).encode()
    with patch.object(engine_client, "analyze_request", new_callable=AsyncMock) as analyze:
        replies = await exchange(
            engine_client,
            [
                header_request(request_headers, policy=admission),
                body_request(payload, policy=admission, end_of_stream=change != "partial_body"),
            ],
        )
    assert replies[-1].immediate_response.status.code == 400
    analyze.assert_not_awaited()


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("source_only", [False, True])
async def test_reroute_requires_global_source_and_explicit_local_permission(
    engine_client, engine_reply, admission, cached, source_only
):
    engine_reply.update(
        decision="reroute",
        remote_allowed=False,
        route_class="local",
        applied_actions=["reroute"],
        reversal={},
        request=json.loads(request_json()),
        report={
            "rows": [
                {
                    "entity_type": "PERSON",
                    "action": "reroute",
                    "detected_count": 1,
                    "transformed_count": 0,
                    "unique_transformed_count": 0,
                }
            ]
        },
    )
    request_body = body()
    if source_only:
        marker = "<NEURWERK_MCP_SOURCES>MCP_TOOL_SALESFORCE</NEURWERK_MCP_SOURCES>"
        request_body = request_body.replace(b"Jane Doe", marker.encode())
        engine_reply["request"]["messages"][0]["content"] = marker
        engine_reply.update(
            entities=["MCP_TOOL_SALESFORCE"], entity_counts={"MCP_TOOL_SALESFORCE": 1}
        )
        engine_reply["report"]["rows"][0]["entity_type"] = "MCP_TOOL_SALESFORCE"
        engine_reply["analysis"].update(scan_performed=False, duration_ms=None)
        admission["destination_policy"]["models"]["example-chat"] = False
    if cached:
        engine_reply["analysis"].update(
            source="cached_decision",
            scan_performed=False,
            duration_ms=None,
            cached_decision_applied=True,
        )
    replies = await exchange(
        engine_client,
        [header_request(headers(), policy=admission), body_request(request_body, policy=admission)],
    )
    assert replies[-1].immediate_response.status.code == 403
    assert "unsupported_reroute" in replies[-1].immediate_response.body
    admission["model_bindings"]["example-chat"]["allowed_reroutes"] = ["local"]
    admission["reroute_targets"] = {
        "local": {
            "binding_id": "local-binding",
            "upstream_model": "local-provider-model",
            "required_permissions": ["llm:invoke", "model:local:invoke"],
            "content_tracing_enabled": True,
        }
    }
    admission["request_context"]["provider_credential_source"] = "global"
    admission["request_context"]["permissions"].append("provider:openai:global-use")
    for allowed in (False, True):
        if allowed:
            admission["request_context"]["permissions"].append("model:local:invoke")
        replies = await exchange(
            engine_client,
            [
                header_request(headers(), policy=admission),
                body_request(request_body, policy=admission),
            ],
        )
        if not allowed:
            assert replies[-1].immediate_response.status.code == 403
            assert "permission_denied" in replies[-1].immediate_response.body
        else:
            assert replies[-1].HasField("request_body")
            context = MessageToDict(replies[-1].dynamic_metadata)["neurwerk.request_context"]
            assert context["dispatch_binding_id"] == "local-binding"
            assert context["dispatch_destination_id"] == "local"
            assert context["resolved_model"] == "local-provider-model"
            assert context["destination_id"] == "example-chat"
            assert context["provider_credential_source"] == "global"
            assert context["target_credential_mode"] == "none"
            assert context["request_text_inspection"] == (
                "disabled" if source_only else "cached_decision" if cached else "scanned"
            )
            assert context["content_tracing_enabled"] is False
            assert context["billing_classification"] == "unknown"


def test_legacy_schema_does_not_accept_v5_fields(admission):
    with pytest.raises(TrustedMetadataError):
        metadata_from_request(
            header_request(policy=MODEL_POLICY | {"request_context": admission["request_context"]})
        )
    assert isinstance(metadata_from_request(header_request(policy=admission)), AdmissionEnvelope)


def test_admission_nested_policy_and_bindings_cannot_be_modified(admission):
    admission["destination_policy"]["image_reroutes"] = {"example-chat": {"local": "local-chat"}}
    envelope = AdmissionEnvelope.model_validate(admission)
    policy = envelope.destination_policy
    assert policy.destination_kind == "model"
    for mapping, key, value in [
        (policy.models, "example-chat", False),
        (policy.image_reroutes["example-chat"], "local", "other-model"),
        (policy.attachment_modes, "example-chat", "passthrough"),
        (envelope.model_bindings, "example-chat", None),
    ]:
        with pytest.raises(TypeError):
            operator.setitem(mapping, key, value)  # ty: ignore[no-matching-overload]
    assert envelope.model_dump(mode="json", exclude_unset=True) == admission


@pytest.mark.parametrize("changed", ["upstream", "pii", "trace", "explicit_default"])
async def test_complete_wire_envelope_stays_locked_after_resolution(
    admission, engine_client, changed
):
    handler = StreamHandler(engine_client)
    await handler.handle(header_request(headers(), policy=admission))
    envelope = handler.admission
    await handler.handle(body_request(body(), policy=admission))
    assert handler.admission is envelope
    if changed == "upstream":
        admission["model_bindings"]["example-chat"]["upstream_model"] = "other-model"
    elif changed == "pii":
        admission["destination_policy"]["models"]["example-chat"] = False
    elif changed == "trace":
        admission["model_bindings"]["example-chat"]["content_tracing_enabled"] = True
    else:
        admission["destination_policy"]["account_email"] = None
    with pytest.raises(TrustedMetadataError):
        await handler.handle(response_headers("application/json", policy=admission))
    assert handler.admission is envelope


@pytest.mark.parametrize(
    "requested", ["example-chat", "provider-chat", "other-chat", "other-provider-chat"]
)
async def test_two_model_selection_never_mixes_pii_tracing_grants_or_upstream(
    admission, engine_client, requested
):
    admission["destination_policy"] = {
        **MODEL_POLICY,
        "principal_id": "example-subject",
        "models": {"example-chat": True, "other-chat": False},
    }
    admission["model_bindings"]["other-chat"] = {
        "upstream_model": "other-provider-chat",
        "required_permissions": ["llm:invoke", "model:other-chat:invoke", "extra:invoke"],
        "content_tracing_enabled": True,
    }
    handler = StreamHandler(engine_client)
    await handler.handle(header_request(headers(), policy=admission))
    if "other" in requested:
        with pytest.raises(GatewayPolicyError) as denied:
            await handler.handle(body_request(body(requested), policy=admission))
        assert denied.value.code == "permission_denied"
    admission["request_context"]["permissions"] += ["model:other-chat:invoke", "extra:invoke"]
    handler = StreamHandler(engine_client)
    await handler.handle(header_request(headers(), policy=admission))
    result = await handler.handle(body_request(body(requested), policy=admission))
    assert result is not None
    context = handler.request_context
    assert context is not None
    other = "other" in requested
    assert context.destination_id == ("other-chat" if other else "example-chat")
    assert context.pii_policy.enabled is not other
    assert context.content_tracing_enabled is other
    expected = "other-provider-chat" if other else "provider-chat"
    forwarded = result.request_body.response.body_mutation.body or body(requested)
    assert json.loads(forwarded)["model"] == context.destination_id
    assert context.resolved_model == expected


async def test_attachment_conversion_uses_the_same_alias_selection(admission, engine_reply):
    calls = []

    def analyze(request):
        calls.append(json.loads(request.content))
        return httpx.Response(200, json=segment_reply(engine_reply))

    engine_client = EngineClient(
        EngineSettings(base_url="https://engine.example.test"),
        mock_http_session(transport=httpx.MockTransport(analyze)),
    )
    admission["destination_policy"]["document_modes"]["example-chat"] = "extract-text"
    admission["destination_policy"]["face_protection"]["example-chat"] = True
    docling = Mock(convert=AsyncMock(return_value=["Jane Doe"]))
    handler = StreamHandler(engine_client, docling=docling)
    await handler.handle(header_request(headers(), policy=admission))
    payload = {
        "model": "provider-chat",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "file", "file": {"file_data": "data:text/plain;base64,SmFuZSBEb2U="}}
                ],
            }
        ],
    }
    reply = await handler.handle(body_request(json.dumps(payload).encode(), policy=admission))
    assert reply is not None and reply.HasField("request_body")
    docling.convert.assert_awaited_once()
    forwarded = json.loads(reply.request_body.response.body_mutation.body)
    assert forwarded["model"] == "example-chat"
    assert [wire["destination_model"] for wire in calls] == ["example-chat"]
    assert SECRET not in str(docling.convert.call_args)
    assert "Jane Doe" not in str(forwarded)
    assert REVERSIBLE_TOKEN in str(forwarded)


@pytest.mark.parametrize("pii", [False, True])
async def test_response_trailers_strip_credentials_and_empty_eos_keeps_compatibility(
    admission, engine_client, pii
):
    admission["destination_policy"]["models"]["example-chat"] = pii
    handler = StreamHandler(engine_client)
    await handler.handle(header_request(headers(), policy=admission))
    await handler.handle(body_request(body(stream=True), policy=admission))
    await handler.handle(response_headers("text/event-stream", policy=admission))
    frames = b"".join(event_bytes("chat", event) for event in stream_events("chat"))
    await handler.handle(response_body(frames, end_of_stream=False, policy=admission))
    reply = await handler.handle(response_body(b"", policy=None))
    assert reply is not None and reply.HasField("response_body")
    trailers = add_policy(
        ext_proc_pb2.ProcessingRequest(
            response_trailers={
                "trailers": {
                    "headers": [
                        {"key": name, "raw_value": SECRET.encode()}
                        for name in [
                            "set-cookie",
                            "x-goog-api-key",
                            "x-neurwerk-authorization",
                            "X-Neurwerk-Credential-Mode",
                        ]
                    ]
                }
            }
        ),
        admission,
    )
    result = await handler.handle(trailers)
    assert result is not None
    assert set(result.response_trailers.header_mutation.remove_headers) == {
        "set-cookie",
        "x-goog-api-key",
        "x-neurwerk-authorization",
        "x-neurwerk-credential-mode",
    }
    assert SECRET not in repr(vars(handler)) + str(result)


@pytest.mark.parametrize("pii", [False, True])
@pytest.mark.parametrize("sse", [False, True])
async def test_in_band_provider_error_never_echoes_error_content(
    admission, engine_client, caplog, pii, sse
):
    admission["destination_policy"]["models"]["example-chat"] = pii
    payload = json.dumps({"error": {"message": SECRET}}).encode()
    context = FakeAioContext()
    replies = []

    async def requests():
        yield header_request(headers(), policy=admission)
        yield body_request(body(stream=sse), policy=admission)
        yield response_headers("text/event-stream" if sse else "application/json", policy=admission)
        yield response_body(b"data: " + payload + b"\n\n" if sse else payload, policy=admission)

    async def collect():
        async for reply in ExtProcServicer(engine_client).Process(requests(), context):
            replies.append(reply)

    if sse:
        with pytest.raises(StreamAbortedError):
            await collect()
    else:
        await collect()
        assert replies[-1].immediate_response.status.code == 503
    assert SECRET not in str(replies) + caplog.text + context.details
    # A later rejection must not overwrite the delivered request facts with success.
    assert all(
        not reply.dynamic_metadata.fields for reply in replies if not reply.HasField("request_body")
    )


@pytest.mark.parametrize(
    "invalid",
    ["missing", "duplicate", "combined", "conflicting_encodings", "no_credential_mode", "length"],
)
async def test_ambiguous_or_missing_transport_is_rejected(admission, engine_client, invalid):
    event = header_request(headers(), policy=admission)
    if invalid == "missing":
        event.request_headers.headers.headers.pop()
    elif invalid == "duplicate":
        event.request_headers.headers.headers.add(
            key="Authorization", raw_value=f"Bearer {SECRET}".encode()
        )
    elif invalid == "conflicting_encodings":
        event.request_headers.headers.headers[-1].value = "Bearer another-credential"
    elif invalid == "combined":
        event.request_headers.headers.headers[-1].raw_value += f", Bearer {SECRET}".encode()
    elif invalid == "no_credential_mode":
        admission["request_context"]["provider_credential_source"] = "none"
        event = header_request(headers(), policy=admission)
        reply = await StreamHandler(engine_client).handle(event)
        assert reply is not None
        assert "authorization" in reply.request_headers.response.header_mutation.remove_headers
        assert SECRET not in str(reply)
        return
    else:
        event = header_request(headers(**{"content-length": "99999"}), policy=admission)
    with patch.object(engine_client, "analyze_request", new_callable=AsyncMock) as analyze:
        replies = await exchange(engine_client, [event, body_request(body(), policy=admission)])
    analyze.assert_not_awaited()
    assert replies[-1].immediate_response.status.code in {400, 401}
    assert SECRET not in str(replies)


@pytest.mark.parametrize("key_kind", ["personal", "managed"])
async def test_notice_identity_uses_neurwerk_key_and_existing_cache(
    admission, engine_client, key_kind
):
    admission["request_context"].update(
        identity_source="neurwerk-api-key",
        credential_context_version="1",
        credential_id="example-key",
        credential_kind=key_kind,
    )
    calls = []

    def lookup(request):
        calls.append(dict(request.url.params))
        assert SECRET not in str(request.url) + str(request.headers)
        return httpx.Response(200, json=DEFAULT_PREFERENCES.model_dump())

    async with mock_http_session(
        transport=httpx.MockTransport(lookup), base_url="https://studio.example.test"
    ) as http:
        preferences = NoticePreferencesClient(
            NoticePreferencesSettings(
                enabled=True, ca_cert="ca", client_cert="cert", client_key="key"
            ),
            http,
        )
        for _ in range(2):
            handler = StreamHandler(engine_client, preferences_client=preferences)
            await handler.handle(header_request(headers(), policy=admission))
        expected = {"principal_id": "example-subject"}
        if key_kind == "personal":
            expected["credential_id"] = "example-key"
        assert calls == [expected]


@pytest.mark.parametrize(
    "profile",
    ["openai-chat-completions-v1", "openai-responses-v1", "openai-codex-responses-v1"],
)
@pytest.mark.parametrize(
    "mode,prefix,api_prefix,accepted",
    [
        ("api", "/bindings/openai-api", None, True),
        ("api", "", None, False),
        ("api", "/bindings/another-binding", None, False),
        ("forward_proxy", "/bindings/openai-api", None, False),
        ("forward_proxy", "", None, True),
        ("api", "/arbitrary", None, False),
        ("api", "/bindings/openai-api/..", None, False),
        ("api", "/bindings/openai-api%2f", None, False),
        ("api", "/openai/api", "/openai/api", True),
        ("api", "/openai/api-other", "/openai/api", False),
        ("api", "/bindings/openai-api", "/openai/api", False),
        ("api", "/openai/api/..", "/openai/api", False),
        ("forward_proxy", "", "/openai/api", True),
        ("forward_proxy", "/openai/api", "/openai/api", False),
    ],
)
async def test_api_mount_uses_only_verified_binding_for_validation(
    admission, engine_client, engine_reply, profile, mode, prefix, api_prefix, accepted
):
    # Ordinary Engine passes classify content without requesting a reroute.
    engine_reply.update(
        decision="pass",
        entities=[],
        entity_counts={},
        applied_actions=[],
        route_class="general",
        request=json.loads(request_json()),
        report={"rows": []},
        reversal={},
    )
    admission["request_context"]["entry_mode"] = mode
    admission["request_context"]["api_path_prefix"] = api_prefix
    admission["request_context"]["protocol_profile"] = profile
    responses = profile != "openai-chat-completions-v1"
    operation = "/v1/responses" if responses else "/v1/chat/completions"
    if profile == "openai-codex-responses-v1" and mode == "forward_proxy":
        operation = "/backend-api/codex/responses"
    path = prefix + operation
    handler = StreamHandler(engine_client)
    event = header_request(
        headers(**{":path": path, "x-forwarded-prefix": prefix}), policy=admission
    )
    with patch.object(
        engine_client, "analyze_request", wraps=engine_client.analyze_request
    ) as analyze:
        if not accepted:
            with pytest.raises(GatewayPolicyError):
                await handler.handle(event)
            analyze.assert_not_awaited()
            assert handler.request_headers == {}
            return
        reply = await handler.handle(event)
        assert reply is not None and not reply.request_headers.response.header_mutation.set_headers
        assert handler.request_headers[":path"] == path
        reply = await handler.handle(
            body_request(body("provider-chat", responses=responses), policy=admission)
        )
        assert reply is not None and reply.HasField("request_body")
        assert not any(
            h.header.key == ":path" for h in reply.request_body.response.header_mutation.set_headers
        )
        forwarded = json.loads(reply.request_body.response.body_mutation.body)
        assert forwarded["model"] == "example-chat"
        assert handler.request_context is not None
        assert handler.request_context.resolved_model == "provider-chat"
        analyze.assert_awaited_once()


@pytest.mark.parametrize(
    "prefix",
    [
        "",
        "/",
        "/Openai/api",
        "/-openai/api",
        "/openai//api",
        "/openai/../api",
        "/openai/./api",
        "/openai/%61pi",
        "/openai/api?x=1",
        "/openai/api#fragment",
        "/openai/api/",
        "/openai/api\n",
        "/openai\\api",
        1,
        "/" + "a" * 256,
    ],
)
async def test_api_prefix_rejects_ambiguous_trusted_mounts(admission, engine_client, prefix):
    admission["request_context"]["api_path_prefix"] = prefix
    handler = StreamHandler(engine_client)
    with pytest.raises(TrustedMetadataError):
        await handler.handle(header_request(headers(), policy=admission))
    assert handler.request_headers == {}


@pytest.mark.parametrize(
    "profile,mode,path",
    [
        ("openai-codex-responses-v1", "api", "/openai/api"),
        ("openai-codex-responses-v1", "api", "/openai/api/backend-api/codex/responses"),
        ("openai-codex-responses-v1", "forward_proxy", "/v1/responses"),
        ("openai-codex-responses-v1", "forward_proxy", "/backend-api/codex/responses/"),
        ("openai-codex-responses-v1", "forward_proxy", "/backend-api/codex/responses?x=1"),
        ("openai-codex-responses-v1", "api", "/openai/api/v1/responses/"),
        ("openai-codex-responses-v1", "api", "/openai/api/v1/responses?x=1"),
        ("openai-responses-v1", "forward_proxy", "/backend-api/codex/responses"),
    ],
)
async def test_responses_paths_are_exact_and_profile_specific(
    admission, engine_client, profile, mode, path
):
    admission["request_context"].update(
        protocol_profile=profile, entry_mode=mode, api_path_prefix="/openai/api"
    )
    handler = StreamHandler(engine_client)
    with pytest.raises(GatewayPolicyError):
        await handler.handle(header_request(headers(**{":path": path}), policy=admission))
    assert handler.request_headers == {}


@pytest.mark.parametrize("binding", [".", "..", "a/..", "a\\b", "a%2fb", "a%5cb", "%2e%2e"])
async def test_binding_id_cannot_be_an_ambiguous_path_segment(admission, engine_client, binding):
    admission["request_context"]["binding_id"] = binding
    handler = StreamHandler(engine_client)
    with pytest.raises(TrustedMetadataError):
        await handler.handle(
            header_request(
                headers(**{":path": f"/bindings/{binding}/v1/chat/completions"}), policy=admission
            )
        )
    assert handler.request_headers == {}
