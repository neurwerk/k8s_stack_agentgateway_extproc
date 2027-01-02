"""Native extraction, routing and streaming boundaries with synthetic credentials."""

import asyncio
import json
from copy import deepcopy
from pathlib import Path

import httpx
import pytest
from google.protobuf.json_format import MessageToDict
from neurwerk_request_segments import extract_request, parse_request
from pydantic import ValidationError

from agentgateway_extproc.config.settings import EngineSettings, Settings
from agentgateway_extproc.controllers.grpc_servicer import ExtProcServicer
from agentgateway_extproc.lib.engine.client import EngineClient
from agentgateway_extproc.lib.notice.inject import NOTICE_HEADING
from agentgateway_extproc.lib.notice.preferences import NoticePreferences
from agentgateway_extproc.lib.pipeline import conversation
from agentgateway_extproc.lib.pipeline.conversation import ConversationState
from agentgateway_extproc.lib.pipeline.copilot_stream import CopilotCompletionStream
from agentgateway_extproc.lib.pipeline.guard import GUARD_INSTRUCTION
from agentgateway_extproc.lib.pipeline.mcp_sources import source_marker
from agentgateway_extproc.lib.pipeline.reasoning import response_reasoning_digest
from agentgateway_extproc.lib.pipeline.request import inspect_websocket_request
from agentgateway_extproc.lib.pipeline.response import WebSocketResponseProcessor
from agentgateway_extproc.lib.pipeline.sse import SseDecoder
from agentgateway_extproc.lib.pipeline.stream_handler import StreamHandler
from agentgateway_extproc.models.admission import COPILOT_SUBSCRIPTION
from agentgateway_extproc.models.exceptions import (
    GatewayPolicyError,
    InvalidEngineReplyError,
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
from .openai_fixtures import event_bytes
from .openai_fixtures import stream_events as openai_stream_events
from .test_fail_closed import FakeAioContext, StreamAbortedError
from .test_reasoning import reasoning_engine as reasoning_engine

FIXTURES = Path(__file__).parent / "fixtures"
CREDENTIAL = "provider-credential-sentinel"


@pytest.fixture(params=["anthropic", "google"])
def native(request):
    kind = request.param
    admission = json.loads((FIXTURES / "admission-v6.json").read_text())
    context = admission["request_context"]
    context.update(
        entry_mode="forward_proxy",
        protocol_profile="anthropic-messages-v1"
        if kind == "anthropic"
        else "google-generate-content-v1",
        operation_id="create" if kind == "anthropic" else "streamGenerateContent",
        provider_id=kind,
        binding_id=f"{kind}-api",
    )
    headers = {
        ":method": "POST",
        ":path": "/v1/messages"
        if kind == "anthropic"
        else "/v1beta/models/provider-chat:streamGenerateContent?alt=sse",
        "content-type": "application/json",
        "x-api-key" if kind == "anthropic" else "x-goog-api-key": CREDENTIAL,
    }
    if kind == "anthropic":
        headers["anthropic-version"] = "2023-06-01"
    return kind, admission, headers, json.loads((FIXTURES / f"{kind}-request.json").read_text())


@pytest.fixture
async def native_engine(engine_reply):
    calls = []

    def analyze(request):
        wire = json.loads(request.content)
        calls.append(wire)
        kind = "responses" if wire.get("stable_placeholders") else "chat"
        assert wire["api_version"] == "v2" and wire["request_kind"] == kind
        assert request.headers["x-pii-overlap-coverage"] == "counts"
        assert "model" not in wire and "messages" not in wire and "contents" not in wire
        assert CREDENTIAL not in str(request.headers) + request.content.decode()
        segments = wire["segments"]
        private_value = engine_reply["reversal"][REVERSIBLE_TOKEN]
        count = sum(segment["text"].count(private_value) for segment in segments)
        reply = deepcopy(engine_reply)
        reply.pop("request")
        reply.update(
            api_version="v2",
            route_class="general",
            segments=[
                {**segment, "text": segment["text"].replace(private_value, REVERSIBLE_TOKEN)}
                for segment in segments
            ],
        )
        reply["entity_counts"] = {
            "PERSON": count,
            **{row["entity_type"]: row["detected_count"] for row in reply["report"]["rows"][1:]},
        }
        reply["analysis"]["text_leaf_count"] = len(segments)
        reply["report"]["rows"][0].update(
            detected_count=count, transformed_count=count, unique_transformed_count=1
        )
        return httpx.Response(200, json=reply)

    async with mock_http_session(transport=httpx.MockTransport(analyze)) as http:
        yield EngineClient(EngineSettings(base_url="https://engine.example.test"), http), calls


def encoded(value):
    return json.dumps(value, ensure_ascii=False).encode()


def json_response(kind, text=REVERSIBLE_TOKEN):
    if kind == "anthropic":
        return {
            "id": "message-1",
            "type": "message",
            "role": "assistant",
            "model": "provider-chat",
            "content": [
                {"type": "text", "text": text},
                {
                    "type": "tool_use",
                    "id": "call-2",
                    "name": "lookup",
                    "input": {"person": text, "count": 1},
                },
            ],
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "usage": {"input_tokens": 20, "output_tokens": 10},
        }
    return {
        "candidates": [
            {
                "index": 0,
                "content": {
                    "role": "model",
                    "parts": [
                        {"text": text},
                        {
                            "functionCall": {
                                "id": "call-2",
                                "name": "lookup",
                                "args": {"person": text, "count": 1},
                            }
                        },
                    ],
                },
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 20,
            "candidatesTokenCount": 10,
            "totalTokenCount": 30,
        },
        "modelVersion": "provider-chat",
    }


def stream_events(kind, text=REVERSIBLE_TOKEN):
    if kind == "google":
        return [
            {
                "candidates": [
                    {"index": 0, "content": {"role": "model", "parts": [{"text": fragment}]}}
                ]
            }
            for fragment in [text[:12], text[12:]]
        ] + [
            {
                "candidates": [
                    {
                        "index": 0,
                        "content": {
                            "role": "model",
                            "parts": [
                                {"functionCall": {"name": "lookup", "args": {"person": text}}}
                            ],
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 20,
                    "candidatesTokenCount": 10,
                    "totalTokenCount": 30,
                },
            }
        ]
    message = json_response(kind)
    message.update(content=[], stop_reason=None)
    tool_json = json.dumps({"person": text, "quoted": 'a "quote"\nand newline'})
    return [
        {"type": "message_start", "message": message},
        {"type": "ping"},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        *[
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": fragment},
            }
            for fragment in [text[:12], text[12:]]
        ],
        {"type": "content_block_stop", "index": 0},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "tool_use", "id": "call-2", "name": "lookup", "input": {}},
        },
        *[
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "input_json_delta", "partial_json": fragment},
            }
            for fragment in [tool_json[:30], tool_json[30:]]
        ],
        {"type": "content_block_stop", "index": 1},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use", "stop_sequence": None},
            "usage": {"output_tokens": 10},
        },
        {"type": "message_stop"},
    ]


def sse_bytes(kind, events):
    return "".join(
        (f"event: {event['type']}\n" if kind == "anthropic" else "")
        + f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        for event in events
    ).encode()


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("summary", [False, True])
async def test_native_source_history_does_not_prefix_answers_with_pii_disabled(
    native, source_engine, streaming, summary
):
    kind, admission, headers, payload = native
    client, calls = source_engine
    admission["destination_policy"]["models"]["example-chat"] = False
    marker = source_marker(["MCP_TOOL_SALESFORCE"])
    if kind == "anthropic":
        payload["messages"][0]["content"] = marker + "business"
        payload["stream"] = streaming
    else:
        payload["contents"][0]["parts"][0]["text"] = marker + "business"
        if not streaming:
            admission["request_context"]["operation_id"] = "generateContent"
            headers[":path"] = "/v1beta/models/provider-chat:generateContent"
    handler = StreamHandler(client)
    await handler.handle(header_request(headers, policy=admission))
    await handler.handle(body_request(encoded(payload), policy=admission))
    assert calls[0]["mcp_sources"] == ["MCP_TOOL_SALESFORCE"]
    assert calls[0]["destination_model"] == "example-chat"
    assert calls[0]["text_pii_enabled"] is False
    await handler.handle(
        response_headers("text/event-stream" if streaming else "application/json", policy=admission)
    )
    expected = (marker if summary else "") + "Summary"
    text = expected + GUARD_INSTRUCTION
    if not streaming:
        reply = await handler.handle(
            response_body(encoded(json_response(kind, text)), policy=admission)
        )
        assert reply is not None
        result = json.loads(reply.response_body.response.body_mutation.streamed_response.body)
        actual = (
            result["content"][0]["text"]
            if kind == "anthropic"
            else result["candidates"][0]["content"]["parts"][0]["text"]
        )
        assert actual == expected
        return
    early = ""
    for event in stream_events(kind, text):
        reply = await handler.handle(
            response_body(sse_bytes(kind, [event]), end_of_stream=False, policy=admission)
        )
        if reply is not None:
            early += reply.response_body.response.body_mutation.streamed_response.body.decode()
        if "Summary" in early:
            assert ("NEURWERK_MCP_SOURCES" in early) is summary
    reply = await handler.handle(response_body(b"", policy=None))
    assert reply is not None
    early += reply.response_body.response.body_mutation.streamed_response.body.decode()
    frames = [json.loads(frame.data) for frame in SseDecoder().feed(early, final=True)]
    if kind == "anthropic":
        actual = "".join(
            frame["delta"]["text"]
            for frame in frames
            if frame["type"] == "content_block_delta" and frame["delta"]["type"] == "text_delta"
        )
    else:
        actual = "".join(
            part["text"]
            for frame in frames
            for candidate in frame.get("candidates", [])
            for part in candidate.get("content", {}).get("parts", [])
            if "text" in part
        )
    assert actual == expected


def test_native_segments_roundtrip_and_controls(native):
    kind, _, _, payload = native
    original = parse_request(payload, kind=kind)
    extracted = extract_request(original)
    assert extracted.protocol_kind == kind and extracted.request_kind == "chat"
    assert extracted.rebuild(extracted.segments).model_dump(exclude_unset=True) == payload
    assert len(extracted.segments) == 6
    transformed = extracted.rebuild(
        [
            segment.model_copy(update={"text": segment.text.replace("Jane Doe", REVERSIBLE_TOKEN)})
            for segment in extracted.segments
        ]
    )
    assert extract_request(transformed).control_shape() == extracted.control_shape()
    assert "Jane Doe" not in transformed.model_dump_json()
    assert "lookup" in transformed.model_dump_json() and "call-1" in transformed.model_dump_json()
    with pytest.raises(ValueError):
        extracted.rebuild(extracted.segments[:-1])


@pytest.mark.parametrize("pii", [False, True])
@pytest.mark.parametrize("alias", [False, True])
async def test_native_inspection_routing_and_metadata(native, native_engine, pii, alias):
    kind, admission, headers, payload = native
    client, calls = native_engine
    admission["destination_policy"]["models"]["example-chat"] = pii
    model = "provider-chat" if alias else "example-chat"
    if kind == "anthropic":
        payload["model"] = model
    else:
        headers[":path"] = headers[":path"].replace("provider-chat", model)
    handler = StreamHandler(client)
    head = await handler.handle(header_request(headers, policy=admission))
    assert head is not None
    credential_name = "x-api-key" if kind == "anthropic" else "x-goog-api-key"
    assert credential_name not in head.request_headers.response.header_mutation.remove_headers
    reply = await handler.handle(body_request(encoded(payload), policy=admission))
    assert reply is not None and reply.HasField("request_body")
    forwarded = json.loads(reply.request_body.response.body_mutation.body)
    assert forwarded["model"] == "example-chat"
    assert ("Jane Doe" in str(forwarded)) is not pii
    assert len(calls) == int(pii)
    if pii:
        assert calls[0]["destination_model"] == "example-chat"
    assert ("messages" in forwarded) is (kind == "anthropic")
    assert ("contents" in forwarded) is (kind == "google")
    metadata = MessageToDict(reply.dynamic_metadata)["neurwerk.request_context"]
    assert (
        metadata["destination_id"] == "example-chat"
        and metadata["resolved_model"] == "provider-chat"
    )
    assert metadata["requested_model"] == model
    assert metadata["usage_completeness"] == metadata["billing_classification"] == "unknown"
    assert metadata["request_text_inspection"] == ("scanned" if pii else "disabled")
    assert metadata["target_credential_mode"] == "override"
    assert CREDENTIAL not in str(reply) + repr(vars(handler))
    assert not any(
        h.header.key == ":path" for h in reply.request_body.response.header_mutation.set_headers
    )


@pytest.mark.parametrize("pii", [False, True])
async def test_native_json_restores_only_text_and_tool_values(native, native_engine, pii):
    kind, admission, headers, payload = native
    client, _ = native_engine
    if kind == "anthropic":
        payload["stream"] = False
    else:
        admission["request_context"]["operation_id"] = "generateContent"
        headers[":path"] = "/v1beta/models/provider-chat:generateContent"
    admission["destination_policy"]["models"]["example-chat"] = pii
    handler = StreamHandler(client)
    await handler.handle(header_request(headers, policy=admission))
    await handler.handle(body_request(encoded(payload), policy=admission))
    await handler.handle(response_headers("application/json", policy=admission))
    reply = await handler.handle(response_body(encoded(json_response(kind)), policy=admission))
    assert reply is not None
    restored = json.loads(reply.response_body.response.body_mutation.streamed_response.body)
    assert restored == json_response(kind, "Jane Doe" if pii else REVERSIBLE_TOKEN)
    assert not reply.dynamic_metadata.fields
    assert handler.reversal_map == {}


@pytest.mark.parametrize("chunk_size", [1, 4096])
async def test_native_sse_split_tokens_tools_usage_and_empty_eos(native, native_engine, chunk_size):
    kind, admission, headers, payload = native
    client, _ = native_engine
    handler = StreamHandler(client)
    await handler.handle(header_request(headers, policy=admission))
    await handler.handle(body_request(encoded(payload), policy=admission))
    await handler.handle(response_headers("text/event-stream", policy=admission))
    incoming = sse_bytes(kind, stream_events(kind))
    output = b""
    for position in range(0, len(incoming), chunk_size):
        reply = await handler.handle(
            response_body(
                incoming[position : position + chunk_size], end_of_stream=False, policy=admission
            )
        )
        if reply is not None:
            output += reply.response_body.response.body_mutation.streamed_response.body
    reply = await handler.handle(response_body(b"", policy=None))
    assert reply is not None
    output += reply.response_body.response.body_mutation.streamed_response.body
    events = [json.loads(event.data) for event in SseDecoder().feed(output.decode(), final=True)]
    assert "Jane Doe" in output.decode() and REVERSIBLE_TOKEN not in output.decode()
    if kind == "anthropic":
        tool = next(
            event for event in events if event.get("delta", {}).get("type") == "input_json_delta"
        )
        assert json.loads(tool["delta"]["partial_json"]) == {
            "person": "Jane Doe",
            "quoted": 'a "quote"\nand newline',
        }
        assert events[-1]["type"] == "message_stop"
        assert events[-2]["usage"]["output_tokens"] == 10
    else:
        assert events[-1]["usageMetadata"]["totalTokenCount"] == 30
        assert events[-1]["candidates"][0]["content"]["parts"][0]["functionCall"]["args"] == {
            "person": "Jane Doe"
        }
    assert handler.reversal_map == {}


@pytest.mark.parametrize(
    "failure", ["permission", "unknown_model", "credential", "feature", "content", "depth", "bytes"]
)
async def test_native_request_failures_precede_analysis(native, native_engine, failure):  # noqa: C901
    kind, admission, headers, payload = native
    client, calls = native_engine
    settings = Settings(max_request_bytes=1024) if failure == "bytes" else Settings()
    if failure == "permission":
        admission["request_context"]["permissions"] = []
    elif failure == "unknown_model":
        if kind == "anthropic":
            payload["model"] = "outside-binding"
        else:
            headers[":path"] = headers[":path"].replace("provider-chat", "outside-binding")
    elif failure == "credential":
        headers["authorization"] = f"Bearer {CREDENTIAL}"
    elif failure == "feature":
        payload["thinking" if kind == "anthropic" else "cachedContent"] = CREDENTIAL
    elif failure == "content":
        if kind == "anthropic":
            payload["messages"][0]["content"] = [{"type": "image", "source": {"data": CREDENTIAL}}]
        else:
            payload["contents"][0]["parts"] = [{"inlineData": {"data": CREDENTIAL}}]
    elif failure == "depth":
        nested = "Jane Doe"
        for _ in range(40):
            nested = {"nested": nested}
        if kind == "anthropic":
            payload["messages"][1]["content"][0]["input"] = nested
        else:
            payload["contents"][1]["parts"][0]["functionCall"]["args"] = nested
    else:
        if kind == "anthropic":
            payload["messages"][0]["content"] = "a" * 2000
        else:
            payload["contents"][0]["parts"][0]["text"] = "a" * 2000

    async def requests():
        yield header_request(headers, policy=admission)
        yield body_request(encoded(payload), policy=admission)

    replies = [
        reply async for reply in ExtProcServicer(client, settings).Process(requests(), object())
    ]
    if failure == "credential":
        assert "authorization" in replies[0].request_headers.response.header_mutation.remove_headers
        assert not replies[-1].HasField("immediate_response")
        assert CREDENTIAL not in str(replies)
        return
    assert replies[-1].HasField("immediate_response")
    assert replies[-1].immediate_response.status.code in {400, 403, 413}
    assert calls == []
    assert CREDENTIAL not in str(replies)


@pytest.mark.parametrize(
    "failure", ["error", "unknown_event", "truncated", "protocol_token", "unknown_token", "limit"]
)
async def test_native_stream_errors_abort_without_leaking_credentials(
    native, native_engine, caplog, failure
):
    kind, admission, headers, payload = native
    client, _ = native_engine
    events = stream_events(kind)
    settings = Settings(max_response_bytes=1024) if failure == "limit" else Settings()
    if failure == "error":
        events = [{"type": "error", "error": {"message": CREDENTIAL}}]
    elif failure == "unknown_event":
        events = [{"type": "unqualified_content", "data": CREDENTIAL}]
    elif failure == "truncated":
        events = events[:-1]
    elif failure == "protocol_token":
        if kind == "anthropic":
            events[0]["message"]["id"] = REVERSIBLE_TOKEN
        else:
            events[0]["responseId"] = REVERSIBLE_TOKEN
    elif failure == "unknown_token":
        events = stream_events(kind, "<REV_PERSON_aaaaaaaaaaaaaaaa_bbbbbbbbbbbbbbbb>")
    else:
        events = stream_events(kind, "a" * 2000)
    context = FakeAioContext()
    replies = []

    async def requests():
        yield header_request(headers, policy=admission)
        yield body_request(encoded(payload), policy=admission)
        yield response_headers("text/event-stream", policy=admission)
        yield response_body(sse_bytes(kind, events), policy=admission)

    with pytest.raises(StreamAbortedError):
        async for reply in ExtProcServicer(client, settings).Process(requests(), context):
            replies.append(reply)
    assert CREDENTIAL not in str(replies) + caplog.text + context.details


async def test_metadata_is_required_except_wholly_absent_empty_terminal_callback(
    native, native_engine
):
    _, admission, headers, payload = native
    client, _ = native_engine
    handler = StreamHandler(client)
    with pytest.raises(TrustedMetadataError):
        await handler.handle(header_request(headers, policy=None))
    await handler.handle(header_request(headers, policy=admission))
    with pytest.raises(TrustedMetadataError):
        await handler.handle(body_request(encoded(payload), policy=None))
    await handler.handle(body_request(encoded(payload), policy=admission))
    await handler.handle(response_headers("text/event-stream", policy=admission))
    partial = response_body(b"", policy=None)
    partial.metadata_context.filter_metadata["neurwerk.request_context"].update(
        {"request_id": "other"}
    )
    with pytest.raises(TrustedMetadataError):
        await handler.handle(partial)
    with pytest.raises(TrustedMetadataError):
        await handler.handle(response_body(b"data: {}\n\n", policy=None))
    changed = deepcopy(admission)
    changed["request_context"]["binding_id"] = "different-binding"
    with pytest.raises(TrustedMetadataError):
        await handler.handle(response_body(b"", policy=changed))


async def test_native_tool_restoration_preserves_json_escaping(native, native_engine, engine_reply):
    kind, admission, headers, payload = native
    client, _ = native_engine
    private_value = 'Jane "Doe"\n'
    engine_reply["reversal"][REVERSIBLE_TOKEN] = private_value
    payload = json.loads(json.dumps(payload).replace("Jane Doe", json.dumps(private_value)[1:-1]))
    handler = StreamHandler(client)
    await handler.handle(header_request(headers, policy=admission))
    await handler.handle(body_request(encoded(payload), policy=admission))
    await handler.handle(response_headers("text/event-stream", policy=admission))
    reply = await handler.handle(
        response_body(sse_bytes(kind, stream_events(kind)), policy=admission)
    )
    assert reply is not None
    events = [
        json.loads(event.data)
        for event in SseDecoder().feed(
            reply.response_body.response.body_mutation.streamed_response.body.decode(), final=True
        )
    ]
    if kind == "anthropic":
        call = next(
            event for event in events if event.get("delta", {}).get("type") == "input_json_delta"
        )
        assert json.loads(call["delta"]["partial_json"])["person"] == private_value
    else:
        assert (
            events[-1]["candidates"][0]["content"]["parts"][0]["functionCall"]["args"]["person"]
            == private_value
        )


@pytest.mark.parametrize(
    "failure", ["transport", "hosted_tool", "signature", "wrong_response_format"]
)
async def test_unqualified_native_features_and_transport_fail_closed(
    native, native_engine, failure
):
    kind, admission, headers, payload = native
    client, calls = native_engine
    if failure == "transport":
        if kind == "anthropic":
            headers["anthropic-beta"] = "unqualified-feature"
        else:
            headers[":path"] += "&key=" + CREDENTIAL
    elif failure == "hosted_tool":
        payload["tools"] = (
            [{"type": "web_search_20250305", "name": "web_search"}]
            if kind == "anthropic"
            else [{"googleSearch": {}}]
        )
    elif failure == "signature":
        if kind == "anthropic":
            payload["messages"][1]["content"] = [
                {"type": "thinking", "thinking": "Jane Doe", "signature": CREDENTIAL}
            ]
        else:
            payload["contents"][1]["parts"][0]["thoughtSignature"] = CREDENTIAL

    async def requests():
        yield header_request(headers, policy=admission)
        yield body_request(encoded(payload), policy=admission)
        yield response_headers("application/json", policy=admission)

    replies = [reply async for reply in ExtProcServicer(client).Process(requests(), object())]
    assert replies[-1].HasField("immediate_response")
    assert len(calls) == int(failure == "wrong_response_format")
    assert CREDENTIAL not in str(replies)


def test_native_extraction_does_not_accept_control_mutations(native):
    kind, _, _, payload = native
    original = extract_request(parse_request(payload, kind=kind))
    mutated = deepcopy(payload)
    if kind == "anthropic":
        mutated["messages"][1]["content"][0]["name"] = "different-tool"
    else:
        mutated["contents"][1]["parts"][0]["functionCall"]["name"] = "different-tool"
    assert (
        extract_request(parse_request(mutated, kind=kind)).control_shape()
        != original.control_shape()
    )


@pytest.mark.parametrize("stream", [False, True])
async def test_native_refusal_without_text_is_preserved(native, native_engine, stream):
    kind, admission, headers, payload = native
    client, _ = native_engine
    if kind == "anthropic":
        payload["stream"] = stream
        data = json_response(kind)
        data.update(content=[], stop_reason="refusal")
        start = {**data, "stop_reason": None}
        events = [
            {"type": "message_start", "message": start},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "refusal"},
                "usage": {"output_tokens": 0},
            },
            {"type": "message_stop"},
        ]
    else:
        if not stream:
            admission["request_context"]["operation_id"] = "generateContent"
            headers[":path"] = "/v1beta/models/provider-chat:generateContent"
        data = {"candidates": [{"index": 0, "content": None, "finishReason": "SAFETY"}]}
        events = [data]
    handler = StreamHandler(client)
    await handler.handle(header_request(headers, policy=admission))
    await handler.handle(body_request(encoded(payload), policy=admission))
    await handler.handle(
        response_headers("text/event-stream" if stream else "application/json", policy=admission)
    )
    reply = await handler.handle(
        response_body(sse_bytes(kind, events) if stream else encoded(data), policy=admission)
    )
    assert reply is not None and reply.HasField("response_body")
    body = reply.response_body.response.body_mutation.streamed_response.body
    if stream:
        assert [
            json.loads(event.data) for event in SseDecoder().feed(body.decode(), final=True)
        ] == events
    else:
        assert json.loads(body) == data


@pytest.mark.parametrize(
    "mode,prefix_binding,accepted",
    [
        ("api", "verified", True),
        ("api", "other", False),
        ("forward_proxy", "verified", False),
    ],
)
async def test_native_api_mount_keeps_upstream_path_rewrite_with_gateway(
    native, native_engine, mode, prefix_binding, accepted
):
    _, admission, headers, payload = native
    client, calls = native_engine
    context = admission["request_context"]
    context["entry_mode"] = mode
    binding = context["binding_id"] if prefix_binding == "verified" else "another-binding"
    headers[":path"] = f"/bindings/{binding}" + headers[":path"]
    handler = StreamHandler(client)
    if not accepted:
        with pytest.raises(GatewayPolicyError):
            await handler.handle(header_request(headers, policy=admission))
        assert calls == []
        assert handler.request_headers == {}
        return
    reply = await handler.handle(header_request(headers, policy=admission))
    assert reply is not None and not reply.request_headers.response.header_mutation.set_headers
    assert handler.request_headers[":path"] == headers[":path"]
    reply = await handler.handle(body_request(encoded(payload), policy=admission))
    assert reply is not None and reply.HasField("request_body")
    assert json.loads(reply.request_body.response.body_mutation.body)["model"] == "example-chat"
    assert not any(
        h.header.key == ":path" for h in reply.request_body.response.header_mutation.set_headers
    )
    assert len(calls) == 1


def copilot_route(kind):
    admission = json.loads((FIXTURES / "admission-v6.json").read_text())
    admission["request_context"].update(
        entry_mode="forward_proxy",
        provider_id="github-copilot",
        upstream_authority="api.githubcopilot.com",
        binding_id=f"copilot-{kind}",
        protocol_profile=f"github-copilot-{kind}-v1",
        credential_context_version="1",
        credential_id="synthetic-key-id",
        credential_kind="personal",
    )
    headers = {
        ":authority": "api.githubcopilot.com:443",
        ":scheme": "https",
        ":path": {
            "inline": "/v1/engines/provider-chat/completions",
            "chat": "/chat/completions",
            "messages": "/v1/messages",
            "responses": "/responses",
        }[kind],
        "authorization": "Bearer tid=synthetic;exp=123:signature",
        "proxy-authorization": "Basic synthetic",
        "x-workspace-context": "uninspected synthetic context",
        "editor-version": "vscode/1.123.4",
    }
    return admission, headers


@pytest.fixture
def diagnostic_turn():
    # vscode-copilot-chat 5863f5a: getErrorsTool.tsx, toolCallingLoop.ts,
    # createCapiRequestBody/rawMessageToCAPI and locked prompt-tsx openaiConvert.js.
    admission, headers = copilot_route("chat")
    payload = json.loads((FIXTURES / "copilot-get-errors-request.json").read_text())
    admission["model_bindings"]["example-chat"]["upstream_model"] = payload["model"]
    return admission, headers, payload


@pytest.mark.parametrize(
    "source", ["user", "definition", "schema", "arguments", "result", "assistant"]
)
async def test_copilot_get_errors_scans_each_native_source(source, diagnostic_turn, native_engine):
    admission, headers, payload = diagnostic_turn
    function = payload["tools"][0]["function"]
    call = payload["messages"][2]["tool_calls"][0]
    paths = function["parameters"]["properties"]["filePaths"]
    if source != "user":
        payload["messages"][1]["content"] = "Check the edited module."
    if source == "arguments":
        call["function"]["arguments"] = r'{"filePaths":["/workspace/Jane\u0020Doe.py"]}'
    elif source != "user":
        target, field = {
            "definition": (function, "description"),
            "schema": (paths, "description"),
            "result": (payload["messages"][3], "content"),
            "assistant": (payload["messages"][2], "content"),
        }[source]
        target[field] += " Jane Doe"
    client, calls = native_engine
    handler = StreamHandler(client)
    await handler.handle(header_request(headers, policy=admission))
    result = await handler.handle(body_request(encoded(payload), policy=admission))
    assert result is not None and result.HasField("request_body")
    assert len(calls) == 1 and calls[0]["scope"] == "request" and calls[0]["text_pii_enabled"]
    submitted = [part["text"] for part in calls[0]["segments"]]
    arguments = json.loads(call["function"]["arguments"])
    assert submitted == [
        *(m["content"] for m in payload["messages"][:3]),
        *arguments["filePaths"],
        payload["messages"][3]["content"],
        function["description"],
        paths["description"],
        call["id"],
    ]
    assert sum("Jane Doe" in s for s in submitted) == 1
    wire = json.loads(result.request_body.response.body_mutation.body)
    assert "Jane Doe" not in str(wire)
    expected = json.loads(json.dumps(payload).replace("Jane Doe", REVERSIBLE_TOKEN))
    restored_function = wire["messages"][3]["tool_calls"][0]["function"]
    restored_function["arguments"] = json.loads(restored_function["arguments"])
    expected["messages"][2]["tool_calls"][0]["function"]["arguments"] = json.loads(
        json.dumps(arguments).replace("Jane Doe", REVERSIBLE_TOKEN)
    )
    expected["messages"].insert(0, {"role": "system", "content": GUARD_INSTRUCTION})
    assert wire == expected


async def test_copilot_get_errors_sensitive_call_id_cannot_dispatch(
    diagnostic_turn, native_engine, engine_reply
):
    admission, headers, payload = diagnostic_turn
    engine_reply["reversal"][REVERSIBLE_TOKEN] = payload["messages"][-1]["tool_call_id"]
    client, calls = native_engine
    handler = StreamHandler(client)
    await handler.handle(header_request(headers, policy=admission))
    with pytest.raises(GatewayPolicyError) as denied:
        await handler.handle(body_request(encoded(payload), policy=admission))
    assert denied.value.code == "permission_denied"
    assert len(calls) == 1


@pytest.mark.parametrize(
    "path,value",
    [
        (("metadata",), {"source": "private"}),
        (("tools", 0, "function", "name"), "run_command"),
        (("tools", 0, "function", "parameters", "$ref"), "private"),
        (
            ("tools", 0, "function", "parameters", "properties", "filePaths", "items", "enum"),
            ["private"],
        ),
        (
            ("messages", 2, "tool_calls", 0, "function", "arguments"),
            '{"filePaths":[],"hidden":"private"}',
        ),
        (
            ("messages", 2, "tool_calls", 0, "function", "arguments"),
            '{"filePaths":[],"filePaths":[]}',
        ),
        (("messages", 2, "tool_calls", 0, "function", "name"), "other"),
        (("messages", 3, "tool_call_id"), "call_other"),
        (("messages", 3, "copilot_references"), [{"file": "private"}]),
        (("messages", 3, "copilot_cache_control"), {"type": "ephemeral", "context": "private"}),
    ],
)
async def test_copilot_get_errors_rejects_unreviewed_body(
    path, value, diagnostic_turn, native_engine
):
    admission, headers, payload = diagnostic_turn
    parent = payload
    for key in path[:-1]:
        parent = parent[key]
    parent[path[-1]] = value
    client, calls = native_engine
    handler = StreamHandler(client)
    await handler.handle(header_request(headers, policy=admission))
    with pytest.raises(GatewayPolicyError):
        await handler.handle(body_request(encoded(payload), policy=admission))
    assert not calls


def diagnostic_chunk(delta, finish=None, *, include_metadata=False, model="gpt-4.1"):
    chunk = {
        "id": "chatcmpl-synthetic",
        "model": model,
        "created": 1234,
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    if include_metadata:
        chunk["system_fingerprint"] = "fp_1234"
        chunk["choices"][0]["logprobs"] = None
    return b"data: " + encoded(chunk) + b"\n\n"


def subscription_turn(kind):
    admission, headers = copilot_route(kind)
    admission = json.loads(json.dumps(admission).replace("example-chat", COPILOT_SUBSCRIPTION))
    admission["model_bindings"][COPILOT_SUBSCRIPTION]["upstream_model"] = COPILOT_SUBSCRIPTION
    if kind == "responses":
        payload = {"model": "provider-chat", "input": "Jane Doe", "store": False}
    elif kind == "messages":
        payload = json.loads((FIXTURES / "anthropic-request.json").read_text())
        payload.update(
            model="claude-sonnet-5.5",
            temperature=0.4,
            thinking={
                "type": "adaptive",
                "display": "summarized",
                "extraFlag": True,
                "extraChoice": "medium",
                "settings": {"summary": "auto", "details": {"limit": 4096}},
            },
            stop_sequences=["stop_here"],
        )
        payload["tools"][0]["input_schema"]["properties"].update(
            count={"type": "integer"}, quoted={"type": "string"}
        )
    else:
        payload = json.loads((FIXTURES / "copilot-get-errors-request.json").read_text())
        definition = payload["tools"][0]["function"]
        definition["name"] = "inspect_files"
        definition["parameters"]["properties"]["limit"] = {
            "anyOf": [{"type": "integer", "minimum": 1}, {"type": "null"}],
            "default": 43,
        }
        payload["tools"][0]["copilot_cache_control"] = {"type": "ephemeral"}
        payload["messages"][2]["tool_calls"][0]["function"] = {
            "name": definition["name"],
            "arguments": r'{"filePaths":["Jane\u0020Doe"],"limit":47}',
        }
        payload["messages"][3]["content"] = "result: Jane Doe"
    return admission, headers, payload


async def start_subscription(turn, client):
    admission, headers, payload = turn
    handler = StreamHandler(client)
    await handler.handle(header_request(headers, policy=admission))
    result = await handler.handle(body_request(encoded(payload), policy=admission))
    assert result is not None and result.HasField("request_body")
    wire = json.loads(result.request_body.response.body_mutation.body)
    assert wire["model"] == COPILOT_SUBSCRIPTION and "Jane Doe" not in str(wire)
    await handler.handle(response_headers("text/event-stream", policy=admission))
    return handler, wire


async def stream_part(handler, admission, frame, *, final=False):
    reply = await handler.handle(response_body(frame, end_of_stream=final, policy=admission))
    return reply.response_body.response.body_mutation.streamed_response.body if reply else b""


@pytest.mark.parametrize("advertise", [False, True])
async def test_subscription_responses_inspects_history_and_streams_before_completion(
    advertise, lookup_tool, reasoning_engine
):
    client, state = reasoning_engine
    turn = subscription_turn("responses")
    admission, headers, payload = turn
    admission["request_context"]["upstream_authority"] = "api.business.githubcopilot.com"
    headers[":authority"] = "api.business.githubcopilot.com:443"
    history = []
    for index, role in enumerate(("system", "user", "assistant", "user")):
        part = {"type": "input_text", "text": f"{index}: Jane Doe"}
        if role == "assistant":
            part.update(type="output_text", annotations=[])
        history.append({"type": "message", "role": role, "content": [part]})
    payload.update(
        model="gpt-6-astra",
        stream=True,
        input=history,
        reasoning={"effort": "medium", "summary": "auto"},
        tool_choice="auto",
        include=["reasoning.encrypted_content"],
    )
    if advertise:
        payload["tools"] = [lookup_tool]
    handler, wire = await start_subscription(turn, client)
    assert {f"{i}: Jane Doe" for i in range(4)} <= {s["text"] for s in state["segments"]}
    masked = json.loads(json.dumps(payload).replace("Jane Doe", REVERSIBLE_TOKEN))
    assert wire == masked | {"model": COPILOT_SUBSCRIPTION, "instructions": GUARD_INSTRUCTION}

    *prefix, terminal = openai_stream_events("responses")
    prefix[0]["response"]["model"] = terminal["response"]["model"] = payload["model"]
    before = await stream_part(
        handler, admission, b"".join(event_bytes("responses", e) for e in prefix)
    )
    decoder = SseDecoder()
    events = [json.loads(e.data) for e in decoder.feed(before.decode())]
    deltas = [e["delta"] for e in events if e["type"] == "response.output_text.delta"]
    assert "".join(deltas).startswith("Jane Doe")
    after = await stream_part(handler, admission, event_bytes("responses", terminal), final=True)
    tail = [json.loads(e.data) for e in decoder.feed(after.decode(), final=True)]
    deltas.extend(e["delta"] for e in tail if e["type"] == "response.output_text.delta")
    assert tail[-1]["type"] == "response.completed"
    assert tail[-1]["response"]["output"][0]["content"][0]["text"] == "".join(deltas)
    assert REVERSIBLE_TOKEN.encode() not in before + after


@pytest.mark.parametrize(
    "update",
    [
        {"reasoning": {"effort": "private", "summary": "auto"}},
        {"reasoning": {"effort": "medium", "summary": "private"}},
        {"reasoning": {"effort": "medium", "summary": "auto", "generate_summary": "private"}},
        {"tool_choice": "required"},
        {"tool_choice": {"type": "function", "name": "lookup"}},
        {"tool_choice": "auto", "tools": [{"type": "function", "name": "lookup"}]},
        {"previous_response_id": "unverified"},
        *[
            {"input": [{"role": role, "content": [{"type": kind, "text": "x", "annotations": a}]}]}
            for role, kind, a in (
                ("assistant", "output_text", ["private"]),
                ("assistant", "output_text", None),
                ("assistant", "input_text", []),
                ("user", "output_text", []),
            )
        ],
    ],
)
async def test_subscription_responses_rejects_unqualified_context_before_scan(
    update, reasoning_engine
):
    client, state = reasoning_engine
    turn = subscription_turn("responses")
    turn[2].update(stream=True, **update)
    with pytest.raises(GatewayPolicyError):
        await start_subscription(turn, client)
    assert not state["segments"]


@pytest.fixture
def responses_tools(lookup_tool):
    turn = subscription_turn("responses")
    lookup_tool.update(strict=True, description="Find Jane Doe")
    lookup_tool["parameters"].update(additionalProperties=False)
    lookup_tool["parameters"]["properties"]["person"]["description"] = "Example Jane Doe"
    turn[2].update(
        stream=True,
        tools=[lookup_tool],
        tool_choice="auto",
        reasoning={"effort": "medium", "summary": "auto"},
        input=[
            {"role": "user", "content": "Ask Jane Doe"},
            {
                "type": "function_call",
                "call_id": "prior",
                "name": "lookup",
                "arguments": '{"person":"Jane Doe"}',
            },
            {"type": "function_call_output", "call_id": "prior", "output": "Found Jane Doe"},
        ],
    )
    return turn


async def test_subscription_responses_function_history(responses_tools, reasoning_engine):
    client, state = reasoning_engine
    _, wire = await start_subscription(responses_tools, client)
    assert {
        "Ask Jane Doe",
        "Jane Doe",
        "Found Jane Doe",
        "Find Jane Doe",
        "Example Jane Doe",
        "prior",
        "lookup",
        "person",
    } <= {s["text"] for s in state["segments"]}
    masked = json.loads(json.dumps(responses_tools[2]).replace("Jane Doe", REVERSIBLE_TOKEN))
    assert wire == masked | {"model": COPILOT_SUBSCRIPTION, "instructions": GUARD_INSTRUCTION}


@pytest.mark.parametrize("number", ["123456789012345678", "123.25"])
async def test_subscription_responses_numeric_arguments(number, responses_tools, reasoning_engine):
    client, state = reasoning_engine
    payload = responses_tools[2]
    parameters = payload["tools"][0]["parameters"]
    parameters["required"] = ["count"]
    parameters["properties"]["count"]["type"] = "number"
    payload["input"][1]["arguments"] = ' \n {"count":' + number + "}"
    _, wire = await start_subscription(responses_tools, client)
    assert number in {s["text"] for s in state["segments"]}
    assert number in wire["input"][1]["arguments"]


@pytest.mark.parametrize("sibling", ["", ',"person":"unchanged"', ',"person":"Jane Doe"'])
async def test_subscription_responses_rejects_lossy_numbers(
    sibling, responses_tools, reasoning_engine
):
    client, state = reasoning_engine
    payload = responses_tools[2]
    parameters = payload["tools"][0]["parameters"]
    parameters["required"] = ["count"]
    parameters["properties"]["count"]["type"] = "number"
    payload["input"][1]["arguments"] = '{"count":123456789012345678.0' + sibling + "}"
    with pytest.raises(GatewayPolicyError):
        await start_subscription(responses_tools, client)
    assert not state["segments"]


@pytest.mark.parametrize(
    "change",
    [
        {"stream": False},
        {"tool_choice": "required"},
        {"parallel_tool_calls": True},
        {"headers": {}},
        {"tools": [{"type": "web_search"}]},
        {"input": [{"type": "reasoning", "encrypted_content": "opaque"}]},
        {"input": [{"type": "function_call_output", "call_id": "prior", "output": "orphan"}]},
        {"input": [{"type": "function_call", "call_id": "x", "name": "lookup", "arguments": "{}"}]},
    ],
)
async def test_subscription_responses_rejects_unsafe_tools(
    change, responses_tools, reasoning_engine
):
    client, state = reasoning_engine
    responses_tools[2].update(change)
    with pytest.raises(GatewayPolicyError):
        await start_subscription(responses_tools, client)
    assert not state["segments"]


@pytest.mark.parametrize(
    "index,change",
    [
        (1, {"id": "unverified"}),
        (1, {"name": "retired"}),
        (1, {"arguments": '{"person":"a","person":"b"}'}),
        (1, {"arguments": {"person": "x"}}),
        (2, {"status": "unverified"}),
        (2, {"output": [{"type": "input_image"}]}),
        (2, {"call_id": "unrelated"}),
    ],
)
async def test_subscription_responses_rejects_invalid_pair(
    index, change, responses_tools, reasoning_engine
):
    client, state = reasoning_engine
    responses_tools[2]["input"][index].update(change)
    with pytest.raises(GatewayPolicyError):
        await start_subscription(responses_tools, client)
    assert not state["segments"]


async def test_subscription_responses_revalidates_masked_call(responses_tools, reasoning_engine):
    client, state = reasoning_engine
    responses_tools[2]["tools"][0]["parameters"]["properties"]["person"]["maxLength"] = 12
    with pytest.raises(GatewayPolicyError):
        await start_subscription(responses_tools, client)
    assert state["segments"]


@pytest.mark.parametrize("empty_terminal", [False, True])
async def test_subscription_responses_releases_calls_at_eof(
    empty_terminal, responses_tools, reasoning_engine
):
    handler, _ = await start_subscription(responses_tools, reasoning_engine[0])
    handler.response_notice_allowed = False
    admission = responses_tools[0]
    events = openai_stream_events("responses", tools=True, empty_terminal=empty_terminal)
    # Split an encoded escape in the middle; a literal fragment rewriter cannot restore it.
    call = events[-2]["item"]
    args = call["arguments"].replace("<", r"\u003c")
    split = args.index(r"\u003c") + 3
    events[-5]["delta"], events[-4]["delta"] = args[:split], args[split:]
    events[-3]["arguments"] = call["arguments"] = args
    if not empty_terminal:
        events[-1]["response"]["output"][1]["arguments"] = args
    before = await stream_part(
        handler, admission, b"".join(event_bytes("responses", e) for e in events[:-1])
    )
    assert b"Jane Doe" in before and b"function_call" not in before
    assert not await stream_part(handler, admission, event_bytes("responses", events[-1]))
    released = await stream_part(handler, admission, b"", final=True)
    frames = [json.loads(e.data) for e in SseDecoder().feed(released.decode(), final=True)]
    assert frames[0]["item"]["type"] == "function_call"
    assert frames[-1]["type"] == "response.completed"
    restored = "".join(e["delta"] for e in frames if e["type"].endswith(".delta"))
    assert restored == frames[-3]["arguments"] == frames[-2]["item"]["arguments"]
    if not empty_terminal:
        assert restored == frames[-1]["response"]["output"][1]["arguments"]
    assert json.loads(restored) == {"person": "Jane Doe", "count": 1}
    assert await handler.finish_response() is None


def _function_events(case, tool):
    events = openai_stream_events("responses", tools=True, tool_count=2)
    # Start with a call so a notice or held text suffix cannot hide a premature release.
    events[1:8] = []
    terminal = events[-1]["response"]
    terminal["output"].pop(0)
    for sequence, event in enumerate(events):
        event["sequence_number"] = sequence
        if "output_index" in event:
            event["output_index"] -= 1
        if event.get("item", {}).get("id") == "call-1":
            if case == "reflected":
                event["item"]["name"] = "other"
                terminal["output"][1]["name"] = "other"
                terminal["tools"] = [tool | {"name": "other"}]
            if case == "reused":
                event["item"]["call_id"] = "prior"
                terminal["output"][1]["call_id"] = "prior"
    if case == "guard":
        guard = GUARD_INSTRUCTION
        args = json.dumps({"person": guard[:1] + guard + guard[1:]})
        events[-5]["delta"], events[-4]["delta"] = args[:16], args[16:]
        events[-3]["arguments"] = events[-2]["item"]["arguments"] = args
        terminal["output"][1]["arguments"] = args
    if case == "incomplete":
        events[-1]["type"] = "response.incomplete"
        terminal.update(status="incomplete", incomplete_details={"reason": "max_output_tokens"})
    return events


@pytest.mark.parametrize(
    "case",
    [
        "reflected",
        "reused",
        "masked",
        "restored",
        "guard",
        "incomplete",
        "trailing",
        "truncated",
        "cancel",
    ],
)
async def test_subscription_responses_withholds_invalid_calls(
    case, responses_tools, reasoning_engine
):
    admission, _, payload = responses_tools
    if case != "reused":
        payload["input"] = "Jane Doe"
    tool = payload["tools"][0]
    person = tool["parameters"]["properties"]["person"]
    if case == "masked":
        person["maxLength"] = 12
    if case == "restored":
        person["minLength"] = 12
    if case == "guard":
        person["minLength"] = 1
    handler, _ = await start_subscription(responses_tools, reasoning_engine[0])
    events = _function_events(case, tool)
    before = await stream_part(
        handler, admission, b"".join(event_bytes("responses", e) for e in events[:-1])
    )
    assert b"function_call" not in before
    if case == "cancel":
        handler.clear_sensitive_state()
        assert handler.sse_processor is None and not handler.reversal_map
        return
    last = event_bytes("responses", events[-1]) if case != "truncated" else b""
    with pytest.raises(InvalidReversalError):
        await stream_part(handler, admission, last * (2 if case == "trailing" else 1), final=True)


async def test_subscription_tool_round_trip_with_usage_and_delayed_release(native_engine):
    client, calls = native_engine
    turn = subscription_turn("chat")
    admission, _, payload = turn
    handler, wire = await start_subscription(turn, client)
    assert wire["tools"][0]["copilot_cache_control"] == {"type": "ephemeral"}
    assert REVERSIBLE_TOKEN in wire["messages"][-1]["content"]
    inspected = {s["text"] for s in calls[0]["segments"]}
    assert {
        "inspect_files",
        "limit",
        "43",
        "47",
        payload["messages"][-1]["tool_call_id"],
    } <= inspected
    assert calls[0]["destination_model"] == COPILOT_SUBSCRIPTION
    arguments = json.dumps({"filePaths": [REVERSIBLE_TOKEN], "limit": 1})
    tool = {
        "index": 3,
        "id": "call_new",
        "type": "function",
        "function": {"name": "inspect_files", "arguments": arguments[:22]},
    }
    assert b"before" in await stream_part(
        handler, admission, diagnostic_chunk({"content": "before"})
    )
    usage = {
        "id": "chatcmpl-synthetic",
        "model": payload["model"],
        "created": 1235,
        "choices": [],
        "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
    }
    # Some providers repeat the identity; clients may concatenate every fragment.
    continuation = tool | {"function": tool["function"] | {"arguments": arguments[22:]}}
    pending = (
        diagnostic_chunk({"tool_calls": [tool]})
        + diagnostic_chunk({"tool_calls": [continuation]}, "tool_calls")
        + b"data: "
        + encoded(usage)
        + b"\n\ndata: [DONE]\n\n"
    )
    assert not await stream_part(handler, admission, pending)
    released = await stream_part(handler, admission, b"", final=True)
    events = SseDecoder().feed(released.decode(), final=True)
    assert events[-1].data == "[DONE]" and json.loads(events[-2].data)["usage"] == usage["usage"]
    deltas = [json.loads(e.data)["choices"][0]["delta"]["tool_calls"][0] for e in events[:-2]]
    assert [t["index"] for t in deltas] == [0, 0]
    call_id = "".join(t.get("id", "") for t in deltas)
    name = "".join(t["function"].get("name", "") for t in deltas)
    assert (call_id, name) == ("call_new", "inspect_files")
    restored = "".join(t["function"]["arguments"] for t in deltas)
    assert json.loads(restored) == {"filePaths": ["Jane Doe"], "limit": 1}
    payload["messages"].extend(
        [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": deltas[0]["type"],
                        "function": {"name": name, "arguments": restored},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": call_id, "content": "found Jane Doe"},
        ]
    )
    _, follow_up = await start_subscription(turn, client)
    assert len(calls) == 2 and follow_up["messages"][-1]["content"] == "found " + REVERSIBLE_TOKEN


@pytest.mark.parametrize(
    "failure", ["schema", "name", "repeated_id", "finish", "truncated", "trailing"]
)
async def test_subscription_chat_never_releases_unverified_calls(failure, native_engine):
    turn = subscription_turn("chat")
    admission, _, payload = turn
    handler, _ = await start_subscription(turn, native_engine[0])
    tool = {
        "index": 0,
        "id": payload["messages"][-1]["tool_call_id"] if failure == "repeated_id" else "new_id",
        "type": "function",
        "function": {
            "name": "unknown" if failure == "name" else "inspect_files",
            "arguments": '{"limit":false}' if failure == "schema" else '{"filePaths":["ok"]}',
        },
    }
    assert not await stream_part(handler, admission, diagnostic_chunk({"tool_calls": [tool]}))
    tail = diagnostic_chunk({}, "stop" if failure == "finish" else "tool_calls")
    if failure != "truncated":
        tail += b"data: [DONE]\n\n"
    if failure == "trailing":
        tail += diagnostic_chunk({"content": "extra"})
    with pytest.raises(InvalidReversalError):
        await stream_part(handler, admission, tail, final=True)


@pytest.mark.parametrize(
    "caller",
    [{"type": "direct"}, {"type": "direct", "id": "extra"}, {"type": "code_execution_20260120"}],
)
async def test_copilot_messages_first_tool_caller(caller, native_engine):
    turn = subscription_turn("messages")
    admission, _, payload = turn
    payload["messages"] = payload["messages"][:1]
    handler, _ = await start_subscription(turn, native_engine[0])
    start, ping, *_, tool, left, right, stop, delta, end = stream_events("anthropic")
    start["message"]["model"] = payload["model"]
    tool["content_block"]["caller"] = caller
    thinking = {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "thinking", "thinking": ""},
    }
    prefix = await stream_part(handler, admission, sse_bytes("anthropic", [start, thinking, ping]))
    assert b"message_start" in prefix and b"thinking" not in prefix
    first = sse_bytes("anthropic", [{"type": "content_block_stop", "index": 0}, tool])
    if caller != {"type": "direct"}:
        with pytest.raises(ValidationError):
            await stream_part(handler, admission, first)
        return
    assert not await stream_part(handler, admission, first)
    assert not await stream_part(
        handler, admission, sse_bytes("anthropic", [left, right, stop, delta, end])
    )
    released = await stream_part(handler, admission, b"", final=True)
    events = [json.loads(e.data) for e in SseDecoder().feed(released.decode(), final=True)]
    block, args, closed, completed, terminal = events
    assert block["index"] == args["index"] == closed["index"] == 0
    assert block["content_block"] == {
        "type": "tool_use",
        "id": "call-2",
        "name": "lookup",
        "input": {},
    }
    assert json.loads(args["delta"]["partial_json"])["person"] == "Jane Doe"
    assert completed["delta"]["stop_reason"] == "tool_use" and terminal["type"] == "message_stop"


@pytest.mark.parametrize(
    "failure", ["none", "incomplete", "duplicate_end", "model", "history", "schema", "uuid"]
)
async def test_subscription_messages_lifecycle(failure, native_engine):
    client, calls = native_engine
    turn = subscription_turn("messages")
    admission, _, payload = turn
    item_id = {"type": "string", "format": "uuid"}
    payload["tools"][0]["input_schema"]["properties"]["item_id"] = item_id
    arguments = payload["messages"][1]["content"][0]["input"]
    arguments["item_id"] = "aBcd1234-5678-4012-aBCD-1234567890ab"
    handler, wire = await start_subscription(turn, client)
    assert wire["tools"][0]["input_schema"]["properties"]["item_id"] == item_id
    assert wire["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert "temperature" not in wire
    inspected = {s["text"] for s in calls[0]["segments"]}
    assert {"stop_here", "summary", "auto", "lookup", "call-1", "extraFlag"} <= inspected
    assert {"medium", "4096", "format", "uuid"} <= inspected
    events = stream_events("anthropic")
    events[0]["message"].update(
        model="wrong" if failure == "model" else "claude-sonnet-5-5", metadata={"x": "opaque"}
    )
    events[-2]["delta"].update(stop_details={"x": "opaque"}, metadata={"id": "opaque"})
    if failure == "history":
        events[6]["content_block"]["id"] = "call-1"
    if failure == "schema":
        events[7]["delta"]["partial_json"] = '{"other":"'
        events[8]["delta"]["partial_json"] = 'value"}'
    if failure == "uuid":
        events[7]["delta"]["partial_json"] = '{"person":"test","item_id":"'
        events[8]["delta"]["partial_json"] = 'not-a-uuid"}'
    if failure == "model":
        with pytest.raises(InvalidReversalError):
            await stream_part(handler, admission, sse_bytes("anthropic", events[:1]))
        return
    thinking = [
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "opaque"},
        },
        {"type": "content_block_stop", "index": 0},
    ]
    for event in events:
        if "index" in event:
            event["index"] += 1
    early = await stream_part(
        handler, admission, sse_bytes("anthropic", [*events[:2], *thinking, *events[2:6]])
    )
    assert b"Jane Doe" in early and b"opaque" not in early and b"thinking" not in early
    assert json.loads(SseDecoder().feed(early.decode(), final=True)[2].data)["index"] == 0
    if failure in ("schema", "history", "uuid"):
        with pytest.raises(InvalidReversalError):
            await stream_part(handler, admission, sse_bytes("anthropic", events[6:]))
        return
    assert not await stream_part(handler, admission, sse_bytes("anthropic", events[6:-1]))
    if failure == "incomplete":
        with pytest.raises(InvalidReversalError):
            await stream_part(handler, admission, b"", final=True)
        return
    end = sse_bytes("anthropic", events[-1:]) + b"event: message\ndata: [DONE]\n\n"
    assert not await stream_part(handler, admission, end)
    if failure == "duplicate_end":
        with pytest.raises(InvalidReversalError):
            await stream_part(handler, admission, b"data: [DONE]\n\n", final=True)
        return
    released = await stream_part(handler, admission, b"", final=True)
    assert b"Jane Doe" in released and b"message_stop" in released
    assert b"opaque" not in released and b"[DONE]" not in released


@pytest.mark.parametrize(
    ("kind", "value_format", "value"),
    [
        ("string", "date-time", "2026-01-01T00:00:00Z"),
        ("string", None, "test"),
        ("integer", "uuid", 1),
        ("string", "uuid", "abcd123456784012abcd1234567890ab"),
        ("string", "uuid", "abcd1234-5678-4012-abcd-1234567890a\u0661"),
    ],
)
async def test_subscription_rejects_unsupported_format_or_invalid_uuid_before_scan(
    kind, value_format, value, native_engine
):
    client, calls = native_engine
    admission, headers, payload = subscription_turn("messages")
    properties = payload["tools"][0]["input_schema"]["properties"]
    properties["item_id"] = {"type": kind, "format": value_format}
    payload["messages"][1]["content"][0]["input"]["item_id"] = value
    handler = StreamHandler(client)
    await handler.handle(header_request(headers, policy=admission))
    with pytest.raises(GatewayPolicyError):
        await handler.handle(body_request(encoded(payload), policy=admission))
    assert not calls


@pytest.mark.parametrize("failure", ["enum", "id", "number", "stop", "orphan", "media", "rebuild"])
async def test_subscription_inspection_cannot_rewrite_controls_or_break_schema(
    failure, native_engine, engine_reply
):
    turn = subscription_turn("messages")
    admission, headers, payload = turn
    properties = payload["tools"][0]["input_schema"]["properties"]
    if failure == "enum":
        properties["quoted"]["enum"] = ["Jane Doe"]
    elif failure == "id":
        engine_reply["reversal"][REVERSIBLE_TOKEN] = "call-1"
    elif failure == "number":
        properties["count"]["default"] = 987654321
        engine_reply["reversal"][REVERSIBLE_TOKEN] = "987654321"
    elif failure == "stop":
        payload["stop_sequences"] = ["Jane Doe"]
    elif failure == "orphan":
        payload["messages"][-1]["content"][0]["tool_use_id"] = "unrelated"
    elif failure == "media":
        payload["messages"][0]["content"] = [{"type": "image", "source": {"data": "opaque"}}]
    else:
        properties["person"]["maxLength"] = 12
    client, calls = native_engine
    handler = StreamHandler(client)
    await handler.handle(header_request(headers, policy=admission))
    with pytest.raises(GatewayPolicyError):
        await handler.handle(body_request(encoded(payload), policy=admission))
    assert len(calls) == int(failure not in {"orphan", "media"})


@pytest.mark.parametrize(
    "action,detected,overlaps,covered,allowed",
    [
        ("pass", 1, 0, {}, True),
        ("reversible_replace", 1, 1, {"SECOND": 1}, True),
        ("reversible_replace", 2, 1, {"SECOND": 2}, True),
        ("reversible_replace", 1, 0, {"SECOND": 1}, False),
        ("reversible_replace", 1, 1, {}, False),
        ("reversible_replace", 1, 1, {"PERSON": 1}, False),
        ("reversible_replace", 2, 1, {"SECOND": 1}, False),
    ],
)
async def test_copilot_mixed_policy_and_overlap(
    action, detected, overlaps, covered, allowed, engine_reply, native_engine
):
    client, _ = native_engine
    admission, headers = copilot_route("chat")
    engine_reply["entities"].append("SECOND")
    engine_reply["analysis"]["overlap_count"] = overlaps
    if covered:
        engine_reply["overlap_covered"] = covered
    engine_reply["report"]["rows"].append(
        {
            "entity_type": "SECOND",
            "action": action,
            "detected_count": detected,
            "transformed_count": 0,
            "unique_transformed_count": 0,
        }
    )
    if action == "pass":
        engine_reply["applied_actions"].append("pass")
    handler = StreamHandler(client)
    await handler.handle(header_request(headers, policy=admission))
    payload = {
        "model": "provider-chat",
        "messages": [{"role": "user", "content": "Jane Doe approved"}],
    }
    result = await handler.handle(body_request(encoded(payload), policy=admission))
    assert result is not None
    if allowed:
        assert (
            REVERSIBLE_TOKEN + " approved"
        ).encode() in result.request_body.response.body_mutation.body
    else:
        assert result.immediate_response.status.code == 403


async def test_copilot_get_errors_result_streams_restored_text(
    diagnostic_turn, native_engine, capture_sink
):
    admission, headers, payload = diagnostic_turn
    client, _ = native_engine
    session, records = capture_sink("copilot-chat")
    handler = StreamHandler(client, Settings(request_capture_id=session.scope.session))
    await handler.handle(header_request(headers, policy=admission))
    await handler.handle(body_request(encoded(payload), policy=admission))
    await handler.handle(response_headers("text/event-stream", policy=admission))
    pieces = []
    for text, finish in [
        ("Checked " + REVERSIBLE_TOKEN[:12], None),
        (REVERSIBLE_TOKEN[12:] + " <", "stop"),
    ]:
        frame = diagnostic_chunk({"content": text}, finish, include_metadata=not finish)
        if finish:
            frame += b"data: [DONE]\n\n"
        else:
            await handler.handle(response_body(frame[:7], end_of_stream=False, policy=admission))
            frame = frame[7:]
        res = await handler.handle(
            response_body(frame, end_of_stream=bool(finish), policy=admission)
        )
        assert res is not None
        emitted = res.response_body.response.body_mutation.streamed_response.body
        events = SseDecoder().feed(emitted.decode(), final=True)
        chunk = json.loads(events[0].data)
        pieces.append(chunk["choices"][0]["delta"]["content"])
        if not finish:
            assert chunk["system_fingerprint"] == "fp_1234"
            assert chunk["choices"][0]["logprobs"] is None
        if finish:
            assert events[-1].data == "[DONE]"
    assert pieces == ["Checked ", "Jane Doe <"]
    assert not records
    handler.clear_sensitive_state()
    await asyncio.gather(*session.tasks)
    (record,) = records
    assert record["transport"] == "sse" and record["outcome"] == "processed"
    assert record["body"]["messages"][1]["content"] == payload["messages"][1]["content"]
    transformed, *events = record["events"]
    assert transformed["stage"] == "transformed"
    assert REVERSIBLE_TOKEN in str(transformed) and "Jane Doe" not in str(transformed)
    assert payload["messages"][2]["tool_calls"][0]["id"] not in str(record)
    assert "fp_1234" not in str(record) and headers["authorization"] not in str(record)
    assert [e["stage"] for e in events] == [
        "provider",
        "client",
        "provider",
        "provider",
        "client",
        "client",
    ]
    assert events[3]["data"] == events[-1]["data"] == "[DONE]"
    assert events[4]["data"]["choices"][0]["delta"]["content"] == pieces[1]


@pytest.mark.parametrize("failure", ["fingerprint", "partial_guard", "second_call"])
async def test_copilot_diagnostic_stream_denies_invalid_frame(
    failure, diagnostic_turn, native_engine
):
    admission, headers, payload = diagnostic_turn
    client, _ = native_engine
    handler = StreamHandler(client)
    await handler.handle(header_request(headers, policy=admission))
    await handler.handle(body_request(encoded(payload), policy=admission))
    await handler.handle(response_headers("text/event-stream", policy=admission))
    if failure == "second_call":
        call = {
            "index": 0,
            "id": "call_fresh",
            "type": "function",
            "function": {"name": "get_errors", "arguments": "{}"},
        }
        frame = diagnostic_chunk({"tool_calls": [call]})
    elif failure == "partial_guard":
        frame = diagnostic_chunk({"content": "<NEURWERK_PII_GUARD>"}, "stop")
    else:
        frame = diagnostic_chunk({"content": "ok"}, include_metadata=True).replace(
            b"fp_1234", REVERSIBLE_TOKEN.encode()
        )
    with pytest.raises(InvalidReversalError):
        await handler.handle(response_body(frame, end_of_stream=False, policy=admission))


@pytest.mark.parametrize("stream", [False, True])
async def test_copilot_no_tool_request_denies_tool_response(stream, engine_client):
    admission, headers = copilot_route("chat")
    handler = StreamHandler(engine_client)
    await handler.handle(header_request(headers, policy=admission))
    request = {
        "model": "provider-chat",
        "messages": [{"role": "user", "content": "Jane Doe"}],
        "stream": stream,
    }
    await handler.handle(body_request(encoded(request), policy=admission))
    media_type = "text/event-stream" if stream else "application/json"
    await handler.handle(response_headers(media_type, policy=admission))
    call = {
        "id": "call_fresh",
        "type": "function",
        "function": {"name": "get_errors", "arguments": "{}"},
    }
    if stream:
        frame = diagnostic_chunk({"tool_calls": [call | {"index": 0}]})
    else:
        result = json.loads((FIXTURES / "openai-chat-response.json").read_text())
        result["choices"][0]["message"]["tool_calls"] = [call]
        result["choices"][0]["finish_reason"] = "tool_calls"
        frame = encoded(result)
    with pytest.raises(InvalidReversalError, match="tool call limit"):
        await handler.handle(response_body(frame, end_of_stream=not stream, policy=admission))


@pytest.mark.parametrize("failure", [None, "unknown_key", "wrong_tool", "no_done", "unknown_token"])
async def test_copilot_get_errors_stream_waits_for_valid_call(
    failure, diagnostic_turn, native_engine
):
    admission, headers, payload = diagnostic_turn
    # First turn: advertise just the diagnostic tool; receive a proposed call, never execute it.
    payload["messages"] = payload["messages"][:2]
    payload["messages"][1]["content"] = "Check the module for Jane Doe."
    client, _ = native_engine
    handler = StreamHandler(client)
    await handler.handle(header_request(headers, policy=admission))
    request = await handler.handle(body_request(encoded(payload), policy=admission))
    assert request is not None and request.HasField("request_body")
    await handler.handle(response_headers("text/event-stream", policy=admission))
    name = "other" if failure == "wrong_tool" else "get_errors"
    identity = {"index": 0, "type": "function", "id": "call_abc123"}
    fragment = {"name": name, "arguments": '{"filePaths":["/workspace/' + REVERSIBLE_TOKEN[:12]}

    async def send(frame, end=False):
        reply = await handler.handle(response_body(frame, end_of_stream=end, policy=admission))
        assert reply is not None
        return reply.response_body.response.body_mutation.streamed_response.body

    first = diagnostic_chunk(
        {"tool_calls": [identity | {"function": fragment}]}, include_metadata=True
    )
    if failure == "wrong_tool":
        with pytest.raises(InvalidReversalError):
            await send(first)
        return
    assert not await send(first)
    tail = REVERSIBLE_TOKEN[12:] if failure != "unknown_token" else "unknown>"
    suffix = '","extra"]}' if failure is None else '"]}'
    if failure == "unknown_key":
        suffix = '"],"other":"unknown"}'
    assert not await send(
        diagnostic_chunk({"tool_calls": [{"index": 0, "function": {"arguments": tail + suffix}}]})
    )
    assert not await send(diagnostic_chunk({}, "tool_calls"))
    terminal = b"" if failure == "no_done" else b"data: [DONE]\n\n"
    if failure:
        with pytest.raises((InvalidReversalError, ValueError)):
            await send(terminal, end=True)
        return
    events = SseDecoder().feed((await send(terminal, end=True)).decode(), final=True)
    assert events[-1].data == "[DONE]"
    first_chunk = json.loads(events[0].data)
    assert first_chunk["system_fingerprint"] == "fp_1234"
    assert first_chunk["choices"][0]["logprobs"] is None
    calls = [json.loads(e.data)["choices"][0]["delta"]["tool_calls"][0] for e in events[:2]]
    assert calls[0]["id"] == identity["id"] and calls[0]["function"]["name"] == name
    assert json.loads("".join(c["function"]["arguments"] for c in calls)) == {
        "filePaths": ["/workspace/Jane Doe", "extra"]
    }


def inline_request():
    return {
        "prompt": "pre",
        "suffix": "suffix Jane Doe",
        "extra": {"language": "python", "context": ["other", "context Jane Doe"]},
        "max_tokens": 64,
        "temperature": 0.1,
        "top_p": 1,
        "n": 1,
        "stop": ["\n"],
        "nwo": "org/repo",
        "stream": True,
    }


async def test_copilot_unprojected_reader_keeps_base_inspection_only(native_engine):
    client, calls = native_engine
    admission, headers = copilot_route("inline")
    hints = {
        "editor-version": headers["editor-version"],
        "editor-plugin-version": "copilot-chat/1.2.3",
        "copilot-integration-id": "vscode-chat",
        "x-github-api-version": "2025-01-01",
    }
    handler = StreamHandler(client)
    result = await handler.handle(header_request(headers | hints, policy=admission))
    assert result is not None
    removed = set(result.request_headers.response.header_mutation.remove_headers)
    assert hints.keys() <= removed and "authorization" not in removed
    body = await handler.handle(body_request(encoded(inline_request()), policy=admission))
    assert body is not None and len(calls) == 1
    assert REVERSIBLE_TOKEN.encode() in body.request_body.response.body_mutation.body


def test_client_profiles_require_a_matching_pod_revision(monkeypatch, client_profiles):
    monkeypatch.setenv("EXTPROC_CLIENT_PROFILES", json.dumps(client_profiles))
    with pytest.raises(ValueError, match="missing or stale client profiles"):
        Settings()
    monkeypatch.delenv("EXTPROC_CLIENT_PROFILES")
    monkeypatch.setenv("EXTPROC_CLIENT_POLICY_REVISION", "a" * 64)
    with pytest.raises(ValueError, match="missing or stale client profiles"):
        Settings()
    monkeypatch.setenv(
        "EXTPROC_CLIENT_PROFILES", json.dumps(client_profiles | {"policyRevision": "b" * 64})
    )
    with pytest.raises(ValueError, match="missing or stale client profiles"):
        Settings()


async def test_copilot_inline_masks_all_strings_and_restores_split_completion(
    native_engine, caplog, monkeypatch, client_profiles
):
    client, calls = native_engine
    admission, headers = copilot_route("inline")
    admission["request_context"]["policy_revision"] = "a" * 64
    monkeypatch.setenv("EXTPROC_CLIENT_POLICY_REVISION", "a" * 64)
    monkeypatch.setenv("EXTPROC_CLIENT_PROFILES", json.dumps(client_profiles))
    base = headers.copy()
    del base["editor-version"]
    editor = {"editor-version": "unrecognized/1.0"}
    integration = {"copilot-integration-id": "unknown"}
    for hints in (
        editor,
        integration,
        editor | integration | {"editor-plugin-version": "plugin/2027.1-preview.4"},
        {"editor-version": "copilot/1.0.104-3", "copilot-integration-id": "visualstudio-chat"},
        {"editor-version": "copilot/3.2.0+build.8", "copilot-integration-id": "visualstudio-chat"},
        {"editor-version": headers["editor-version"], "copilot-integration-id": "vs-chat"},
    ):
        discard = {"x-client-session-id": "discard", "x-new-client-metadata": "local"}
        unknown = base | hints | discard | {"x-github-api-version": "2025-01-01"}
        reply = await StreamHandler(client).handle(header_request(unknown, policy=admission))
        assert reply is not None and reply.HasField("request_headers")
        removed = set(reply.request_headers.response.header_mutation.remove_headers)
        assert hints.keys().isdisjoint(removed) and "x-github-api-version" not in removed
        assert discard.keys() <= removed
    for invalid in (
        headers | {"editor-version": "client/1 private"},
        headers | {"editor-version": "client/" + "1" * 250},
        headers | {"copilot-integration-id": "unknown,other"},
        headers | {"editor-plugin-version": "unsupported"},
        headers | {"x-github-api-version": "not-a-date"},
        headers | {"vscode-sessionid": "x" * 513},
    ):
        with pytest.raises(GatewayPolicyError):
            await StreamHandler(client).handle(header_request(invalid, policy=admission))
    stale = admission | {
        "request_context": admission["request_context"] | {"policy_revision": "b" * 64}
    }
    with pytest.raises(GatewayPolicyError):
        await StreamHandler(client).handle(header_request(headers, policy=stale))
    handler = StreamHandler(client, Settings(log_level="DEBUG", error_log_level="debug"))
    headers["vscode-sessionid"] = "discard"
    header_result = await handler.handle(header_request(headers, policy=admission))
    assert header_result is not None
    removed = set(header_result.request_headers.response.header_mutation.remove_headers)
    assert {"proxy-authorization", "x-workspace-context", "vscode-sessionid"} <= removed
    assert removed.isdisjoint({"authorization", "editor-version"})
    payload = inline_request()
    result = await handler.handle(body_request(encoded(payload), policy=admission))
    assert result is not None and result.HasField("request_body")
    wire = json.loads(result.request_body.response.body_mutation.body)
    assert {s["text"] for s in calls[0]["segments"]} == {
        "pre",
        "suffix Jane Doe",
        "python",
        "other",
        "context Jane Doe",
        "\n",
        "org/repo",
    }
    assert calls[0]["scope"] == "request" and calls[0]["text_pii_enabled"]
    assert calls[0]["destination_model"] == "example-chat"
    assert wire == {
        **payload,
        "suffix": f"suffix {REVERSIBLE_TOKEN}",
        "extra": {**payload["extra"], "context": ["other", f"context {REVERSIBLE_TOKEN}"]},
    }
    assert handler.request_context is not None
    assert handler.request_context.request_text_inspection == "scanned"
    assert handler.request_context.requested_model == "provider-chat"
    assert handler.request_context.destination_id == "example-chat"
    await handler.handle(response_headers("text/event-stream", policy=admission))
    emitted = []
    for text, reason in [
        (REVERSIBLE_TOKEN[:12], None),
        (REVERSIBLE_TOKEN[12:] + " <", None),
        ("", "stop"),
    ]:
        frame = {"choices": [{"text": text, "index": 0, "finish_reason": reason}]}
        chunk = b"data: " + encoded(frame) + b"\n\n" + (b"data: [DONE]\n\n" if reason else b"")
        res = await handler.handle(
            response_body(chunk, end_of_stream=bool(reason), policy=admission)
        )
        assert res is not None
        emitted.append(res.response_body.response.body_mutation.streamed_response.body.decode())
    events = SseDecoder().feed("".join(emitted), final=True)
    assert [json.loads(e.data)["choices"][0]["text"] for e in events[:-1]] == ["", "Jane Doe ", "<"]
    assert events[-1].data == "[DONE]" and not handler.reversal_map
    assert "Jane Doe" not in caplog.text and headers["authorization"] not in caplog.text


@pytest.mark.parametrize(
    "counters,valid",
    [
        ([], True),
        ([(0, 0, 0)], True),
        ([None, (3, 2, 5)], True),
        ([(3, 2, 4)], False),
        ([(3, 2, 5), (3, 2, 5)], False),
        ([(3, 2, 5), (3, 3, 6)], False),
    ],
)
def test_inline_usage_is_optional_unique_and_consistent(counters, valid):
    processor = CopilotCompletionStream({}, 1)
    finish = {"choices": [{"index": 0, "finish_reason": "stop"}]}
    chunks = [finish]
    for values in counters:
        names = ("prompt_tokens", "completion_tokens", "total_tokens")
        usage = dict(zip(names, values, strict=True)) if values else None
        chunks.append({"choices": [], "usage": usage})
    stream = "".join("data: " + json.dumps(c) + "\n\n" for c in chunks) + "data: [DONE]\n\n"
    if valid:
        events = SseDecoder().feed(processor.feed(stream, final=True), final=True)
        assert [json.loads(e.data) for e in events[:-1]] == chunks
        assert events[-1].data == "[DONE]"
    else:
        with pytest.raises(InvalidReversalError):
            processor.feed(stream, final=True)


@pytest.mark.parametrize("tail", ["<REV_", "<ENCRYPTED_PERSON_12"])
def test_copilot_incomplete_reserved_token_still_aborts(tail):
    processor = CopilotCompletionStream({}, 1)
    chunk = {"choices": [{"index": 0, "text": tail, "finish_reason": "stop"}]}
    with pytest.raises(ValueError, match="incomplete placeholder"):
        processor.feed("data: " + json.dumps(chunk) + "\n\n", final=True)


async def test_copilot_nes_payload_cannot_use_an_explicit_conversation_binding(native_engine):
    client, calls = native_engine
    admission, headers = copilot_route("chat")
    payload = json.loads((FIXTURES / "copilot-nes-request.json").read_text())
    admission["model_bindings"]["example-chat"]["upstream_model"] = payload["model"]
    handler = StreamHandler(client)
    await handler.handle(header_request(headers, policy=admission))
    with pytest.raises(GatewayPolicyError) as denied:
        await handler.handle(body_request(encoded(payload), policy=admission))
    assert denied.value.code == "unknown_model"
    assert not calls and handler.request_context is None


@pytest.mark.parametrize("kind", ["chat", "responses"])
async def test_copilot_text_conversations_preserve_wire_model_and_response(kind, engine_client):
    admission, headers = copilot_route(kind)
    handler = StreamHandler(engine_client)
    payload = (
        {"messages": [{"role": "user", "content": "Jane Doe"}]}
        if kind == "chat"
        else {"input": "Jane Doe", "store": False, "include": ["reasoning.encrypted_content"]}
    )
    await handler.handle(header_request(headers, policy=admission))
    result = await handler.handle(
        body_request(encoded({**payload, "model": "provider-chat"}), policy=admission)
    )
    assert result is not None and result.HasField("request_body")
    wire = json.loads(result.request_body.response.body_mutation.body)
    assert wire["model"] == "provider-chat" and "Jane Doe" not in str(wire)
    assert REVERSIBLE_TOKEN in str(wire)
    await handler.handle(response_headers("application/json", policy=admission))
    response = (FIXTURES / f"openai-{kind}-response.json").read_text()
    res = await handler.handle(
        response_body(response.replace("Jane Doe", REVERSIBLE_TOKEN).encode(), policy=admission)
    )
    assert res is not None
    restored = json.loads(res.response_body.response.body_mutation.streamed_response.body)
    if kind == "responses":
        part = restored["output"][0]["content"][0]
        assert part["text"].count(NOTICE_HEADING) == 1
        part["text"], _, notice = part["text"].partition(f"\n\n---\n**{NOTICE_HEADING}")
        assert "| Entity | Request | Response |" in notice
        assert "| Person |" in notice and "1 restored" in notice
        assert "Jane Doe" not in notice
    assert restored == json.loads(response)


@pytest.mark.parametrize(
    "update",
    [
        {"tools": [{"type": "function", "name": "lookup"}]},
        {"input": [{"type": "function_call_output", "call_id": "c1", "output": "result"}]},
        {"input": [{"type": "reasoning", "summary": []}]},
        {"reasoning": {"effort": "medium", "summary": "auto"}},
        {"tool_choice": "auto"},
        {"input": [{"role": "user", "content": [{"type": "input_image", "image_url": "x"}]}]},
        {"metadata": {"source": "private"}},
    ],
)
async def test_copilot_socket_rejects_unqualified_inputs_before_scan(update, native_engine):
    client, calls = native_engine
    admission, headers = copilot_route("responses")
    handler = StreamHandler(client)
    await handler.handle(header_request(headers, policy=admission))
    with pytest.raises(GatewayPolicyError) as error:
        await inspect_websocket_request(
            handler,
            {"model": "provider-chat", "input": "text", **update},
            inherited_sources=[],
            session_id="gateway",
        )
    assert error.value.code == "unsupported_feature"
    assert not calls


async def test_copilot_socket_protects_text_and_denies_provider_tools(engine_client):
    admission, headers = copilot_route("responses")
    handler = StreamHandler(engine_client)
    await handler.handle(header_request(headers, policy=admission))
    approved = await inspect_websocket_request(
        handler,
        {"model": "provider-chat", "input": "Jane Doe", "store": False},
        inherited_sources=[],
        session_id="gateway",
    )
    assert approved["input"] == REVERSIBLE_TOKEN and handler.response_notice_allowed
    processor = WebSocketResponseProcessor(handler, previous_response_id=None)
    with pytest.raises(InvalidReversalError, match="tool call limit"):
        for event in openai_stream_events("responses", tools=True):
            processor.feed(event)


def copilot_socket(client, *, business=False, subscription=True, notices=True):
    state = ConversationState()
    admission, headers, payload = subscription_turn("responses")
    if not subscription:
        admission, headers = copilot_route("responses")
    if business:
        admission["request_context"]["upstream_authority"] = "api.business.githubcopilot.com"
        headers[":authority"] = "api.business.githubcopilot.com:443"

    async def prepare(parent=None, **changes):
        handler = StreamHandler(client)
        await handler.handle(header_request(headers, policy=admission))
        if not notices:
            handler.notice_preferences = NoticePreferences(notices_enabled=False)
        create = {"type": "response.create", **payload, **changes}
        if create.get("input") is Ellipsis:
            del create["input"]
        if parent is not None:
            create["previous_response_id"] = parent
        return await state.prepare(handler, create)

    return prepare


@pytest.fixture
async def copilot_continuation(native_engine):
    prepare = copilot_socket(native_engine[0])
    root = await prepare()
    for event in openai_stream_events("responses"):
        if "response" in event:
            event["response"]["id"] = "root"
            del event["response"]["previous_response_id"]
        await root.feed(event)
    return prepare


def business_events(handle, parent=None, *, reasoning=False):
    events = openai_stream_events("responses", reasoning=reasoning)
    events.insert(1, {**deepcopy(events[0]), "type": "response.in_progress"})
    events.insert(
        -1,
        {
            "type": "response.metadata",
            "response_id": handle,
            "metadata": {"type": "safety_buffering", "use_cases": [], "reasons": []},
        },
    )
    for sequence, event in enumerate(events):
        event.update(sequence_number=sequence, headers={"X-Request-Id": "private-header"})
        if "response" in event:
            event["response"].update(
                id=handle,
                previous_response_id=parent,
                image={"context_compression": "enabled"},
                input_transformations=[],
            )
    events[-1].update(
        copilot_annotations={},
        copilot_usage={"details": [{"model": "private-model"}], "total_nano_aiu": 999},
        copilot_quota_snapshots={"chat": {"entitlement": "private-quota", "remaining": 123}},
    )
    return events


@pytest.fixture
def business_sse(responses_tools):
    admission, headers, _ = responses_tools
    admission["request_context"]["upstream_authority"] = "api.business.githubcopilot.com"
    headers[":authority"] = "api.business.githubcopilot.com:443"
    return responses_tools


@pytest.mark.parametrize("field", ["id", "image", "input_transformations"])
async def test_business_sse_settings_are_subscription_only(field, business_sse, reasoning_engine):
    created = openai_stream_events("responses")[0]
    value = business_events("r" * 444)[0]["response"][field]
    created["response"][field] = value
    frame = event_bytes("responses", created)
    ordinary = subscription_turn("responses")
    ordinary[2]["stream"] = True
    handler, _ = await start_subscription(ordinary, reasoning_engine[0])
    with pytest.raises(ValidationError):
        await stream_part(handler, ordinary[0], frame)

    admission, headers = copilot_route("responses")
    admission["request_context"]["upstream_authority"] = "api.business.githubcopilot.com"
    headers[":authority"] = "api.business.githubcopilot.com:443"
    handler = StreamHandler(reasoning_engine[0])
    await handler.handle(header_request(headers, policy=admission))
    payload = {"model": "provider-chat", "input": "Jane Doe", "stream": True, "store": False}
    await handler.handle(body_request(encoded(payload), policy=admission))
    await handler.handle(response_headers("text/event-stream", policy=admission))
    with pytest.raises(ValidationError):
        await stream_part(handler, admission, frame)

    handler, _ = await start_subscription(business_sse, reasoning_engine[0])
    result = await stream_part(handler, business_sse[0], frame)
    (event,) = SseDecoder().feed(result.decode(), final=True)
    response = json.loads(event.data)["response"]
    if field == "id":
        assert response["id"] == value
    else:
        assert field not in response


def _business_sse_events():
    events = business_events("resp_~+/:;=.-".ljust(444, "x"), reasoning=True)
    for event in events:
        del event["headers"]
        for key in ("copilot_usage", "copilot_quota_snapshots", "copilot_annotations"):
            event.pop(key, None)
        if "item" in event:
            event["item"]["id"] = event["item"]["id"].ljust(512, "x")
        if "item_id" in event:
            event["item_id"] = event["item_id"].ljust(512, "x")
    for item in events[-1]["response"]["output"]:
        item["id"] = item["id"].ljust(512, "x")
    return events


@pytest.mark.parametrize("known", [True, False])
async def test_business_sse_streams_with_full_identity_and_terminal_usage(
    known, business_sse, reasoning_engine
):
    handler, _ = await start_subscription(business_sse, reasoning_engine[0])
    handler.response_notice_allowed = False
    admission = business_sse[0]
    *events, terminal = _business_sse_events()
    if not known:
        del terminal["response"]["usage"]
    before = await stream_part(
        handler, admission, b"".join(event_bytes("responses", e) for e in events)
    )
    decoder = SseDecoder()
    batch = [json.loads(e.data) for e in decoder.feed(before.decode())]
    text = "".join(e["delta"] for e in batch if e["type"] == "response.output_text.delta")
    assert text == "Jane Doe"
    assert not reasoning_engine[1]["receipts"]
    assert not await stream_part(handler, admission, event_bytes("responses", terminal))
    tail = await stream_part(handler, admission, b"", final=True)
    batch.extend(json.loads(e.data) for e in decoder.feed(tail.decode(), final=True))
    assert batch[-1]["type"] == "response.completed"
    final = batch[-1]["response"]
    assert final["output"][-1]["content"][0]["text"] == text
    assert final["output"][0]["summary"][0]["text"] == "Summary Jane Doe"
    assert final["id"] == events[0]["response"]["id"] == batch[-2]["response_id"]
    assert final.get("usage") == terminal["response"].get("usage")
    assert ("usage" in final) == known
    assert REVERSIBLE_TOKEN.encode() not in before + tail
    assert all(
        not {"image", "input_transformations"}.intersection(e["response"])
        for e in batch
        if "response" in e
    )


@pytest.mark.parametrize(
    "change",
    [
        {"response": {"id": "a" * 1025}},
        {"response": {"id": "a" * 443 + " "}},
        {"response": {"image": {"context_compression": "other"}}},
        {"response": {"input_transformations": ["uninspected"]}},
        {"response": {"previous_response_id": "unverified"}},
        {"headers": {}},
        {"unqualified": {}},
    ],
)
async def test_business_sse_rejects_unqualified_metadata(change, business_sse, reasoning_engine):
    handler, _ = await start_subscription(business_sse, reasoning_engine[0])
    first = _business_sse_events()[0]
    first["response"].update(change.pop("response", {}))
    with pytest.raises((InvalidReversalError, ValidationError)):
        await stream_part(handler, business_sse[0], event_bytes("responses", first | change))


async def test_business_sse_does_not_restore_protocol_metadata(business_sse, reasoning_engine):
    handler, _ = await start_subscription(business_sse, reasoning_engine[0])
    assert REVERSIBLE_TOKEN in handler.reversal_map
    first = _business_sse_events()[0]
    first["response"]["metadata"] = {"description": REVERSIBLE_TOKEN}
    with pytest.raises(InvalidReversalError, match="protocol field contains a placeholder"):
        await stream_part(handler, business_sse[0], event_bytes("responses", first))
    assert not handler.response_emitted_bytes and not reasoning_engine[1]["receipts"]


@pytest.mark.parametrize("case", ["coordinate", "metadata", "terminal", "reasoning"])
async def test_business_sse_checks_full_snapshots(case, business_sse, reasoning_engine):
    handler, _ = await start_subscription(business_sse, reasoning_engine[0])
    events = _business_sse_events()
    if case == "coordinate":
        event = next(e for e in events if e["type"] == "response.output_text.delta")
        event["item_id"] = event["item_id"][:-1] + "y"
    elif case == "metadata":
        events[-2]["response_id"] = events[-2]["response_id"][:-1] + "y"
    elif case == "terminal":
        response = events[-1]["response"]
        response["id"] = response["id"][:-1] + "y"
    else:
        events[-1]["response"]["output"][0]["encrypted_content"] = "opaque-responses-other"
    with pytest.raises(InvalidReversalError):
        await stream_part(
            handler,
            business_sse[0],
            b"".join(event_bytes("responses", e) for e in events),
            final=True,
        )
    assert not reasoning_engine[1]["receipts"]


@pytest.mark.parametrize(
    "case", ["arguments", "id", "coordinate", "total", "trailing", "truncated"]
)
async def test_business_sse_holds_calls_without_socket_exceptions(
    case, business_sse, reasoning_engine
):
    handler, _ = await start_subscription(business_sse, reasoning_engine[0])
    handler.response_notice_allowed = False
    admission = business_sse[0]
    events = _function_events(case, business_sse[2]["tools"][0])
    events[0]["response"]["id"] = events[-1]["response"]["id"] = "r" * 444
    if case == "arguments":
        events[-5]["delta"], events[-4]["delta"], events[-3]["arguments"] = "{", "", "{"
        events = events[:-2]
    elif case == "id":
        events[1]["item"]["id"] = "c" * 512
        events = events[:2]
    elif case == "coordinate":
        events[2]["item_id"] = "c" * 512
        events = events[:3]
    elif case == "total":
        events[-1]["response"]["usage"]["total_tokens"] += 1
    before = await stream_part(
        handler, admission, b"".join(event_bytes("responses", e) for e in events[:-1])
    )
    assert b"function_call" not in before and b"response.completed" not in before
    last = b"" if case == "truncated" else event_bytes("responses", events[-1])
    with pytest.raises((InvalidReversalError, ValueError)):
        await stream_part(
            handler,
            admission,
            last * (2 if case == "trailing" else 1),
            final=case in {"total", "trailing", "truncated"},
        )
    assert not reasoning_engine[1]["receipts"]


@pytest.mark.parametrize("size", [257, 1024])
async def test_business_socket_preserves_full_handles_and_only_response_usage(native_engine, size):
    prepare = copilot_socket(native_engine[0], business=True)
    prefix = "resp_~+/:;=.-".ljust(size - 1, "a")
    parent = None
    replayed = 0
    for handle in (prefix + "A", prefix + "B"):
        operation = await prepare(parent)
        # A continuation is replayed, never forwarded as a provider parent.
        assert "previous_response_id" not in operation.payload
        if parent is None:
            # A bare text root is forwarded as inspected text, not as an item list.
            assert operation.payload["input"] == REVERSIBLE_TOKEN
        else:
            # The stored turn is replayed in front of the new one.
            assert [item["role"] for item in operation.payload["input"]] == [
                "user",
                "assistant",
                "user",
            ]
            assert len(operation.payload["input"]) > replayed
            replayed = len(operation.payload["input"])
        output = []
        for event in business_events(handle):
            batch = await operation.feed(event)
            if event["type"] == "response.output_text.done":
                assert not batch and "Jane Doe" in "".join(e.get("delta", "") for e in output)
            output.extend(batch)
        assert operation.processor.response_id == handle
        assert operation.processor.outcome == "completed"
        assert operation.processor.usage == {
            "input_tokens": 20,
            "output_tokens": 10,
            "total_tokens": 30,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        }
        assert all(
            "headers" not in e and not any(k.startswith("copilot_") for k in e) for e in output
        )
        assert "private-" not in str(output)
        assert next(e["response_id"] for e in output if e["type"] == "response.metadata") == handle
        snapshots = [e["response"] for e in output if "response" in e]
        assert len(snapshots) == 3
        for snapshot in snapshots:
            # The provider saw a new root, even for an incremental client request.
            assert snapshot["id"] == handle and snapshot["previous_response_id"] is None
            assert "image" not in snapshot and "input_transformations" not in snapshot
        text = "".join(e.get("delta", "") for e in output)
        assert NOTICE_HEADING in text and text == snapshots[-1]["output"][0]["content"][0]["text"]
        parent = handle
    follow_up = await prepare(parent)
    assert "previous_response_id" not in follow_up.payload
    assert len(follow_up.payload["input"]) > replayed
    with pytest.raises(GatewayPolicyError):
        await prepare(prefix)


@pytest.mark.parametrize("outcome", ["completed", "incomplete", "failed", "invalid"])
async def test_business_socket_defers_message_done_even_without_notices(reasoning_engine, outcome):
    client, state = reasoning_engine
    prepare = copilot_socket(client, business=True, notices=False)
    operation = await prepare()
    *prefix, message, metadata, terminal = business_events("root", reasoning=True)
    # Business sends a long reasoning handle and provisional ciphertext at item start.
    handle = "rs_+/=".ljust(512, "a")
    prefix[2]["item"].update(content=[], encrypted_content="initial-state")
    for event in prefix:
        if event.get("item", {}).get("type") == "reasoning":
            event["item"]["id"] = handle
        if event["type"].startswith("response.reasoning_"):
            event["item_id"] = handle
    terminal["response"]["output"][0]["id"] = handle
    streamed = [reply for event in prefix for reply in await operation.feed(event)]
    closed = [e["item"]["type"] for e in streamed if e["type"] == "response.output_item.done"]
    assert closed == ["reasoning"]
    assert streamed[-2]["text"] == streamed[-1]["part"]["text"] == "Jane Doe"
    text = "".join(e["delta"] for e in streamed if e["type"] == "response.output_text.delta")
    assert text == "Jane Doe"
    assert not await operation.feed(message)
    assert not await operation.feed(metadata)
    assert not state["receipts"]

    response = terminal["response"]
    if outcome in {"completed", "invalid"}:
        # A fresh encryption at completion must not replace the already emitted state.
        response["output"][0]["encrypted_content"] = "opaque-responses-other"
    if outcome in {"failed", "incomplete"}:
        response["status"] = outcome
        terminal = {
            "type": f"response.{outcome}",
            "sequence_number": terminal["sequence_number"],
            "response": response,
        }
    if outcome == "invalid":
        response["usage"]["total_tokens"] = 31
        with pytest.raises(InvalidReversalError):
            await operation.feed(terminal)
        assert operation.processor.usage is None
    elif outcome == "failed":
        response["error"] = {"code": "processing_error", "message": "private"}
        (error,) = await operation.feed(terminal)
        assert error["type"] == "response.failed" and not error["response"]["output"]
        assert "private" not in str(error)
    else:
        if outcome == "incomplete":
            response["incomplete_details"] = {"reason": "max_output_tokens"}
        item, facts, end = await operation.feed(terminal)
        assert item["type"] == "response.output_item.done" and facts["type"] == "response.metadata"
        assert item["item"] == end["response"]["output"][-1]
        assert item["item"]["content"][0]["text"] == "Jane Doe"
        assert end["type"] == f"response.{outcome}"
        assert operation.processor.usage["total_tokens"] == 30
        if outcome == "completed":
            assert end["response"]["output"][0] == next(
                e["item"] for e in streamed if e["type"] == "response.output_item.done"
            )
            assert len(state["receipts"]) == 1
            state["segments"].clear()
            followed = await prepare("root")
            assert "previous_response_id" not in followed.payload
            original = followed.payload["input"][1]
            assert "id" not in original
            assert original["encrypted_content"] == "opaque-responses-state"
            assert original["summary"][0]["text"] == "Summary " + REVERSIBLE_TOKEN
            assert len(state["receipts"]) == 2
            assert state["receipts"][0]["digests"] == state["receipts"][1]["digests"]
            assert "Summary Jane Doe" in {s["text"] for s in state["segments"]}
            assert "opaque-responses-state" not in str(state["segments"])
            return
        assert end["response"]["incomplete_details"] == {"reason": "max_output_tokens"}
    assert not state["receipts"]
    with pytest.raises(GatewayPolicyError):
        await prepare("root")


@pytest.mark.parametrize("case", ["ordinary", "empty", "oversize", "alphabet", "swap"])
async def test_long_reasoning_handle_is_business_only_and_bound_to_its_item(native_engine, case):
    prepare = copilot_socket(native_engine[0], business=case != "ordinary")
    root = await prepare()
    start, added, part, *_ = openai_stream_events("responses", reasoning=True)
    await root.feed(start)
    handle = "r" * 511 + "A"
    added["item"]["id"] = {"empty": "", "oversize": handle + "a", "alphabet": "!" + handle[1:]}.get(
        case, handle
    )
    if case == "swap":
        await root.feed(added)
        part["item_id"] = handle[:-1] + "B"
    with pytest.raises(InvalidReversalError):
        await root.feed(part if case == "swap" else added)
    assert not root.processor.terminal


def opaque_events(*, count=1):
    # Both handles share a long prefix. Neither is a reference for the next root.
    prefix = "item_+/=".ljust(511, "a")
    thought = {
        "type": "reasoning",
        "content": [],
        "summary": [],
    }
    answer = {"id": prefix + "M", "phase": "final_answer"}
    events = business_events("root")
    for event in events:
        if "output_index" in event:
            event["output_index"] = count
        if "item" in event:
            event["item"].update(answer)
        if "item_id" in event:
            event["item_id"] = answer["id"]
    output = events[-1]["response"]["output"]
    output[0].update(answer)
    for index in reversed(range(count)):
        closed = {**thought, "id": prefix + str(index), "encrypted_content": str(index) * 16056}
        output.insert(0, closed.copy())
        events[2:2] = [
            {
                "type": "response.output_item.added",
                "output_index": index,
                "item": {**closed, "encrypted_content": "a" * 16056},
            },
            {"type": "response.output_item.done", "output_index": index, "item": closed},
        ]
    for index, event in enumerate(events):
        event["sequence_number"] = index
    return events


@pytest.mark.parametrize("snapshot", ["same", "rotated", "omitted"])
async def test_business_socket_replays_closed_reasoning_and_answer(reasoning_engine, snapshot):
    client, state = reasoning_engine
    prepare = copilot_socket(client, business=True, notices=False)
    root = await prepare()
    events = opaque_events(count=2)
    output = events[-1]["response"]["output"]
    thoughts = deepcopy(output[:-1])
    if snapshot == "rotated":
        for item in output[:-1]:
            item["encrypted_content"] = "z" + item["encrypted_content"][1:]
    elif snapshot == "omitted":
        output.clear()
    replies = [reply for event in events[:-1] for reply in await root.feed(event)]
    assert [r["item"] for r in replies if r["type"] == "response.output_item.done"] == thoughts
    assert not state["receipts"]
    replies.extend(await root.feed(events[-1]))
    emitted = replies[-1]["response"]["output"]
    if snapshot == "omitted":
        assert emitted == []
    else:
        assert emitted == [e["item"] for e in replies if e["type"] == "response.output_item.done"]
    assert set(state["receipts"][0]["digests"]) == {response_reasoning_digest(t) for t in thoughts}
    state["segments"].clear()
    with pytest.raises(GatewayPolicyError) as error:
        await prepare(input=[thoughts[0], {"role": "user", "content": "Next"}])
    assert error.value.code == "invalid_request" and not state["segments"]
    child = await prepare("root")
    _, *reasoning, message, _ = child.payload["input"]
    assert all("id" not in i for i in [*reasoning, message])
    assert "previous_response_id" not in child.payload
    assert message["phase"] == "final_answer"
    assert [i["encrypted_content"] for i in reasoning] == [t["encrypted_content"] for t in thoughts]
    assert all(t["encrypted_content"] not in str(state["segments"]) for t in thoughts)
    state["values"].clear()
    with pytest.raises(GatewayPolicyError) as error:
        await prepare("root")
    assert error.value.code == "unverified_reasoning"


@pytest.mark.parametrize(
    "change",
    [
        {"id": "x" * 512},
        {"status": "completed"},
        {"summary": [{"type": "summary_text", "text": "changed"}]},
        {"content": [{"type": "reasoning_text", "text": "changed"}]},
        {"encrypted_content": None},
        {"encrypted_content": " " * 16056},
        {"encrypted_content": "x" * 16057},
        {"encrypted_content": ["invalid"]},
        {"encrypted_content": "x" * 16055 + "\n"},
        {"extra": "unknown"},
        "missing",
        "message",
    ],
)
async def test_business_socket_rejects_other_snapshot_changes(reasoning_engine, change):
    client, state = reasoning_engine
    prepare = copilot_socket(client, business=True, notices=False)
    root = await prepare()
    *prefix, end = opaque_events()
    thought, message = end["response"]["output"]
    thought["encrypted_content"] = "z" * 16056
    if change == "message":
        message["id"] = message["id"][:-1] + "X"
    elif change == "missing":
        del thought["encrypted_content"]
    else:
        thought.update(change)
    replies = [reply for event in prefix for reply in await root.feed(event)]
    assert [r["item"]["type"] for r in replies if r["type"] == "response.output_item.done"] == [
        "reasoning"
    ]
    with pytest.raises(InvalidReversalError):
        await root.feed(end)
    assert not state["receipts"] and not root.processor.terminal and root.processor.usage is None
    with pytest.raises(GatewayPolicyError):
        await prepare("root")


@pytest.mark.parametrize("business", [False, True])
async def test_ordinary_reasoning_handles_still_require_the_exact_blob(reasoning_engine, business):
    client, state = reasoning_engine
    root = await copilot_socket(client, business=business)()
    *prefix, end = openai_stream_events("responses", reasoning=True)
    for event in prefix:
        await root.feed(event)
    end["response"]["output"][0]["encrypted_content"] = "opaque-responses-other"
    with pytest.raises(InvalidReversalError):
        await root.feed(end)
    assert not state["receipts"] and not root.processor.terminal


@pytest.mark.parametrize("case", ["ordinary", "short", "tool"])
async def test_business_output_handle_does_not_extend_other_ids(native_engine, lookup_tool, case):
    root = await copilot_socket(native_engine[0], business=case != "ordinary")(tools=[lookup_tool])
    start, added, *_ = openai_stream_events("responses")
    if case == "tool":
        added["item"] = {
            "type": "function_call",
            "call_id": "call_valid",
            "name": lookup_tool["name"],
            "arguments": "",
        }
    added["item"]["id"] = "a" * (511 if case == "short" else 512)
    await root.feed(start)
    with pytest.raises(InvalidReversalError):
        await root.feed(added)


@pytest.mark.parametrize(
    "outcome,usage",
    [
        ("completed", None),
        ("completed", {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}),
        ("incomplete", {"input_tokens_details": {"cached_tokens": 2}, "total_tokens": 3}),
    ],
)
async def test_business_socket_accounts_only_the_validated_terminal(native_engine, outcome, usage):
    operation = await copilot_socket(native_engine[0], business=True)()
    events = business_events("root")
    events[0]["response"]["usage"] = {"total_tokens": 0}
    events[1]["response"]["usage"] = {"input_tokens": 12}
    for event in events[:-1]:
        await operation.feed(event)
        assert operation.processor.usage is None
    terminal = events[-1]
    terminal["response"]["usage"] = usage
    if outcome == "incomplete":
        terminal = {
            "type": "response.incomplete",
            "sequence_number": terminal["sequence_number"],
            "response": {
                **terminal["response"],
                "status": outcome,
                "incomplete_details": {"reason": "max_output_tokens"},
            },
        }
    await operation.feed(terminal)
    assert operation.processor.outcome == outcome
    assert operation.processor.usage == usage


@pytest.mark.parametrize(
    "change",
    [
        {"total_tokens": 31},
        {"input_tokens_details": {"cached_tokens": 21}},
        {"input_tokens_details": {"cache_write_tokens": 21}},
        {"output_tokens_details": {"reasoning_tokens": 11}},
        {"output_tokens_details": {"reasoning_tokens": 1.5}},
        {"input_tokens": None, "total_tokens": 10, "input_tokens_details": {"cached_tokens": 1}},
    ],
)
async def test_business_socket_rejects_impossible_terminal_counts(native_engine, change):
    prepare = copilot_socket(native_engine[0], business=True)
    operation = await prepare()
    events = business_events("root")
    events[-1]["response"]["usage"].update(change)
    output = [reply for event in events[:-1] for reply in await operation.feed(event)]
    with pytest.raises(InvalidReversalError):
        await operation.feed(events[-1])
    assert not any(e["type"].endswith(".done") for e in output)
    assert not operation.processor.terminal and operation.processor.usage is None
    with pytest.raises(GatewayPolicyError):
        await prepare("root")


@pytest.mark.parametrize("stage", ["parent", "in_progress", "metadata", "completed"])
async def test_business_socket_never_publishes_a_swapped_child(native_engine, stage):
    prepare = copilot_socket(native_engine[0], business=True)
    root = await prepare()
    prefix = "r" * 1023
    parent, child = prefix + "A", prefix + "B"
    for event in business_events(parent):
        await root.feed(event)
    operation = await prepare(parent)
    for event in business_events(child):
        if stage == "parent":
            event["response"]["previous_response_id"] = prefix
        elif event["type"] != f"response.{stage}":
            await operation.feed(event)
            continue
        elif stage == "metadata":
            event["response_id"] = parent
        else:
            event["response"]["id"] = parent
        with pytest.raises(InvalidReversalError):
            await operation.feed(event)
        break
    else:
        pytest.fail("missing response event")
    assert not operation.processor.terminal
    with pytest.raises(GatewayPolicyError):
        await prepare(child)


@pytest.mark.parametrize("subscription", [False, True])
@pytest.mark.parametrize("field", ["headers", "id"])
async def test_socket_extensions_require_business_subscription(native_engine, subscription, field):
    prepare = copilot_socket(native_engine[0], business=not subscription, subscription=subscription)
    operation = await prepare()
    event = openai_stream_events("responses")[0]
    if field == "headers":
        event["headers"] = {"X-Request-Id": "private"}
    else:
        event["response"]["id"] = "x" * 257
    with pytest.raises(InvalidReversalError):
        await operation.feed(event)


@pytest.mark.parametrize("case", ["missing", "generic", "conflict", "invalid_usage"])
async def test_business_failed_continuation_is_sanitized(native_engine, case):
    prepare = copilot_socket(native_engine[0], business=True)
    parent, child = "r" * 1023 + "A", "r" * 1023 + "B"
    root = await prepare()
    for event in business_events(parent):
        await root.feed(event)
    operation = await prepare(parent)
    start, *_, end = business_events(child)
    await operation.feed(start)
    response = end["response"]
    response.update(
        status="failed",
        error={"code": "previous_response_not_found", "message": "private-detail"},
    )
    del response["previous_response_id"]
    failed = {"type": "response.failed", "sequence_number": 1, "response": response}
    if case == "conflict":
        response["previous_response_id"] = parent[:-1]
    if case == "invalid_usage":
        response["usage"]["total_tokens"] = True
    if case == "generic":
        response["error"]["code"] = "processing_error"
    if case in {"conflict", "invalid_usage"}:
        with pytest.raises(InvalidReversalError):
            await operation.feed(failed)
        assert not operation.processor.terminal and operation.processor.usage is None
    else:
        (reply,) = await operation.feed(failed)
        assert operation.processor.outcome == "failed"
        assert reply["response"]["id"] == child and not reply["response"]["output"]
        assert reply["response"]["error"]["code"] == "server_error"
        assert "private-detail" not in str(reply)
        assert "previous_response_not_found" not in str(reply)
        assert operation.processor.usage["total_tokens"] == 30
    # A provider-side miss never invalidates our own inspected history.
    resumed = await prepare(parent)
    assert "previous_response_id" not in resumed.payload and resumed.payload["input"]
    # The failed turn was never committed, so its id stays unknown.
    with pytest.raises(GatewayPolicyError):
        await prepare(child)


@pytest.mark.parametrize("parent", [None, "root"])
@pytest.mark.parametrize("flat", [False, True])
async def test_business_provider_error_keeps_inspected_history(native_engine, parent, flat):
    prepare = copilot_socket(native_engine[0], business=True)
    if parent:
        root = await prepare()
        for event in business_events(parent):
            await root.feed(event)
    operation = await prepare(parent)
    error = {"code": "previous_response_not_found", "message": "private provider detail"}
    if flat:
        event = {"type": "error", "sequence_number": 0, **error}
    else:
        event = {"type": "error", "error": error}
    (reply,) = await operation.feed(event)
    assert reply == {
        "type": "error",
        "error": {
            "type": "server_error",
            "code": "server_error",
            "message": "Provider request failed.",
        },
    }
    assert operation.processor.outcome == "error" and operation.processor.usage is None
    if parent:
        # Nothing is re-requested from the employee: the history is already local.
        resumed = await prepare(parent)
        assert "previous_response_id" not in resumed.payload and resumed.payload["input"]


@pytest.mark.parametrize(
    "path,value",
    [
        (("response", "id"), "a" * 1025),
        (("response", "id"), "a" * 256 + "\n"),
        (("response", "id"), "a" * 256 + "é"),
        (("response", "image"), {"context_compression": "enabled", "url": "private"}),
        (("response", "input_transformations"), [{"text": "private"}]),
        (("headers",), {"field": ["private"]}),
        (("headers",), {str(i): "v" for i in range(65)}),
        (("headers",), {"h": "é" * 8188 + "a"}),
        (("copilot_annotations",), {"text": "private"}),
        (("copilot_usage",), {"total_nano_aiu": 10}),
        (("type",), "response.unreviewed"),
    ],
)
async def test_business_socket_rejects_unqualified_envelopes(native_engine, path, value):
    operation = await copilot_socket(native_engine[0], business=True)()
    event = business_events("root")[0]
    target = event if len(path) == 1 else event[path[0]]
    target[path[-1]] = value
    with pytest.raises(InvalidReversalError):
        await operation.feed(event)
    assert operation.processor.response_id is None


@pytest.mark.parametrize("field", ["item_id", "content", "quota", "restoration"])
async def test_business_socket_extensions_do_not_open_content_or_release_invalid_tail(
    native_engine, field
):
    prepare = copilot_socket(native_engine[0], business=True)
    operation = await prepare()
    events = business_events("root")
    events[0]["headers"] = {"h": "é" * 8188}
    events[1]["headers"] = {str(i): "v" for i in range(64)}
    if field == "item_id":
        events[2]["item"]["id"] = "a" * 257
    elif field == "content":
        events[-1]["response"]["output"][0]["content"][0]["extra"] = "private"
    elif field == "restoration":
        events[-1]["response"]["metadata"] = {"unknown": REVERSIBLE_TOKEN.replace("0", "1")}
    else:
        events[-1]["copilot_quota_snapshots"] = {"chat": {"field": "é" * 8192}}
    rejected = 2 if field == "item_id" else len(events) - 1
    output = [reply for event in events[:rejected] for reply in await operation.feed(event)]
    with pytest.raises(InvalidReversalError):
        await operation.feed(events[rejected])
    assert not any(e["type"].endswith(".done") for e in output)
    assert not operation.processor.terminal and operation.processor.usage is None
    with pytest.raises(GatewayPolicyError):
        await prepare("root")


@pytest.mark.parametrize("parent", ["omitted", None])
async def test_copilot_replay_is_a_provider_root(copilot_continuation, parent):
    child = await copilot_continuation("root")
    output = []
    for event in openai_stream_events("responses"):
        if "response" in event:
            event["response"]["id"] = "child"
            if parent == "omitted":
                event["response"].pop("previous_response_id", None)
            else:
                event["response"]["previous_response_id"] = parent
        output.extend(await child.feed(event))
    assert child.processor.outcome == "completed"
    snapshots = [event["response"] for event in output if "response" in event]
    assert snapshots and all(snapshot.get("previous_response_id") is None for snapshot in snapshots)
    assert "Jane Doe" in "".join(event.get("delta", "") for event in output)
    # The committed child is itself a valid parent for the next replayed turn.
    assert (await copilot_continuation("child")).payload["input"]


@pytest.mark.parametrize("stage", ["created", "in_progress", "completed"])
async def test_copilot_replay_rejects_foreign_provider_parent(copilot_continuation, stage):
    child = await copilot_continuation("root")
    events = openai_stream_events("responses")
    events.insert(1, {**deepcopy(events[0]), "type": "response.in_progress"})
    for index, event in enumerate(events):
        event["sequence_number"] = index
        if "response" in event:
            event["response"]["id"] = "child"
        if event["type"] == "response." + stage:
            event["response"]["previous_response_id"] = "other"
            with pytest.raises(InvalidReversalError):
                await child.feed(event)
            break
        await child.feed(event)
    assert not child.processor.terminal and child.processor.usage is None
    with pytest.raises(GatewayPolicyError) as error:
        await copilot_continuation("child")
    assert error.value.code == "invalid_request"


@pytest.mark.parametrize("limit", ["expired", "items", "bytes", "other_socket"])
async def test_copilot_unavailable_history_never_becomes_an_empty_root(
    native_engine, monkeypatch, limit
):
    client, scans = native_engine
    prepare = copilot_socket(client, business=True)
    if limit == "items":
        monkeypatch.setattr(conversation, "_MAX_HISTORY_ITEMS", 1)
    if limit == "bytes":
        monkeypatch.setattr(conversation, "_MAX_HISTORY_BYTES", 512)
    if limit == "expired":
        monkeypatch.setattr(conversation, "_HISTORY_TTL", 0)
    root = await prepare()
    events = openai_stream_events("responses", text="界" * 160)
    for event in events:
        await root.feed(event)
    assert root.processor.outcome == "completed"
    if limit == "other_socket":
        prepare = copilot_socket(client, business=True)
    with pytest.raises(GatewayPolicyError):
        await prepare(root.processor.response_id, input="Continue")
    assert len(scans) == 1


async def test_copilot_socket_rescans_masked_three_turn_sdk_history(native_engine):
    client, scans = native_engine
    prepare = copilot_socket(client, business=True)
    system = {
        "type": "message",
        "role": "system",
        "content": [
            {"type": "input_text", "text": text, "prompt_cache_breakpoint": {"mode": "explicit"}}
            for text in ("Use short answers", "Remember the first tag")
        ],
    }
    tool = {
        "type": "function",
        "name": "lookup",
        "description": "Look up Jane Doe",
        "parameters": {"type": "object", "properties": {"person": {"type": "string"}}},
        "strict": False,
    }
    parent = None
    for index, text in enumerate(("Jane Doe", "Which name?", "What was the first tag?")):
        user = {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": text}],
        }
        op = await prepare(
            parent,
            input=[user] if parent else [system, user],
            tools=[tool],
            parallel_tool_calls=True,
            initiator="user",
            headers={"X-Interaction-Id": "private-trace"},
            agent_task_id="private-trace",
            reasoning={"effort": "medium"},
            include=["reasoning.encrypted_content"],
            text={"verbosity": "low"},
        )
        assert "previous_response_id" not in op.payload
        assert not {"agent_task_id", "headers"} & op.payload.keys()
        assert "prompt_cache_breakpoint" not in str(op.payload)
        assert op.payload["tools"][0]["description"] == "Look up " + REVERSIBLE_TOKEN
        assert "Jane Doe" not in str(op.payload) and NOTICE_HEADING not in str(op.payload["input"])
        assert op.payload["instructions"] == GUARD_INSTRUCTION
        assert len(op.payload["input"]) == 2 + 2 * index
        inspected = [s["text"] for s in scans[index]["segments"]]
        assert "Jane Doe" in inspected and text in inspected
        assert all(f"Tag {i} Jane Doe" in inspected for i in range(index))
        assert "private-trace" not in str(inspected)
        parent = f"answer-{index}"
        delivered = []
        for event in openai_stream_events(
            "responses", text=f"Tag {index} " + REVERSIBLE_TOKEN, empty_terminal=True
        ):
            if "response" in event:
                event["response"]["id"] = parent
            delivered.extend(await op.feed(event))
        assert f"Tag {index} Jane Doe" in "".join(e.get("delta", "") for e in delivered)
        assert op.processor.outcome == "completed"
    assert len(scans) == 3


@pytest.mark.parametrize(
    "delta", [Ellipsis, None, [], " \n", {"role": "user"}, [{"role": "user", "content": " "}]]
)
async def test_copilot_replay_requires_new_input(copilot_continuation, native_engine, delta):
    with pytest.raises(GatewayPolicyError):
        await copilot_continuation("root", input=delta)
    assert len(native_engine[1]) == 1


@pytest.mark.parametrize("case", ["empty", "blank", "reference"])
async def test_copilot_replay_requires_usable_output(native_engine, case):
    prepare = copilot_socket(native_engine[0], business=True)
    root = await prepare()
    events = openai_stream_events("responses", text=" " if case == "blank" else REVERSIBLE_TOKEN)
    if case == "empty":
        events = [events[0], events[-1]]
        events[-1]["response"]["output"] = []
    elif case == "reference":
        for event in events:
            if "output_index" in event:
                event["output_index"] += 1
        item = {"type": "reasoning", "id": "ref", "summary": []}
        events[1:1] = [
            {"type": "response.output_item." + stage, "output_index": 0, "item": item.copy()}
            for stage in ("added", "done")
        ]
        events[-1]["response"]["output"].insert(0, item)
    for sequence, event in enumerate(events):
        await root.feed(dict(event, sequence_number=sequence))
    with pytest.raises(GatewayPolicyError):
        await prepare(root.processor.response_id)
    assert len(native_engine[1]) == 1


async def test_copilot_explicit_replay_accepts_only_verified_prefix(reasoning_engine):
    client, state = reasoning_engine
    prepare = copilot_socket(client, subscription=False)
    root = await prepare()
    for event in openai_stream_events("responses", reasoning=True):
        if event.get("item", {}).get("type") == "message":
            event["item"]["phase"] = "final_answer"
        if event["type"] == "response.completed":
            event["response"]["output"][-1]["phase"] = "final_answer"
        await root.feed(event)
    child = await prepare(root.processor.response_id)
    _, thought, message, _ = child.payload["input"]
    assert message["phase"] == "final_answer"
    assert thought["encrypted_content"] == "opaque-responses-state"
    assert len(state["receipts"]) == 2
    for supplied in (thought, message):
        with pytest.raises(GatewayPolicyError):
            await prepare(
                root.processor.response_id, input=[supplied, {"role": "user", "content": "Next"}]
            )


@pytest.fixture
def lookup_tool():
    return {
        "type": "function",
        "name": "lookup",
        "parameters": {
            "type": "object",
            "properties": {"person": {"type": "string"}, "count": {"type": "integer"}},
            "required": ["person"],
        },
    }


async def test_copilot_socket_responses_rejects_reassembled_guard(native_engine, lookup_tool):
    lookup_tool["parameters"]["properties"]["person"]["minLength"] = 1
    operation = await copilot_socket(native_engine[0], business=True)(tools=[lookup_tool])
    events = _function_events("guard", lookup_tool)
    early = [reply for event in events[:-1] for reply in await operation.feed(event)]
    assert [reply["type"] for reply in early] == ["response.created"]
    with pytest.raises(InvalidReversalError):
        await operation.feed(events[-1])
    assert not operation.processor.terminal and not operation.processor.call_ids


@pytest.mark.parametrize("instructions", [None, "  "])
async def test_copilot_warmup_and_function_result_replay(native_engine, lookup_tool, instructions):
    prepare = copilot_socket(native_engine[0], business=True)
    tool = lookup_tool
    warm = await prepare(
        input=[],
        generate=False,
        instructions="Remember Jane Doe",
        tools=[tool],
        tool_choice="required",
    )
    start, *_, end = business_events("warm")
    end["response"]["output"] = []
    end["sequence_number"] = 1
    await warm.feed(start)
    await warm.feed(end)
    op = await prepare("warm", input="Look up Jane Doe", instructions=instructions)
    assert op.payload["instructions"] == GUARD_INSTRUCTION + "\n\nRemember " + REVERSIBLE_TOKEN
    assert op.payload["tools"] == [tool] and op.payload["tool_choice"] == "required"
    emitted = []
    for event in openai_stream_events("responses", tools=True):
        replies = await op.feed(event)
        if event["type"] != "response.completed":
            assert "call-example" not in str(replies)
        emitted.extend(replies)
    call = emitted[-1]["response"]["output"][-1]
    assert json.loads(call["arguments"])["person"] == "Jane Doe"
    result = {"type": "function_call_output", "call_id": call["call_id"], "output": "Jane Doe"}
    follow = await prepare(op.processor.response_id, input=[result])
    assert [i["type"] for i in follow.payload["input"]][-2:] == [
        "function_call",
        "function_call_output",
    ]
    assert "Jane Doe" not in str(follow.payload)
    assert not follow.payload.get("tools")
    with pytest.raises(InvalidReversalError):
        for event in openai_stream_events("responses", tools=True):
            if "response" in event:
                event["response"]["id"] = "retired"
            event = json.loads(json.dumps(event).replace("call-example", "new-call"))
            assert "new-call" not in str(await follow.feed(event))
    with pytest.raises(GatewayPolicyError):
        await prepare(op.processor.response_id, input=[dict(result, call_id="wrong")], tools=[tool])


async def test_copilot_replay_cannot_restore_retired_alias(reasoning_engine, lookup_tool):
    prepare = copilot_socket(reasoning_engine[0], business=True)
    root = await prepare(input="Start", tools=[dict(lookup_tool, description="For Jane Doe")])
    assert root.payload["tools"][0]["description"] == "For " + REVERSIBLE_TOKEN
    for event in openai_stream_events("responses", text="Ready"):
        await root.feed(event)
    child = await prepare(root.processor.response_id, input="Continue", tools=[lookup_tool])
    clean = openai_stream_events("responses", text="Ready", tools=True)
    stale = openai_stream_events("responses", tools=True)
    with pytest.raises(InvalidReversalError):
        for event, previous in zip(clean, stale, strict=True):
            if "response" in event:
                event["response"]["id"] = "next"
            if event.get("output_index") == 1:
                event = previous
            if event["type"] == "response.completed":
                event["response"]["output"][1] = previous["response"]["output"][1]
            assert "call-example" not in str(await child.feed(event))


async def test_copilot_rejected_tool_turn_issues_no_receipts(
    reasoning_engine, lookup_tool, monkeypatch
):
    client, state = reasoning_engine
    prepare = copilot_socket(client, business=True)
    op = await prepare(tools=[lookup_tool])
    monkeypatch.setattr(conversation, "_MAX_HISTORY_ITEMS", 3)
    *events, terminal = openai_stream_events("responses", reasoning=True, tools=True)
    for event in events:
        assert "call-example" not in str(await op.feed(event))
    with pytest.raises(InvalidEngineReplyError):
        await op.feed(terminal)
    assert not state["receipts"] and not state["values"]
    thought = {"type": "reasoning", "summary": [], "encrypted_content": "opaque-responses-state"}
    with pytest.raises(GatewayPolicyError) as error:
        await prepare(input=[thought, {"role": "user", "content": "Next"}])
    assert error.value.code == "unverified_reasoning"


async def test_copilot_only_replayed_assistant_can_follow_a_pending_call(
    native_engine, lookup_tool
):
    client, scans = native_engine
    prepare = copilot_socket(client, business=True)
    op = await prepare(tools=[lookup_tool])
    start, *items, end = openai_stream_events("responses", tools=True)
    for item in items:
        item["output_index"] = 1 - item["output_index"]
    items.sort(key=lambda item: item["output_index"])
    end["response"]["output"].reverse()
    for index, event in enumerate([start, *items, end]):
        await op.feed(dict(event, sequence_number=index))
    result = {"type": "function_call_output", "call_id": "call-example", "output": "Jane Doe"}
    parent = op.processor.response_id
    with pytest.raises(GatewayPolicyError):
        await prepare(parent, input=[{"role": "assistant", "content": "extra"}, result])
    follow = await prepare(parent, input=[result])
    assert [item["type"] for item in follow.payload["input"][-3:]] == [
        "function_call",
        "message",
        "function_call_output",
    ]
    assert len(scans) == 2 and follow.payload["input"][-1]["output"] == REVERSIBLE_TOKEN
    assert "Jane Doe" not in str(follow.payload)


@pytest.mark.parametrize(("slots", "values"), [(5, 1), (6, 1), (6, 1025)])
async def test_copilot_reserves_a_result_per_parallel_call(
    native_engine, lookup_tool, monkeypatch, slots, values
):
    monkeypatch.setattr(conversation, "_MAX_HISTORY_ITEMS", slots)
    prepare = copilot_socket(native_engine[0], business=True)
    lookup_tool["parameters"]["properties"]["count"] = {
        "type": "array",
        "items": {"type": "integer"},
    }
    op = await prepare(tools=[lookup_tool])
    *events, end = openai_stream_events("responses", tools=True, tool_count=2)
    # Each call fits alone. The result turn must also fit both calls together.
    for i, call in enumerate(end["response"]["output"][1:]):
        numbers = list(range(i * values, (i + 1) * values))
        args = json.dumps({"person": REVERSIBLE_TOKEN, "count": numbers})
        call["arguments"] = args
        fragments = iter((args[:16], args[16:]))
        for event in events:
            if event.get("item_id") == call["id"]:
                if event["type"].endswith(".delta"):
                    event["delta"] = next(fragments)
                else:
                    event["arguments"] = args
            if event["type"] == "response.output_item.done" and event["item"]["id"] == call["id"]:
                event["item"]["arguments"] = args
    for event in events:
        assert "function_call" not in str(await op.feed(event))
    if slots == 5 or values == 1025:
        with pytest.raises(InvalidEngineReplyError):
            await op.feed(end)
        return
    await op.feed(end)
    results = [
        {"type": "function_call_output", "call_id": f"call-{i}", "output": "ok"} for i in range(2)
    ]
    child = await prepare(op.processor.response_id, input=results)
    assert child.payload["input"][-2:] == results


@pytest.mark.parametrize("count", [127, 128])
async def test_copilot_socket_reserves_room_for_results(native_engine, lookup_tool, count):
    prepare = copilot_socket(native_engine[0], business=True)
    history = []
    for number in range(count):
        call = {
            "type": "function_call",
            "name": "lookup",
            "call_id": f"call-{number}",
            "arguments": '{"person":"Jane Doe"}',
        }
        history.extend(
            [call, {"type": "function_call_output", "call_id": call["call_id"], "output": "ok"}]
        )
    op = await prepare(input=history, tools=[lookup_tool])
    events = openai_stream_events("responses", tools=True)
    if count == 128:
        with pytest.raises(InvalidReversalError):
            for event in events:
                assert "call-example" not in str(await op.feed(event))
    else:
        for event in events:
            await op.feed(event)
        result = {"type": "function_call_output", "call_id": "call-example", "output": "ok"}
        child = await prepare(op.processor.response_id, input=[result])
        assert child.payload["input"][-1] == result


@pytest.mark.parametrize("case", ["covered", "uncovered", "lane", "model", "tools", "cached"])
async def test_copilot_socket_subscription_scan(case, native_engine, engine_reply):
    client, calls = native_engine
    admission, headers, payload = subscription_turn("responses")
    handler = StreamHandler(client)
    await handler.handle(header_request(headers, policy=admission))
    lane = "Lane-1"
    if case in {"covered", "uncovered"}:
        engine_reply["entities"].append("SECOND")
        engine_reply["analysis"]["overlap_count"] = 1
        engine_reply["report"]["rows"].append(
            dict(
                engine_reply["report"]["rows"][0],
                entity_type="SECOND",
                transformed_count=0,
                unique_transformed_count=0,
            )
        )
        if case == "covered":
            engine_reply["overlap_covered"] = {"SECOND": 1}
    elif case in {"model", "lane"}:
        engine_reply["reversal"][REVERSIBLE_TOKEN] = lane if case == "lane" else payload["model"]
    elif case == "tools":
        payload["tools"] = [{"type": "function", "name": "lookup"}]
    elif case == "cached":
        engine_reply["analysis"]["cached_decision_applied"] = True
    operation = inspect_websocket_request(
        handler, payload, inherited_sources=[], session_id="gateway", stream_id=lane
    )
    if case == "covered":
        approved = await operation
        assert approved["model"] == payload["model"] and approved["input"] == REVERSIBLE_TOKEN
        assert handler.response_notice_allowed
        assert calls[0]["destination_model"] == COPILOT_SUBSCRIPTION
        assert calls[0]["stable_placeholders"] and calls[0]["scope"] == "request"
        assert {lane, payload["model"]} <= {item["text"] for item in calls[0]["segments"]}
    else:
        with pytest.raises(InvalidEngineReplyError if case == "cached" else GatewayPolicyError):
            await operation
    assert len(calls) == int(case != "tools")


@pytest.mark.parametrize(
    "kind,update",
    [
        ("inline", {"extra": {"context": [{"text": "private"}]}}),
        ("inline", {"extra": {"context": ["safe"], "unreviewed": "private"}}),
        ("inline", {"model": "provider-chat"}),
        (
            "chat",
            {
                "messages": [{"role": "user", "content": "ok"}],
                "prediction": {"type": "content", "content": "safe", "sidecar": "private"},
            },
        ),
        (
            "chat",
            {
                "messages": [{"role": "user", "content": "ok"}],
                "prediction": {"type": "content", "content": [{"text": "private"}]},
            },
        ),
        ("responses", {"input": "ok", "prediction": {"type": "content", "content": "private"}}),
        (
            "chat",
            {"messages": [{"role": "user", "content": "ok", "copilot_references": ["private"]}]},
        ),
        ("responses", {"input": "ok", "metadata": {"source": "private"}}),
        ("responses", {"input": "ok", "tool_choice": "auto"}),
        (
            "responses",
            {
                "input": [
                    {"role": "user", "content": [{"type": "input_image", "image_url": "private"}]}
                ]
            },
        ),
    ],
)
async def test_copilot_unknown_context_is_rejected_before_analysis(kind, update, native_engine):
    client, calls = native_engine
    admission, headers = copilot_route(kind)
    payload = inline_request() if kind == "inline" else {"model": "provider-chat"}
    handler = StreamHandler(client)
    await handler.handle(header_request(headers, policy=admission))
    with pytest.raises(GatewayPolicyError):
        await handler.handle(body_request(encoded({**payload, **update}), policy=admission))
    assert calls == []


async def test_copilot_subscription_rejection_logs_only_destination(native_engine, caplog):
    client, calls = native_engine
    admission, headers, payload = subscription_turn("chat")
    payload.update(model="Jane.Doe-private-123", messages="invalid")

    async def requests():
        yield header_request(headers, policy=admission)
        yield body_request(encoded(payload), policy=admission)

    replies = [reply async for reply in ExtProcServicer(client).Process(requests(), object())]
    assert replies[-1].HasField("immediate_response") and not calls
    assert payload["model"] not in caplog.text
    assert f"model={COPILOT_SUBSCRIPTION} phase=request_admission" in caplog.text


async def test_copilot_claimed_mask_without_changed_text_denies_dispatch(
    engine_reply, engine_client
):
    admission, headers = copilot_route("chat")
    engine_reply["applied_actions"] = ["mask"]
    engine_reply["report"]["rows"][0]["action"] = "mask"
    engine_reply["reversal"] = {}
    messages = [{"role": "user", "content": "Jane Doe"}]
    engine_reply["request"]["messages"] = messages

    async def requests():
        yield header_request(headers, policy=admission)
        yield body_request(
            encoded({"model": "provider-chat", "messages": messages}), policy=admission
        )

    outputs = [res async for res in ExtProcServicer(engine_client).Process(requests(), object())]
    assert outputs[-1].immediate_response.status.code == 503
    assert all(
        not res.HasField("request_body") and not res.dynamic_metadata.fields for res in outputs
    )


@pytest.mark.parametrize(
    "private_text,original,transformed,allowed",
    [
        ("Jane Doe", "Jane Doe", f"Jane Doe {REVERSIBLE_TOKEN}", False),
        ("Jane Doe", "Jane Doe / Jane Doe", f"Jane Doe / {REVERSIBLE_TOKEN}", True),
        ("Jane Doe", "Jane Jane DoeDoe", f"Jane {REVERSIBLE_TOKEN}Doe", True),
        ("PERSON", "PERSON", REVERSIBLE_TOKEN, True),
    ],
)
async def test_copilot_prediction_replacement_accounts_for_surviving_text(
    private_text, original, transformed, allowed, engine_reply, engine_client
):
    admission, headers = copilot_route("chat")
    messages = [{"role": "user", "content": "Suggest an edit."}]
    payload = {
        "model": "provider-chat",
        "messages": messages,
        "prediction": {"type": "content", "content": original},
    }
    engine_reply["request"]["messages"] = [*messages, {"role": "user", "content": transformed}]
    engine_reply["analysis"]["text_leaf_count"] = 2
    engine_reply["reversal"][REVERSIBLE_TOKEN] = private_text

    async def requests():
        yield header_request(headers, policy=admission)
        yield body_request(encoded(payload), policy=admission)

    outputs = [res async for res in ExtProcServicer(engine_client).Process(requests(), object())]
    if allowed:
        body = json.loads(outputs[-1].request_body.response.body_mutation.body)
        assert body["prediction"]["content"] == transformed
    else:
        assert outputs[-1].immediate_response.status.code == 503
        assert all(
            not res.HasField("request_body") and not res.dynamic_metadata.fields for res in outputs
        )


@pytest.mark.parametrize(
    "changes,duplicate",
    [
        ({"host": "api.business.githubcopilot.com"}, None),
        ({":authority": "api.githubcopilot.com.:443"}, None),
        ({":authority": "api.githubcopilot.com:444"}, None),
        ({":scheme": "http"}, None),
        ({}, ":authority"),
        ({}, ":scheme"),
        ({"host": "api.githubcopilot.com"}, "host"),
        ({}, "editor-version"),
    ],
)
async def test_copilot_denies_conflicting_or_repeated_origin_headers(
    changes, duplicate, native_engine
):
    admission, headers = copilot_route("chat")
    event = header_request(headers | changes, policy=admission)
    if duplicate is not None:
        event.request_headers.headers.headers.add(
            key=duplicate, value=(headers | changes)[duplicate]
        )
    client, calls = native_engine
    with pytest.raises(GatewayPolicyError):
        await StreamHandler(client).handle(event)
    assert not calls


@pytest.mark.parametrize(
    "profile,host",
    [
        ("chat", "api.githubcopilot.com"),
        ("responses", "api.business.githubcopilot.com"),
        ("inline", "copilot-proxy.githubusercontent.com"),
    ],
)
async def test_copilot_accepts_only_the_bound_inference_host(profile, host, engine_client):
    admission, headers = copilot_route(profile)
    admission["request_context"]["upstream_authority"] = host
    headers.update({":authority": host.upper() + ":443", "host": host})
    res = await StreamHandler(engine_client).handle(header_request(headers, policy=admission))
    assert res is not None and res.HasField("request_headers")
    admission["request_context"].pop("upstream_authority")
    with pytest.raises(GatewayPolicyError):
        await StreamHandler(engine_client).handle(header_request(headers, policy=admission))


@pytest.mark.parametrize(
    "change",
    [
        "global",
        "uninspected",
        "trace",
        "no-model-grant",
        "canonical-id",
        "query",
        "generic-profile",
        "no-bearer",
    ],
)
async def test_copilot_requires_inspection_and_exact_native_authorization(change, native_engine):
    client, calls = native_engine
    admission, headers = copilot_route("inline")
    ctx = admission["request_context"]
    match change:
        case "global":
            ctx["provider_credential_source"] = "global"
        case "uninspected":
            admission["destination_policy"]["models"]["example-chat"] = False
        case "trace":
            admission["model_bindings"]["example-chat"]["content_tracing_enabled"] = True
        case "no-model-grant":
            ctx["permissions"] = ["llm:invoke"]
        case "canonical-id":
            headers[":path"] = "/v1/engines/example-chat/completions"
        case "query":
            headers[":path"] += "?context=private"
        case "generic-profile":
            del ctx["upstream_authority"]
            ctx["protocol_profile"] = "openai-chat-completions-v1"
            headers[":path"] = "/v1/chat/completions"
        case "no-bearer":
            del headers["authorization"]
    handler = StreamHandler(client)
    with pytest.raises(GatewayPolicyError):
        await handler.handle(header_request(headers, policy=admission))
        await handler.handle(body_request(encoded(inline_request()), policy=admission))
    assert calls == []


_PROXY_HOSTS = (
    "copilot-proxy.githubusercontent.com",
    "proxy.business.githubcopilot.com",
    "proxy.individual.githubcopilot.com",
)


def bound_copilot(kind, host, model):
    admission, headers = copilot_route(kind)
    admission["request_context"]["upstream_authority"] = host
    admission["model_bindings"]["example-chat"]["upstream_model"] = model
    headers.update({":authority": f"{host}:443", "host": host})
    if kind == "inline":
        headers[":path"] = f"/v1/engines/{model}/completions"
    return admission, headers


@pytest.mark.parametrize(
    "host,admitted",
    [
        ("api.githubcopilot.com", True),
        ("api.business.githubcopilot.com", True),
        ("api.individual.githubcopilot.com", True),
        *((host, False) for host in _PROXY_HOSTS),
    ],
)
async def test_copilot_diagnostic_turn_depends_on_bound_authority(
    host, admitted, diagnostic_turn, native_engine
):
    _, _, payload = diagnostic_turn
    admission, headers = bound_copilot("chat", host, payload["model"])
    client, calls = native_engine
    handler = StreamHandler(client)
    await handler.handle(header_request(headers, policy=admission))
    body = body_request(encoded(payload), policy=admission)
    if not admitted:
        with pytest.raises(GatewayPolicyError):
            await handler.handle(body)
        assert not calls
        return
    result = await handler.handle(body)
    assert result is not None and result.HasField("request_body") and len(calls) == 1
    wire = json.loads(result.request_body.response.body_mutation.body)
    assert wire["tools"] == payload["tools"]
    assert wire["messages"][-2]["tool_calls"][0]["id"] == wire["messages"][-1]["tool_call_id"]
    assert REVERSIBLE_TOKEN in str(wire) and "Jane Doe" not in str(wire)


@pytest.mark.parametrize("host", _PROXY_HOSTS)
@pytest.mark.parametrize(
    "variant", ["prediction", "prediction_only", "no_prediction", "empty_prediction_removed"]
)
async def test_copilot_suggestion_host_scans_native_nes(host, variant, native_engine):
    # vscode-copilot-chat 5863f5a: Xtab275 edit-window text, serialized via createCapiRequestBody.
    payload = json.loads((FIXTURES / "copilot-nes-request.json").read_text())
    if variant == "prediction_only":
        user = payload["messages"][1]
        user["content"] = user["content"].replace("Jane Doe", "owner")
    elif variant != "prediction":
        del payload["prediction"]
    if variant == "no_prediction":
        payload["max_tokens"] = 4096
    admission, headers = bound_copilot("chat", host, payload["model"])
    client, calls = native_engine
    handler = StreamHandler(client)
    await handler.handle(header_request(headers, policy=admission))
    result = await handler.handle(body_request(encoded(payload), policy=admission))
    assert result is not None and result.HasField("request_body")
    expected_segments = [message["content"] for message in payload["messages"]]
    if "prediction" in payload:
        expected_segments.append(payload["prediction"]["content"])
    assert len(calls) == 1 and calls[0]["destination_model"] == "example-chat"
    assert calls[0]["scope"] == "request" and calls[0]["text_pii_enabled"]
    assert [s["text"] for s in calls[0]["segments"]] == expected_segments
    expected = json.loads(json.dumps(payload).replace("Jane Doe", REVERSIBLE_TOKEN))
    expected["messages"].insert(0, {"role": "system", "content": GUARD_INSTRUCTION})
    assert json.loads(result.request_body.response.body_mutation.body) == expected
    context = MessageToDict(result.dynamic_metadata)["neurwerk.request_context"]
    assert context["resolved_model"] == "copilot-nes-oct" and context["upstream_authority"] == host
    assert context["request_text_inspection"] == "scanned"


@pytest.mark.parametrize(
    "markers,accepted",
    [
        (["area", "/edit", "edit", "/area"], False),
        (["edit", "/edit"], False),
        (["area", "edit", "/edit"], False),
        (["area", "edit", "/area", "area", "/edit", "/area"], False),
        (["/edit", "area", "edit", "edit", "/edit", "/edit", "/area", "edit"], True),
    ],
)
async def test_copilot_nes_requires_an_enclosed_ordered_window(markers, accepted, native_engine):
    payload = json.loads((FIXTURES / "copilot-nes-request.json").read_text())
    names = {"area": "area_around_code_to_edit", "edit": "code_to_edit"}
    lines = [
        f"<|{'/' if marker.startswith('/') else ''}{names[marker.lstrip('/')]}|>"
        for marker in markers
    ]
    payload["messages"][1]["content"] = "\n".join(["```", *lines, "```"])
    admission, headers = bound_copilot("chat", _PROXY_HOSTS[0], payload["model"])
    client, calls = native_engine
    handler = StreamHandler(client)
    await handler.handle(header_request(headers, policy=admission))
    body = body_request(encoded(payload), policy=admission)
    if not accepted:
        with pytest.raises(GatewayPolicyError):
            await handler.handle(body)
        assert not calls
        return
    result = await handler.handle(body)
    assert result is not None and result.HasField("request_body") and len(calls) == 1


@pytest.mark.parametrize(
    "suffix,on_finish",
    [("<", False), ("<", True), ("<NEURWERK_PII_", False), ("<REV_PERSON_", False)],
)
async def test_copilot_nes_text_tail_before_choice_finish(suffix, on_finish, native_engine):
    payload = json.loads((FIXTURES / "copilot-nes-request.json").read_text())
    model = payload["model"]
    admission, headers = bound_copilot("chat", _PROXY_HOSTS[1], model)
    client, _ = native_engine
    handler = StreamHandler(client)
    await handler.handle(header_request(headers, policy=admission))
    await handler.handle(body_request(encoded(payload), policy=admission))
    await handler.handle(response_headers("text/event-stream", policy=admission))

    async def send(data, end=False):
        response = await handler.handle(response_body(data, end_of_stream=end, policy=admission))
        assert response is not None
        return response.response_body.response.body_mutation.streamed_response.body

    first = diagnostic_chunk({"content": "owner = " + REVERSIBLE_TOKEN[:12]}, model=model)
    assert not await send(first[:13])
    emitted = await send(first[13:])
    remainder = REVERSIBLE_TOKEN[12:] + " " + suffix
    if not on_finish:
        emitted += await send(diagnostic_chunk({"content": remainder}, model=model))
    finish = diagnostic_chunk({"content": remainder} if on_finish else {}, "stop", model=model)
    if suffix != "<":
        with pytest.raises((InvalidReversalError, ValueError), match="incomplete"):
            await send(finish)
        return
    emitted += await send(finish)
    choices = [
        json.loads(e.data)["choices"][0] for e in SseDecoder().feed(emitted.decode(), final=True)
    ]
    assert "".join(c["delta"].get("content", "") for c in choices[:-1]) == "owner = Jane Doe <"
    assert all(c["finish_reason"] is None for c in choices[:-1])
    assert choices[-1]["finish_reason"] == "stop" and not choices[-1]["delta"].get("content")
    assert await send(b"data: [DO") == b""
    terminal = await send(b"NE]\n\n", end=True)
    assert [e.data for e in SseDecoder().feed(terminal.decode(), final=True)] == ["[DONE]"]


async def reject_suggestion(kind, admission, headers, model, engine):
    profile = "responses" if kind == "socket" else kind
    payload: dict[str, object] = {"model": model}
    if profile == "responses":
        payload.update(input="Jane Doe", store=False)
    elif profile == "inline":
        payload = inline_request()
    else:
        payload["messages"] = [{"role": "user", "content": "Jane Doe"}]
        if profile == "messages":
            payload.update(max_tokens=64, stream=True)
    client, state = engine
    handler = StreamHandler(client)
    with pytest.raises(GatewayPolicyError) as denied:
        await handler.handle(header_request(headers, policy=admission))
        if kind == "socket":
            await inspect_websocket_request(
                handler, payload, inherited_sources=[], session_id="gateway"
            )
        else:
            await handler.handle(body_request(encoded(payload), policy=admission))
    assert not state["segments"] and handler.request_context is None
    return denied.value.code


@pytest.mark.parametrize(
    "kind,model",
    [
        ("chat", "copilot-nes-lysithea-24"),
        ("messages", "copilot-nes-xtab"),
        ("responses", "nes-callisto"),
        ("socket", "copilot-nes-oct"),
        ("socket", "copilot-nes-lysithea-24"),
        ("socket", "gpt-4o-copilot"),
    ],
)
async def test_suggestion_model_cannot_use_subscription(kind, model, reasoning_engine):
    admission, headers, _ = subscription_turn("responses" if kind == "socket" else kind)
    code = await reject_suggestion(kind, admission, headers, model, reasoning_engine)
    assert code == "unknown_model"


async def test_suggestion_reservations_preserve_conversation_model(native_engine):
    client, calls = native_engine
    turn = subscription_turn("chat")
    turn[2]["model"] = "gpt-4o"
    handler, _ = await start_subscription(turn, client)
    assert handler.request_context.resolved_model == "gpt-4o" and len(calls) == 1


async def test_unqualified_inline_engine_is_denied_even_with_a_binding(reasoning_engine):
    model = "gpt-4o-copilot"
    admission, headers = bound_copilot("inline", "proxy.business.githubcopilot.com", model)
    code = await reject_suggestion("inline", admission, headers, model, reasoning_engine)
    assert code == "unknown_model"


@pytest.mark.parametrize("kind", ["chat", "messages", "responses", "socket"])
@pytest.mark.parametrize("subscription", [False, True])
async def test_inline_engine_cannot_use_conversation_grants(kind, subscription, reasoning_engine):
    profile = "responses" if kind == "socket" else kind
    model = "gpt-41-copilot"
    if subscription:
        admission, headers, _ = subscription_turn(profile)
    else:
        admission, headers = bound_copilot(profile, "api.githubcopilot.com", model)
    await reject_suggestion(kind, admission, headers, model, reasoning_engine)


@pytest.mark.parametrize(
    "kind,destination",
    [
        ("chat", "gpt-41-copilot"),
        ("chat", "remote/github/copilot/gpt-41-copilot"),
        ("responses", "gpt-41-copilot"),
        ("responses", "remote/github/copilot/gpt-41-copilot"),
        ("socket", "remote/github/copilot/gpt-41-copilot"),
        ("socket", "remote/github/copilot/copilot-nes-lysithea-24"),
        ("chat", "copilot-nes-oct"),
        ("chat", "nes-callisto"),
        ("inline", "copilot-nes-oct"),
        ("inline", "remote/github/copilot/copilot-nes-oct"),
    ],
)
async def test_suggestion_grant_cannot_be_reused_through_provider_alias(
    kind, destination, reasoning_engine
):
    profile = "responses" if kind == "socket" else kind
    inline = kind == "inline"
    host = "proxy.business.githubcopilot.com" if inline else "api.githubcopilot.com"
    model = "gpt-41-copilot" if inline else "other"
    admission, headers = bound_copilot(profile, host, model)
    admission = json.loads(json.dumps(admission).replace("example-chat", destination))
    code = await reject_suggestion(kind, admission, headers, model, reasoning_engine)
    assert code == "unknown_model"


@pytest.mark.parametrize(
    "requested,upstream",
    [
        ("example-chat", "gpt-41-copilot"),
        ("example-chat", "copilot-nes-xtab"),
        ("gpt-41-copilot", "other"),
        ("copilot-nes-oct", None),
    ],
)
async def test_suggestion_model_cannot_be_a_chat_alias_or_fallback(
    requested, upstream, native_engine
):
    if upstream is None:
        admission, headers, _ = subscription_turn("chat")
    else:
        admission, headers = bound_copilot("chat", "api.githubcopilot.com", upstream)
        if requested != "example-chat":
            admission = json.loads(json.dumps(admission).replace("example-chat", requested))
    client, calls = native_engine
    handler = StreamHandler(client)
    await handler.handle(header_request(headers, policy=admission))
    payload = {"model": requested, "messages": [{"role": "user", "content": "Jane Doe"}]}
    with pytest.raises(GatewayPolicyError) as denied:
        await handler.handle(body_request(encoded(payload), policy=admission))
    assert denied.value.code == "unknown_model"
    assert not calls and handler.request_context is None


@pytest.mark.parametrize("host", [*_PROXY_HOSTS, "api.individual.githubcopilot.com"])
async def test_copilot_suggestion_host_and_individual_api_inline(host, native_engine):
    client, calls = native_engine
    admission, headers = bound_copilot("inline", host, "gpt-41-copilot")
    handler = StreamHandler(client)
    await handler.handle(header_request(headers, policy=admission))
    result = await handler.handle(body_request(encoded(inline_request()), policy=admission))
    assert result is not None and result.HasField("request_body") and len(calls) == 1
    assert (
        json.loads(result.request_body.response.body_mutation.body)["suffix"]
        == f"suffix {REVERSIBLE_TOKEN}"
    )


@pytest.mark.parametrize("kind", ["chat", "responses"])
async def test_copilot_individual_api_explicit_binding(kind, engine_client):
    admission, headers = bound_copilot(kind, "api.individual.githubcopilot.com", "gpt-4.1")
    content = (
        {"input": "Jane Doe"}
        if kind == "responses"
        else {"messages": [{"role": "user", "content": "Jane Doe"}]}
    )
    handler = StreamHandler(engine_client)
    await handler.handle(header_request(headers, policy=admission))
    result = await handler.handle(
        body_request(encoded({"model": "gpt-4.1", **content}), policy=admission)
    )
    assert result is not None and result.HasField("request_body")
    assert REVERSIBLE_TOKEN in result.request_body.response.body_mutation.body.decode()


@pytest.mark.parametrize(
    "kind,host,header_changes",
    [
        ("responses", _PROXY_HOSTS[0], {}),
        ("responses", _PROXY_HOSTS[1], {}),
        ("responses", _PROXY_HOSTS[2], {}),
        ("inline", _PROXY_HOSTS[1], {}),  # NES is not a FIM engine, even if bound.
        ("chat", _PROXY_HOSTS[1], {":path": "/responses"}),
        ("chat", _PROXY_HOSTS[0], {":method": "GET"}),
        ("chat", _PROXY_HOSTS[1], {":authority": _PROXY_HOSTS[2], "host": _PROXY_HOSTS[2]}),
        (
            "chat",
            "api.githubcopilot.com",
            {
                ":authority": "api.individual.githubcopilot.com",
                "host": "api.individual.githubcopilot.com",
            },
        ),
    ],
)
async def test_copilot_suggestion_host_denies_wrong_route(
    kind, host, header_changes, native_engine
):
    admission, headers = bound_copilot(kind, host, "copilot-nes-oct")
    client, calls = native_engine
    with pytest.raises(GatewayPolicyError):
        await StreamHandler(client).handle(
            header_request(headers | header_changes, policy=admission)
        )
    assert calls == []


@pytest.mark.parametrize(
    "change",
    [
        "other_bound_model",
        "not_bound",
        "chat",
        "ordinary_system",
        "ordinary_user",
        "tools",
        "tool_result",
        "prediction_sidecar",
        "max_tokens_with_prediction",
        "stream_false",
    ],
)
async def test_copilot_suggestion_host_denies_wrong_body(change, native_engine):
    payload = json.loads((FIXTURES / "copilot-nes-request.json").read_text())
    model = "gpt-4.1" if change in {"other_bound_model", "not_bound"} else payload["model"]
    admission, headers = bound_copilot("chat", "proxy.business.githubcopilot.com", model)
    match change:
        case "other_bound_model":
            payload["model"] = model
        case "chat":
            payload = {"model": model, "messages": [{"role": "user", "content": "ordinary chat"}]}
        case "ordinary_system":
            payload["messages"][0]["content"] = "You are a general assistant."
        case "ordinary_user":
            payload.pop("prediction")
            payload["messages"][1]["content"] = "ordinary chat"
        case "tools":
            payload["tools"] = [{"type": "function", "function": {"name": "get_errors"}}]
        case "tool_result":
            payload["messages"].append(
                {"role": "tool", "content": "private", "tool_call_id": "call_1"}
            )
        case "prediction_sidecar":
            payload["prediction"]["extra"] = "private"
        case "max_tokens_with_prediction":
            payload["max_tokens"] = 4096
        case "stream_false":
            payload["stream"] = False
    client, calls = native_engine
    handler = StreamHandler(client)
    await handler.handle(header_request(headers, policy=admission))
    with pytest.raises(GatewayPolicyError):
        await handler.handle(body_request(encoded(payload), policy=admission))
    assert calls == []
