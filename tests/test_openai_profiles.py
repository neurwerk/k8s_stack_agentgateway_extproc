"""V5 closed response schemas and protocol completion at the real gRPC boundary."""

import json
import logging
from copy import deepcopy
from typing import Any

import grpc
import httpx
import pytest
from pydantic import ValidationError

from agentgateway_extproc.config.settings import EngineSettings, Settings
from agentgateway_extproc.controllers.grpc_servicer import ExtProcServicer
from agentgateway_extproc.gen import ext_proc_pb2
from agentgateway_extproc.lib.engine.client import EngineClient
from agentgateway_extproc.lib.pipeline.guard import GUARD_INSTRUCTION
from agentgateway_extproc.lib.pipeline.mcp_sources import source_marker
from agentgateway_extproc.lib.pipeline.openai_response import validate_json_response
from agentgateway_extproc.lib.pipeline.response import WebSocketResponseProcessor
from agentgateway_extproc.lib.pipeline.sse import SseDecoder
from agentgateway_extproc.lib.pipeline.stream_handler import StreamHandler
from agentgateway_extproc.models.exceptions import InvalidReversalError
from agentgateway_extproc.models.openai_response import ChatChunk

from .conftest import (
    REVERSIBLE_TOKEN,
    add_policy,
    body_request,
    header_request,
    mock_http_session,
    response_body,
    response_headers,
)
from .openai_fixtures import event_bytes, response_payload, safety_buffering_events, stream_events
from .test_admission import admission as admission
from .test_admission import body, headers
from .test_fail_closed import FakeAioContext, StreamAbortedError
from .test_reasoning import reasoning_engine as reasoning_engine

SENTINEL = "synthetic-sentinel"


@pytest.mark.parametrize("kind", ["chat", "responses"])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("output_mode", ["plain", "summary", "structured"])
async def test_source_history_enforced_without_automatic_answer_labels(
    admission, source_engine, kind, streaming, output_mode
):
    structured = output_mode == "structured"
    client, calls = source_engine
    admission["destination_policy"]["models"]["example-chat"] = False
    messages = request_messages(admission, kind, stream=streaming)
    old = source_marker(["MCP_TOOL_SALESFORCE"]) + "business"
    tool = source_marker(["MCP_TOOL_BRAVE"]) + "lookup"
    payload = json.loads(messages[1].request_body.body)
    if kind == "chat":
        payload["messages"] = [
            {"role": "assistant", "content": old},
            {"role": "tool", "tool_call_id": "call-1", "content": tool},
            {"role": "user", "content": "Summarize the full history"},
        ]
        if structured:
            payload["response_format"] = {"type": "json_object"}
    else:
        payload["input"] = [
            {"type": "message", "role": "assistant", "content": old},
            {"type": "function_call_output", "call_id": "call-1", "output": tool},
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": old}]},
            {"type": "message", "role": "user", "content": "Summarize the full history"},
        ]
        if structured:
            payload["text"] = {"format": {"type": "json_object"}}
    handler = StreamHandler(client)
    await handler.handle(messages[0])
    request = await handler.handle(body_request(json.dumps(payload).encode(), policy=admission))
    assert request is not None
    assert calls[0]["mcp_sources"] == ["MCP_TOOL_BRAVE", "MCP_TOOL_SALESFORCE"]
    assert calls[0]["text_pii_enabled"] is False
    forwarded = json.loads(request.request_body.response.body_mutation.body)
    assert (
        forwarded["messages"][0]["content"] if kind == "chat" else forwarded["instructions"]
    ) == GUARD_INSTRUCTION
    handler.response_notice_allowed = False
    await handler.handle(
        response_headers("text/event-stream" if streaming else "application/json", policy=admission)
    )
    marker = source_marker(["MCP_TOOL_BRAVE", "MCP_TOOL_SALESFORCE"])
    expected = (
        '{"summary":"business"}'
        if structured
        else (marker + "Summary" if output_mode == "summary" else "Summary")
    )
    text = expected if structured else expected + GUARD_INSTRUCTION
    if not streaming:
        reply = await handler.handle(
            response_body(json.dumps(response_payload(kind, text=text)).encode(), policy=admission)
        )
        assert reply is not None
        result = json.loads(reply.response_body.response.body_mutation.streamed_response.body)
        actual = (
            result["choices"][0]["message"]["content"]
            if kind == "chat"
            else result["output"][0]["content"][0]["text"]
        )
        assert actual == expected
        if output_mode == "summary" and kind == "chat":
            # Compacted context keeps classifications without the original tool history.
            payload["messages"] = [
                {"role": "assistant", "content": actual},
                {"role": "user", "content": "Continue from this summary"},
            ]
            compacted = StreamHandler(client)
            await compacted.handle(messages[0])
            await compacted.handle(body_request(json.dumps(payload).encode(), policy=admission))
            assert calls[-1]["mcp_sources"] == ["MCP_TOOL_BRAVE", "MCP_TOOL_SALESFORCE"]
            assert calls[-1]["text_pii_enabled"] is False
        return
    emitted = ""
    early = ""
    for event in stream_events(kind, text=text):
        reply = await handler.handle(
            response_body(event_bytes(kind, event), end_of_stream=False, policy=admission)
        )
        if reply is not None:
            fragment = reply.response_body.response.body_mutation.streamed_response.body.decode()
            emitted += fragment
            if isinstance(event, dict) and (
                event.get("type") == "response.output_text.delta"
                or (
                    kind == "chat"
                    and event.get("choices")
                    and "content" in event["choices"][0]["delta"]
                )
            ):
                early += fragment
    reply = await handler.handle(response_body(b"", policy=None))
    assert reply is not None
    emitted += reply.response_body.response.body_mutation.streamed_response.body.decode()
    frames = [
        json.loads(frame.data)
        for frame in SseDecoder().feed(emitted, final=True)
        if frame.data != "[DONE]"
    ]
    if kind == "chat":
        actual = "".join(
            choice["delta"].get("content", "")
            for frame in frames
            for choice in frame.get("choices", [])
        )
    else:
        actual = "".join(
            frame["delta"] for frame in frames if frame["type"] == "response.output_text.delta"
        )
        assert (
            next(frame["text"] for frame in frames if frame["type"] == "response.output_text.done")
            == expected
        )
        assert frames[-1]["response"]["output"][0]["content"][0]["text"] == expected
    assert actual == expected
    assert ("NEURWERK_MCP_SOURCES" in early) is (output_mode == "summary")


@pytest.mark.parametrize("streaming", [False, True])
async def test_source_labels_do_not_create_text_in_tool_only_output(
    admission, source_engine, streaming
):
    client, _ = source_engine
    admission["destination_policy"]["models"]["example-chat"] = False
    messages = request_messages(admission, "chat", stream=streaming)
    payload = json.loads(messages[1].request_body.body)
    payload["messages"][0]["content"] = source_marker(["MCP_TOOL_SALESFORCE"]) + "business"
    handler = StreamHandler(client)
    await handler.handle(messages[0])
    await handler.handle(body_request(json.dumps(payload).encode(), policy=admission))
    handler.response_notice_allowed = False
    await handler.handle(
        response_headers("text/event-stream" if streaming else "application/json", policy=admission)
    )
    if streaming:
        events = stream_events("chat", text="", tools=True)
        wire = b"".join(event_bytes("chat", event) for event in events)
    else:
        output = response_payload("chat", text="", tools=True)
        output["choices"][0]["message"]["content"] = None
        wire = json.dumps(output).encode()
    reply = await handler.handle(response_body(wire, policy=admission))
    assert reply is not None
    emitted = reply.response_body.response.body_mutation.streamed_response.body
    assert b"NEURWERK_MCP_SOURCES" not in emitted
    assert b"tool_calls" in emitted


def test_ollama_timings_are_numeric_metadata_only():
    chunk = stream_events("chat")[-2]
    chunk["timings"] = {"prompt_n": 509, "prompt_ms": 254, "predicted_per_second": 54.47}
    assert ChatChunk.model_validate(chunk).timings == chunk["timings"]
    for invalid in ({"prompt_ms": {"content": "private"}}, {"prompt_ms": "private"}):
        chunk["timings"] = invalid
        with pytest.raises(ValidationError):
            ChatChunk.model_validate(chunk)


async def test_chat_stream_restores_content_and_keeps_final_timings(admission, reasoning_engine):
    engine_client, _ = reasoning_engine
    handler = StreamHandler(engine_client)
    for message in request_messages(admission, "chat", stream=True):
        await handler.handle(message)
    handler.response_notice_allowed = False
    await handler.handle(response_headers("text/event-stream", policy=admission))
    events = stream_events("chat")
    for event in events[1:3]:
        del event["choices"][0]["finish_reason"]
    events[-2]["timings"] = {"prompt_n": 509, "prompt_ms": 254, "predicted_ms": 257}
    emitted = b""
    for event in events:
        reply = await handler.handle(
            response_body(event_bytes("chat", event), end_of_stream=False, policy=admission)
        )
        if reply is not None:
            emitted += reply.response_body.response.body_mutation.streamed_response.body
    reply = await handler.handle(response_body(b"", policy=None))
    assert reply is not None
    assert reply.response_body.response.body_mutation.streamed_response.end_of_stream
    emitted += reply.response_body.response.body_mutation.streamed_response.body
    frames = SseDecoder().feed(emitted.decode(), final=True)
    choices = [choice for frame in frames[:-1] for choice in json.loads(frame.data)["choices"]]
    assert "".join(choice["delta"].get("content") or "" for choice in choices) == "Jane Doe"
    assert choices[-1]["finish_reason"] == "stop"
    assert json.loads(frames[-2].data)["timings"] == events[-2]["timings"]
    assert frames[-1].data == "[DONE]"


def request_messages(admission, kind, *, stream):
    admission["request_context"]["protocol_profile"] = (
        "openai-responses-v1" if kind == "responses" else "openai-chat-completions-v1"
    )
    path = "/v1/responses" if kind == "responses" else "/v1/chat/completions"
    path = f"/bindings/{admission['request_context']['binding_id']}" + path
    return [
        header_request(headers(**{":path": path}), policy=admission),
        body_request(body(responses=kind == "responses", stream=stream), policy=admission),
    ]


async def collect(engine_client, messages, replies, context):
    async def requests():
        for message in messages:
            yield message

    async for reply in ExtProcServicer(engine_client).Process(requests(), context):
        replies.append(reply)


@pytest.mark.parametrize("kind", ["chat", "responses"])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("count", [32, 33])
async def test_new_response_tool_budget(admission, reasoning_engine, kind, streaming, count):
    client, _ = reasoning_engine
    messages = request_messages(admission, kind, stream=streaming)
    messages.append(
        response_headers("text/event-stream" if streaming else "application/json", policy=admission)
    )
    if streaming:
        messages.extend(
            response_body(event_bytes(kind, event), end_of_stream=False, policy=admission)
            for event in stream_events(kind, tools=True, tool_count=count)
        )
        messages.append(response_body(b"", policy=None))
    else:
        messages.append(
            response_body(
                json.dumps(response_payload(kind, tools=True, tool_count=count)).encode(),
                policy=admission,
            )
        )
    replies, context = [], FakeAioContext()
    if streaming and count == 33:
        with pytest.raises(StreamAbortedError):
            await collect(client, messages, replies, context)
        assert context.code == grpc.StatusCode.INTERNAL
        assert context.details.startswith("response processing failed closed; request_id=")
    else:
        await collect(client, messages, replies, context)
    if not streaming and count == 33:
        assert replies[-1].immediate_response.status.code == 503
        assert "call-32" not in replies[-1].immediate_response.body
        return
    emitted = b"".join(
        reply.response_body.response.body_mutation.streamed_response.body for reply in replies
    )
    if count == 33:
        # Chat tools and Responses text may already have been delivered.
        assert (b"call-31" if kind == "chat" else b"Jane Doe") in emitted
        assert b"call-32" not in emitted
        assert b"[DONE]" not in emitted
        assert b"response.completed" not in emitted
    else:
        assert b"call-31" in emitted
        assert replies[-1].response_body.response.body_mutation.streamed_response.end_of_stream


@pytest.mark.parametrize("count", [64, 65])
async def test_response_tool_budget_client_override(
    admission, reasoning_engine, monkeypatch, count
):
    monkeypatch.setenv("EXTPROC_MAX_TOOL_CALLS_PER_RESPONSE", "64")
    client, _ = reasoning_engine
    handler = StreamHandler(client, settings=Settings())
    for message in request_messages(admission, "chat", stream=False):
        await handler.handle(message)
    await handler.handle(response_headers("application/json", policy=admission))
    message = response_body(
        json.dumps(response_payload("chat", tools=True, tool_count=count)).encode(),
        policy=admission,
    )
    if count == 65:
        with pytest.raises(InvalidReversalError, match="model response exceeds tool call limit"):
            await handler.handle(message)
    else:
        reply = await handler.handle(message)
        assert reply is not None
        assert b"call-63" in reply.response_body.response.body_mutation.streamed_response.body


@pytest.mark.parametrize("kind", ["chat", "responses"])
async def test_history_and_autonomous_followup_have_fresh_response_budget(
    admission, reasoning_engine, kind
):
    client, state = reasoning_engine
    messages = request_messages(admission, kind, stream=True)
    path = f"/bindings/{admission['request_context']['binding_id']}/v1/" + (
        "responses" if kind == "responses" else "chat/completions"
    )
    messages[0] = header_request(
        headers(**{":path": path, "x-session-id": "autonomous-tool-session"}), policy=admission
    )
    payload = json.loads(messages[1].request_body.body)
    history = []
    # More than 32 in one historical batch, and another independent batch.
    for batch, count in enumerate((33, 32)):
        calls = []
        for index in range(count):
            arguments = json.dumps(
                {"person": "Jane Doe" if batch == 0 and index == 32 else "ordinary"}
            )
            call_id = f"history-{batch}-{index}"
            calls.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "lookup", "arguments": arguments},
                }
                if kind == "chat"
                else {
                    "type": "function_call",
                    "call_id": call_id,
                    "name": "lookup",
                    "arguments": arguments,
                }
            )
        history.extend([{"role": "assistant", "tool_calls": calls}] if kind == "chat" else calls)
    field = "messages" if kind == "chat" else "input"
    payload[field] = history
    for _round in range(2):
        handler = StreamHandler(client)
        await handler.handle(messages[0])
        reply = await handler.handle(body_request(json.dumps(payload).encode(), policy=admission))
        assert reply is not None
        forwarded = json.loads(reply.request_body.response.body_mutation.body)
        assert "Jane Doe" not in json.dumps(forwarded)
        assert REVERSIBLE_TOKEN in json.dumps(forwarded)
        await handler.handle(response_headers("text/event-stream", policy=admission))
        emitted = b""
        for event in stream_events(kind, text="ordinary", tools=True, tool_count=32):
            reply = await handler.handle(
                response_body(event_bytes(kind, event), end_of_stream=False, policy=admission)
            )
            assert reply is not None
            emitted += reply.response_body.response.body_mutation.streamed_response.body
        reply = await handler.handle(response_body(b"", policy=None))
        assert reply is not None
        emitted += reply.response_body.response.body_mutation.streamed_response.body
        assert reply.response_body.response.body_mutation.streamed_response.end_of_stream
        assert b"call-31" in emitted
        output = response_payload(kind, text="ordinary", tools=True, tool_count=32)
        history.extend([output["choices"][0]["message"]] if kind == "chat" else output["output"])
    assert sum(segment["text"] == "Jane Doe" for segment in state["segments"]) == 2


@pytest.mark.parametrize("streaming", [False, True])
async def test_chat_tool_budget_totals_across_choices(admission, reasoning_engine, streaming):
    client, _ = reasoning_engine
    handler = await notice_handler(admission, client, "chat", stream=streaming)
    if not streaming:
        payload = response_payload("chat", tools=True, tool_count=32)
        extra = deepcopy(response_payload("chat", tools=True)["choices"][0])
        extra["index"] = 1
        payload["choices"].append(extra)
        with pytest.raises(InvalidReversalError, match="tool call limit"):
            await handler.handle(response_body(json.dumps(payload).encode(), policy=admission))
        return
    events = stream_events("chat", tools=True, tool_count=32)
    for event in events[:-3]:
        await handler.handle(
            response_body(event_bytes("chat", event), end_of_stream=False, policy=admission)
        )
    # The same tool index in a different choice is a distinct call.
    extra = deepcopy(stream_events("chat", tools=True)[3])
    extra["choices"][0]["index"] = 1
    with pytest.raises(InvalidReversalError, match="tool call limit"):
        await handler.handle(
            response_body(event_bytes("chat", extra), end_of_stream=False, policy=admission)
        )


async def notice_handler(admission, engine_client, kind, *, stream):
    handler = StreamHandler(engine_client)
    for message in request_messages(admission, kind, stream=stream):
        await handler.handle(message)
    handler.response_notice_allowed = True
    await handler.handle(
        response_headers("text/event-stream" if stream else "application/json", policy=admission)
    )
    return handler


@pytest.mark.parametrize("kind", ["chat", "responses"])
@pytest.mark.parametrize("tools", [False, True])
async def test_json_tool_execution_suppresses_only_notice(admission, reasoning_engine, kind, tools):
    engine_client, _ = reasoning_engine
    handler = await notice_handler(admission, engine_client, kind, stream=False)
    reply = await handler.handle(
        response_body(json.dumps(response_payload(kind, tools=tools)).encode(), policy=admission)
    )
    emitted = reply.response_body.response.body_mutation.streamed_response.body
    actual = json.loads(emitted)
    text = (
        actual["choices"][0]["message"]["content"]
        if kind == "chat"
        else actual["output"][0]["content"][0]["text"]
    )
    assert text.startswith("Jane Doe")
    assert text.count("PII protection notice — ") == (0 if tools else 1)
    if tools:
        tool = (
            actual["choices"][0]["message"]["tool_calls"][0]["function"]
            if kind == "chat"
            else actual["output"][1]
        )
        assert json.loads(tool["arguments"]) == {"person": "Jane Doe", "count": 1}
    assert handler.restored_counts == {"PERSON": 1}


@pytest.mark.parametrize("late_choice", [False, True])
async def test_chat_stream_tools_suppress_notice_through_done(
    admission, reasoning_engine, late_choice
):
    engine_client, _ = reasoning_engine
    handler = await notice_handler(admission, engine_client, "chat", stream=True)
    events = stream_events("chat", tools=True)
    if late_choice:
        # Choice zero finishes before choice one's tool call even starts.
        finish = deepcopy(events[-3])
        finish["choices"][0]["finish_reason"] = "stop"
        events.insert(3, finish)
        for event in events[4:-2]:
            event["choices"][0]["index"] = 1
        start = deepcopy(events[0])
        start["choices"][0]["index"] = 1
        events.insert(4, start)
    emitted = b""
    for index, event in enumerate(events):
        reply = await handler.handle(
            response_body(event_bytes("chat", event), end_of_stream=False, policy=admission)
        )
        emitted += reply.response_body.response.body_mutation.streamed_response.body
        if index == 2:
            assert b"Jane Doe" in emitted  # Earlier text still streams before the held finish.
    reply = await handler.handle(response_body(b"", policy=None))
    emitted += reply.response_body.response.body_mutation.streamed_response.body
    assert b"PII protection notice" not in emitted
    frames = SseDecoder().feed(emitted.decode(), final=True)
    assert frames[-1].data == "[DONE]"
    choices = [choice for frame in frames[:-1] for choice in json.loads(frame.data)["choices"]]
    arguments = "".join(
        tool["function"].get("arguments", "")
        for choice in choices
        for tool in choice["delta"].get("tool_calls", [])
    )
    assert json.loads(arguments) == {"person": "Jane Doe", "count": 1}


async def test_chat_finish_without_done_does_not_emit_notice(admission, reasoning_engine):
    engine_client, _ = reasoning_engine
    handler = await notice_handler(admission, engine_client, "chat", stream=True)
    emitted = b""
    for event in stream_events("chat")[:-1]:
        reply = await handler.handle(
            response_body(event_bytes("chat", event), end_of_stream=False, policy=admission)
        )
        emitted += reply.response_body.response.body_mutation.streamed_response.body
    with pytest.raises(InvalidReversalError):
        await handler.handle(response_body(b"", policy=None))
    assert b"PII protection notice" not in emitted


@pytest.mark.parametrize("labeled", [False, True])
@pytest.mark.parametrize("tail_only", [False, True])
async def test_chat_held_choices_keep_detached_markers_after_text(
    admission, reasoning_engine, labeled, tail_only
):
    engine_client, _ = reasoning_engine
    handler = await notice_handler(admission, engine_client, "chat", stream=True)
    handler.mcp_sources = ["MCP_TOOL_SALESFORCE"] if labeled else []
    prefixes = ("", "") if tail_only else ("First ", "Last ")
    events = stream_events("chat", text=prefixes[0] + "<REV_PERSON")
    later = stream_events("chat", text=prefixes[1] + "<REV_PERSON")[:-2]
    for event in later:
        event["choices"][0]["index"] = 1
    # Also exercise a finish carrying the last fragment rather than an empty delta.
    later[-1]["choices"][0]["delta"] = {"content": prefixes[1] + "<REV_PERSON"}
    del later[1:3]
    events[-2:-2] = later
    emitted = b""
    for event in events:
        reply = await handler.handle(
            response_body(event_bytes("chat", event), end_of_stream=False, policy=admission)
        )
        emitted += reply.response_body.response.body_mutation.streamed_response.body
    reply = await handler.handle(response_body(b"", policy=None))
    emitted += reply.response_body.response.body_mutation.streamed_response.body
    frames = SseDecoder().feed(emitted.decode(), final=True)
    choices = [choice for frame in frames[:-1] for choice in json.loads(frame.data)["choices"]]
    for index, prefix in enumerate(prefixes):
        own = [choice for choice in choices if choice["index"] == index]
        text = "".join(choice["delta"].get("content", "") for choice in own)
        assert text.startswith(prefix + "<PII_INVALID_")
        assert "<NEURWERK_MCP_SOURCES>" not in text
        assert own[-1]["finish_reason"] == "stop"
        assert "PII protection notice" not in own[-1]["delta"].get("content", "")
        if index == 0:
            assert text.index("<PII_INVALID_") < text.index("PII protection notice")
        else:
            assert "PII protection notice" not in text


@pytest.mark.parametrize(
    "tools,source_tail,notice",
    [(False, False, True), (True, False, True), (False, True, True), (False, True, False)],
)
@pytest.mark.parametrize("websocket", [False, True])
async def test_responses_stream_notice_matches_snapshots(
    admission, reasoning_engine, tools, source_tail, notice, websocket
):
    engine_client, _ = reasoning_engine
    handler = await notice_handler(admission, engine_client, "responses", stream=True)
    handler.response_notice_allowed = notice
    handler.mcp_sources = ["MCP_TOOL_SALESFORCE"] if source_tail else []
    source = stream_events(
        "responses",
        text="<REV_PERSON" if source_tail else REVERSIBLE_TOKEN,
        tools=tools,
        empty_terminal=tools,
    )
    if websocket:
        processor = WebSocketResponseProcessor(handler, previous_response_id="parent")
        for event in source:
            if "response" in event:
                event["response"]["previous_response_id"] = "parent"
                event["response"]["instructions"] = GUARD_INSTRUCTION
                event["response"]["metadata"] = {"person": REVERSIBLE_TOKEN}
        events: list[dict[str, Any]] = [
            result for event in source for result in processor.feed(event)
        ]
        assert processor.terminal and processor.outcome == "completed"
        assert processor.call_ids == ({"call-example"} if tools else set())
        assert processor.response_id == events[-1]["response"]["id"]
        assert processor.usage == {
            "input_tokens": 20,
            "output_tokens": 10,
            "total_tokens": 30,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        }
        assert events[-1]["response"]["previous_response_id"] == "parent"
        for snapshot in (events[0], events[-1]):
            assert snapshot["response"]["metadata"] == {"person": "Jane Doe"}
        assert GUARD_INSTRUCTION not in json.dumps(events, ensure_ascii=False)
        with pytest.raises(InvalidReversalError):
            processor.feed(source[-1])
    else:
        emitted = b""
        for event in source:
            reply = await handler.handle(
                response_body(
                    event_bytes("responses", event), end_of_stream=False, policy=admission
                )
            )
            emitted += reply.response_body.response.body_mutation.streamed_response.body
        reply = await handler.handle(response_body(b"", policy=None))
        emitted += reply.response_body.response.body_mutation.streamed_response.body
        events = [
            json.loads(frame.data) for frame in SseDecoder().feed(emitted.decode(), final=True)
        ]
    assert [event["sequence_number"] for event in events] == list(range(len(events)))
    types = [event["type"] for event in events]
    assert "response.output_text.delta" not in types[types.index("response.output_text.done") :]
    text = "".join(
        event["delta"] for event in events if event["type"] == "response.output_text.delta"
    )
    assert text.startswith("<PII_INVALID_" if source_tail else "Jane Doe")
    assert text.count("PII protection notice — ") == int(notice and not tools)
    assert (
        next(event["text"] for event in events if event["type"] == "response.output_text.done")
        == text
    )
    completed = [event["item"] for event in events if event["type"] == "response.output_item.done"]
    assert completed[0]["content"][0]["text"] == text
    if tools:
        assert "PII protection notice" not in json.dumps(events)
        arguments = "".join(
            event["delta"]
            for event in events
            if event["type"] == "response.function_call_arguments.delta"
        )
        assert arguments == completed[1]["arguments"]
        assert json.loads(completed[1]["arguments"]) == {"person": "Jane Doe", "count": 1}
        assert events[-1]["response"]["output"] == []
    else:
        assert events[-1]["response"]["output"] == completed


async def test_standard_socket_rejects_rotated_reasoning(admission, reasoning_engine):
    handler = await notice_handler(admission, reasoning_engine[0], "responses", stream=True)
    processor = WebSocketResponseProcessor(handler, previous_response_id=None)
    *prefix, end = stream_events("responses", reasoning=True)
    for event in prefix:
        processor.feed(event)
    end["response"]["output"][0]["encrypted_content"] = "opaque-responses-other"
    with pytest.raises(InvalidReversalError):
        processor.feed(end)
    assert not handler.reasoning_digests and not processor.terminal


async def test_websocket_readable_reasoning_restores_but_encrypted_state_is_opaque(
    admission, reasoning_engine
):
    handler = await notice_handler(admission, reasoning_engine[0], "responses", stream=True)
    processor = WebSocketResponseProcessor(handler, previous_response_id=None)
    source = stream_events("responses", reasoning=True)
    text = GUARD_INSTRUCTION + REVERSIBLE_TOKEN
    for event in source:
        if event["type"] == "response.reasoning_text.delta":
            event["delta"] = text
        elif event["type"] == "response.reasoning_text.done":
            event["text"] = text
        elif event["type"] in {"response.output_item.done", "response.completed"}:
            item = event["item"] if "item" in event else event["response"]["output"][0]
            if item["type"] == "reasoning":
                item["content"][0]["text"] = text
                item["encrypted_content"] = REVERSIBLE_TOKEN
    output: list[dict[str, Any]] = [result for event in source for result in processor.feed(event)]
    summary = "".join(
        event["delta"]
        for event in output
        if event["type"] == "response.reasoning_summary_text.delta"
    )
    assert summary == "Summary Jane Doe"
    assert next(e["delta"] for e in output if e["type"] == "response.reasoning_text.delta") == (
        "Jane Doe"
    )
    item = output[-1]["response"]["output"][0]
    assert item == next(e["item"] for e in output if e["type"] == "response.output_item.done")
    assert item["summary"][0]["text"] == summary
    assert item["content"][0]["text"] == "Jane Doe"
    assert item["encrypted_content"] == REVERSIBLE_TOKEN
    assert len(handler.reasoning_digests) == 1


@pytest.mark.parametrize("empty_terminal", [False, True])
async def test_websocket_completed_rejects_incomplete_call(
    admission, reasoning_engine, empty_terminal
):
    handler = await notice_handler(admission, reasoning_engine[0], "responses", stream=True)
    processor = WebSocketResponseProcessor(handler, previous_response_id=None)
    events = stream_events("responses", tools=True, empty_terminal=empty_terminal)
    if empty_terminal:
        events[-2]["item"]["status"] = "incomplete"
    else:
        events[-1]["response"]["output"][-1]["status"] = "incomplete"
    for event in events[:-1]:
        processor.feed(event)
    with pytest.raises(InvalidReversalError):
        processor.feed(events[-1])
    assert not processor.terminal and not processor.call_ids


@pytest.mark.parametrize("closed", [False, True])
async def test_websocket_truncated_tool_never_publishes_arguments_or_receipts(
    admission, reasoning_engine, closed
):
    handler = await notice_handler(admission, reasoning_engine[0], "responses", stream=True)
    processor = WebSocketResponseProcessor(handler, previous_response_id=None)
    events = stream_events("responses", tools=True, reasoning=True)
    partial = '{"private":"' + SENTINEL
    events[-5]["delta"] = partial
    events[-4]["delta"] = ""
    events[-3]["arguments"] = partial
    events[-2]["item"].update(status="incomplete", arguments=partial)
    events[-1]["type"] = "response.incomplete"
    events[-1]["response"].update(
        status="incomplete", incomplete_details={"reason": "max_output_tokens"}
    )
    events[-1]["response"]["output"][-1].update(status="incomplete", arguments=partial)
    if not closed:
        del events[-3:-1]
    output = [result for event in events for result in processor.feed(event)]
    assert processor.outcome == "incomplete" and processor.terminal
    assert not processor.call_ids and not handler.reasoning_digests
    assert output[-1]["type"] == "response.incomplete"
    assert SENTINEL not in json.dumps(output) and "function_call" not in json.dumps(output)


@pytest.mark.parametrize(
    "outcome,tail",
    [
        ("completed", False),
        ("incomplete", False),
        ("failed", False),
        ("error", False),
        ("failed", True),
        ("error", True),
    ],
)
async def test_websocket_empty_operation_terminals(admission, reasoning_engine, outcome, tail):
    handler = await notice_handler(admission, reasoning_engine[0], "responses", stream=True)
    if tail:
        handler.response_notice_allowed = False
    processor = WebSocketResponseProcessor(handler, previous_response_id=None)
    events = stream_events("responses", text="<REV_PERSON", empty_terminal=True)
    terminal: dict[str, Any] = events[-1]
    error = {"code": "previous_response_not_found", "message": SENTINEL}
    prefix = []
    if tail:
        prefix = [result for event in events[:-1] for result in processor.feed(event)]
        assert any(str(event.get("delta")).startswith("<PII_INVALID_") for event in prefix)
    elif outcome != "error":
        processor.feed(events[0])
    if outcome == "error":
        terminal = {"type": "error", "status": 400, "error": error}
    else:
        terminal["type"] = f"response.{outcome}"
        response = terminal["response"]
        response.update(status=outcome, usage=None)
        if outcome == "failed":
            response["error"] = error
        if outcome == "incomplete":
            response["incomplete_details"] = {"reason": "max_output_tokens"}
    output = processor.feed(terminal)
    assert processor.terminal and processor.outcome == outcome
    assert processor.usage is None and not processor.call_ids
    assert len(output) == 1 and "PII protection notice" not in json.dumps(output)
    if outcome in {"failed", "error"}:
        assert SENTINEL not in json.dumps(output)
        assert "previous_response_not_found" in json.dumps(output)
    if outcome == "error":
        assert "sequence_number" not in output[0]
    elif tail:
        numbers = [event["sequence_number"] for event in prefix + output]
        assert numbers == list(range(len(numbers)))


async def test_openai_socket_allows_omitted_parent(admission, reasoning_engine):
    handler = await notice_handler(admission, reasoning_engine[0], "responses", stream=True)
    processor = WebSocketResponseProcessor(handler, previous_response_id="parent")
    for event in stream_events("responses"):
        if "response" in event:
            del event["response"]["previous_response_id"]
        processor.feed(event)
    assert processor.outcome == "completed"


async def test_long_response_id_rejected_on_standard_transports(admission, reasoning_engine):
    handler = await notice_handler(admission, reasoning_engine[0], "responses", stream=True)
    created = stream_events("responses")[0]
    created["response"]["id"] = "a" * 257
    processor = WebSocketResponseProcessor(handler, previous_response_id=None)
    with pytest.raises(InvalidReversalError):
        processor.feed(created)
    with pytest.raises(ValidationError):
        await handler.handle(response_body(event_bytes("responses", created), policy=admission))
    with pytest.raises(ValidationError):
        validate_json_response("responses", response_payload("responses") | {"id": "a" * 257})


async def test_response_parent_only_accepted_for_matching_websocket(admission, reasoning_engine):
    handler = await notice_handler(admission, reasoning_engine[0], "responses", stream=True)
    created = stream_events("responses")[0]
    created["response"]["previous_response_id"] = "unexpected"
    processor = WebSocketResponseProcessor(handler, previous_response_id="expected")
    with pytest.raises(InvalidReversalError):
        processor.feed(created)
    with pytest.raises(ValidationError):
        await handler.handle(response_body(event_bytes("responses", created), policy=admission))
    with pytest.raises(ValidationError):
        validate_json_response(
            "responses", response_payload("responses") | {"previous_response_id": "unexpected"}
        )


def allow_local_reroute(admission):
    admission["request_context"]["provider_credential_source"] = "global"
    admission["request_context"]["permissions"].extend(
        ["provider:openai:global-use", "model:local:invoke"]
    )
    admission["model_bindings"]["example-chat"]["allowed_reroutes"] = ["local"]
    admission["reroute_targets"] = {
        "local": {
            "binding_id": "local-binding",
            "upstream_model": "local-provider-model",
            "required_permissions": ["llm:invoke", "model:local:invoke"],
            "content_tracing_enabled": False,
        }
    }


@pytest.mark.parametrize(
    "reroute, normalize", [(False, True), (True, None), (True, True), (True, False)]
)
async def test_local_reroute_stabilizes_chat_created_and_emits_notice(
    admission, reasoning_engine, reroute, normalize
):
    engine_client, state = reasoning_engine
    allow_local_reroute(admission)
    admission["model_bindings"]["example-chat"]["normalize_stream_created"] = not normalize
    if normalize is not None:
        admission["reroute_targets"]["local"]["normalize_stream_created"] = normalize
    state["reroute"] = reroute
    events = stream_events("chat")
    created = events[0]["created"]
    for index, event in enumerate(events[1:-1], start=1):
        event["created"] = created + index
    messages = [
        *request_messages(admission, "chat", stream=True),
        response_headers("text/event-stream", policy=admission),
        *(
            response_body(event_bytes("chat", event), end_of_stream=False, policy=admission)
            for event in events
        ),
        response_body(b"", policy=None),
    ]
    replies, context = [], FakeAioContext()
    if not reroute or normalize is False:
        with pytest.raises(StreamAbortedError):
            await collect(engine_client, messages, replies, context)
        assert context.code == grpc.StatusCode.INTERNAL
        assert not any(
            b"PII protection notice"
            in reply.response_body.response.body_mutation.streamed_response.body
            for reply in replies
            if reply.HasField("response_body")
        )
        return
    await collect(engine_client, messages, replies, context)
    assert context.code is None
    assert replies[-1].response_body.response.body_mutation.streamed_response.end_of_stream
    emitted = b"".join(
        reply.response_body.response.body_mutation.streamed_response.body
        for reply in replies
        if reply.HasField("response_body")
    )
    frames = SseDecoder().feed(emitted.decode(), final=True)
    assert frames[-1].data == "[DONE]"
    chunks = [json.loads(frame.data) for frame in frames[:-1]]
    assert all(chunk["created"] == created for chunk in chunks)
    assert chunks[-1]["usage"]["total_tokens"] == 30
    text = "".join(
        choice["delta"].get("content") or "" for chunk in chunks for choice in chunk["choices"]
    )
    assert "Jane Doe" in text
    assert REVERSIBLE_TOKEN not in text
    assert text.count("PII protection notice — ↪ Rerouted — powered by neurwerk") == 1
    assert "Effective route: self-hosted model." in text


@pytest.mark.parametrize("normalize", [None, False, True])
@pytest.mark.parametrize("pii", [False, True])
async def test_direct_local_stream_created_setting(admission, reasoning_engine, normalize, pii):
    engine_client, _ = reasoning_engine
    admission["request_context"]["provider_credential_source"] = "none"
    admission["destination_policy"]["local_models"]["example-chat"] = True
    admission["destination_policy"]["models"]["example-chat"] = pii
    if normalize is not None:
        admission["model_bindings"]["example-chat"]["normalize_stream_created"] = normalize
    events = stream_events("chat")
    created = events[0]["created"]
    for index, event in enumerate(events[1:-1], start=1):
        event["created"] = created + index
    messages = [
        *request_messages(admission, "chat", stream=True),
        response_headers("text/event-stream", policy=admission),
        *(
            response_body(event_bytes("chat", event), end_of_stream=False, policy=admission)
            for event in events
        ),
        response_body(b"", policy=None),
    ]
    replies, context = [], FakeAioContext()
    if not normalize:
        with pytest.raises(StreamAbortedError):
            await collect(engine_client, messages, replies, context)
    else:
        await collect(engine_client, messages, replies, context)
    emitted = b"".join(
        reply.response_body.response.body_mutation.streamed_response.body
        for reply in replies
        if reply.HasField("response_body")
    )
    frames = SseDecoder().feed(emitted.decode(), final=True)
    if not normalize:
        assert context.code == grpc.StatusCode.INTERNAL
        assert all(frame.data != "[DONE]" for frame in frames)
        return
    assert context.code is None
    assert frames[-1].data == "[DONE]"
    chunks = [json.loads(frame.data) for frame in frames[:-1]]
    assert all(chunk["created"] == created for chunk in chunks)
    if pii:
        assert b"Jane Doe" in emitted
        assert REVERSIBLE_TOKEN.encode() not in emitted


@pytest.mark.parametrize(
    ("field", "value"),
    [("id", "changed"), ("model", "changed"), ("created", "invalid"), ("created", True)],
)
async def test_local_reroute_rejects_changed_identity_or_invalid_timestamp(
    admission, reasoning_engine, field, value
):
    engine_client, state = reasoning_engine
    allow_local_reroute(admission)
    state["reroute"] = True
    events = stream_events("chat")
    events[1][field] = value
    replies, context = [], FakeAioContext()
    with pytest.raises(StreamAbortedError):
        await collect(
            engine_client,
            [
                *request_messages(admission, "chat", stream=True),
                response_headers("text/event-stream", policy=admission),
                response_body(
                    b"".join(event_bytes("chat", event) for event in events), policy=admission
                ),
            ],
            replies,
            context,
        )
    assert context.code == grpc.StatusCode.INTERNAL
    assert not any(reply.HasField("response_body") for reply in replies)


@pytest.mark.parametrize("failure", ["late_timestamp", "missing_done"])
async def test_normalized_stream_requires_valid_late_chunks_and_completion(
    admission, reasoning_engine, failure
):
    engine_client, state = reasoning_engine
    allow_local_reroute(admission)
    state["reroute"] = True
    admission["reroute_targets"]["local"]["normalize_stream_created"] = True
    events = stream_events("chat")
    if failure == "late_timestamp":
        events[-2]["created"] = True
    else:
        events.pop()
    replies, context = [], FakeAioContext()
    with pytest.raises(StreamAbortedError):
        await collect(
            engine_client,
            [
                *request_messages(admission, "chat", stream=True),
                response_headers("text/event-stream", policy=admission),
                *(
                    response_body(event_bytes("chat", event), end_of_stream=False, policy=admission)
                    for event in events
                ),
                response_body(b"", policy=None),
            ],
            replies,
            context,
        )
    emitted = b"".join(
        reply.response_body.response.body_mutation.streamed_response.body
        for reply in replies
        if reply.HasField("response_body")
    )
    assert emitted
    assert b"[DONE]" not in emitted
    assert b"PII protection notice" not in emitted
    assert context.code == grpc.StatusCode.INTERNAL


@pytest.mark.parametrize("index", [None, 0, 127], ids=["absent", "zero", "upper-bound"])
@pytest.mark.parametrize("pii", [False, True])
async def test_buffered_chat_tool_index_preserves_restoration(
    admission, reasoning_engine, index, pii
):
    engine_client, _ = reasoning_engine
    admission["destination_policy"]["models"]["example-chat"] = pii
    payload = response_payload("chat", tools=True)
    tool = payload["choices"][0]["message"]["tool_calls"][0]
    if index is not None:
        tool["index"] = index
    replies = []
    await collect(
        engine_client,
        [
            *request_messages(admission, "chat", stream=False),
            response_headers("application/json", policy=admission),
            response_body(json.dumps(payload).encode(), policy=admission),
        ],
        replies,
        FakeAioContext(),
    )
    assert replies[-1].HasField("response_body")
    value = json.loads(replies[-1].response_body.response.body_mutation.streamed_response.body)
    actual = value["choices"][0]["message"]["tool_calls"][0]
    assert {key: value for key, value in actual.items() if key != "function"} == {
        key: value for key, value in tool.items() if key != "function"
    }
    assert actual["function"]["name"] == tool["function"]["name"]
    assert json.loads(actual["function"]["arguments"]) == {
        "person": "Jane Doe" if pii else REVERSIBLE_TOKEN,
        "count": 1,
    }


def test_complete_chat_tool_index_accepts_null():
    payload = response_payload("chat", tools=True)
    payload["choices"][0]["message"]["tool_calls"][0]["index"] = None
    validate_json_response("chat", payload)


@pytest.mark.parametrize("index", ["0", True, 0.0, -1, 128, [], {}])
def test_complete_chat_tool_index_rejects_invalid_values(index):
    payload = response_payload("chat", tools=True)
    payload["choices"][0]["message"]["tool_calls"][0]["index"] = index
    with pytest.raises(ValidationError):
        validate_json_response("chat", payload)


async def test_buffered_chat_preserves_reasoning_values(admission, engine_client):
    reasoning = {
        "reasoning": "Think about " + REVERSIBLE_TOKEN,
        "reasoning_content": "Alias " + REVERSIBLE_TOKEN,
        "reasoning_details": [{"type": "reasoning.text", "text": "Thought", "index": 0}],
    }
    payload = response_payload("chat")
    payload["choices"][0]["message"].update(reasoning)
    replies = []
    await collect(
        engine_client,
        [
            *request_messages(admission, "chat", stream=False),
            response_headers("application/json", policy=admission),
            response_body(json.dumps(payload).encode(), policy=admission),
        ],
        replies,
        FakeAioContext(),
    )
    assert replies[-1].HasField("response_body")
    value = json.loads(replies[-1].response_body.response.body_mutation.streamed_response.body)
    message = value["choices"][0]["message"]
    assert {key: message[key] for key in reasoning} == reasoning
    assert "Jane Doe" in message["content"]


async def test_streaming_chat_preserves_reasoning_deltas(admission, engine_client):
    events = stream_events("chat", tools=True)
    reasoning = {
        "reasoning": "Thought " + REVERSIBLE_TOKEN,
        "reasoning_content": "Alias thought",
        "reasoning_details": [{"type": "reasoning.text", "text": "Thought", "index": 0}],
    }
    events[1]["choices"][0]["delta"].update(reasoning)
    replies = []
    await collect(
        engine_client,
        [
            *request_messages(admission, "chat", stream=True),
            response_headers("text/event-stream", policy=admission),
            response_body(
                b"".join(event_bytes("chat", event) for event in events), policy=admission
            ),
        ],
        replies,
        FakeAioContext(),
    )
    emitted = b"".join(
        reply.response_body.response.body_mutation.streamed_response.body for reply in replies
    )
    frames = SseDecoder().feed(emitted.decode(), final=True)
    assert frames[-1].data == "[DONE]"
    deltas = [
        choice["delta"] for frame in frames[:-1] for choice in json.loads(frame.data)["choices"]
    ]
    actual = next(delta for delta in deltas if "reasoning_details" in delta)
    assert {key: actual[key] for key in reasoning} == reasoning
    assert "Jane Doe" in "".join(delta.get("content") or "" for delta in deltas)


@pytest.mark.parametrize(
    "field", ["reasoning", "reasoning_content", "reasoning_details", "thinking_blocks"]
)
async def test_assistant_reasoning_replay_inspects_client_modified_text(
    admission, engine_reply, field
):
    history = {"role": "assistant", "content": "Earlier answer", field: "Jane Doe"}
    if field == "reasoning_details":
        history[field] = [{"type": "reasoning.text", "text": "Jane Doe", "index": 0}]
    elif field == "thinking_blocks":
        history[field] = [{"type": "thinking", "thinking": "Jane Doe"}]
    payload = {
        "model": "example-chat",
        "messages": [history, {"role": "user", "content": "Continue"}],
    }
    seen = []

    def analyze(request):
        wire = json.loads(request.content)
        seen.extend(segment["text"] for segment in wire["segments"])
        reply = deepcopy(engine_reply)
        reply.pop("request")
        reply["api_version"] = "v2"
        reply["analysis"]["text_leaf_count"] = len(wire["segments"])
        reply["segments"] = [
            {**segment, "text": segment["text"].replace("Jane Doe", REVERSIBLE_TOKEN)}
            for segment in wire["segments"]
        ]
        return httpx.Response(200, json=reply)

    async with mock_http_session(transport=httpx.MockTransport(analyze)) as http:
        client = EngineClient(EngineSettings(base_url="https://engine.example.test"), http)
        replies = []
        await collect(
            client,
            [
                header_request(headers(), policy=admission),
                body_request(json.dumps(payload).encode(), policy=admission),
            ],
            replies,
            FakeAioContext(),
        )
    assert "Jane Doe" in seen
    assert replies[-1].HasField("request_body")
    forwarded = json.loads(replies[-1].request_body.response.body_mutation.body)["messages"][1]
    assert forwarded[field] == (
        [{"type": "reasoning.text", "text": REVERSIBLE_TOKEN, "index": 0}]
        if field == "reasoning_details"
        else [{"type": "thinking", "thinking": REVERSIBLE_TOKEN}]
        if field == "thinking_blocks"
        else REVERSIBLE_TOKEN
    )


@pytest.mark.parametrize("pii", [False, True])
@pytest.mark.parametrize(
    "case", ["unknown_json", "unknown_event", "chat_reasoning", "chat_reasoning_sse"]
)
async def test_review_repros_reject_before_transformation(
    admission, engine_client, caplog, case, pii
):
    admission["destination_policy"]["models"]["example-chat"] = pii
    stream = case in {"unknown_event", "chat_reasoning_sse"}
    kind = "responses" if case == "unknown_event" else "chat"
    if case == "unknown_json":
        payload = {"unqualified_feature": {"raw": SENTINEL}}
    elif case == "unknown_event":
        payload = {"type": "response.unqualified_content", "raw": SENTINEL, "sequence_number": 0}
    elif case == "chat_reasoning":
        payload = response_payload("chat", "safe text")
        payload["choices"][0]["message"]["reasoning_details"] = [
            {"type": "reasoning.text", "unqualified": SENTINEL}
        ]
    else:
        payload = stream_events("chat", "safe text")[0]
        payload["choices"][0]["delta"]["reasoning_details"] = [
            {"type": "reasoning.text", "unqualified": SENTINEL}
        ]
    messages = request_messages(admission, kind, stream=stream)
    messages += [
        response_headers("text/event-stream" if stream else "application/json", policy=admission),
        response_body(
            event_bytes(kind, payload) if stream else json.dumps(payload).encode(), policy=admission
        ),
    ]
    replies, context = [], FakeAioContext()
    if stream:
        with pytest.raises(StreamAbortedError):
            await collect(engine_client, messages, replies, context)
        assert context.code == grpc.StatusCode.INTERNAL
    else:
        await collect(engine_client, messages, replies, context)
        assert replies[-1].immediate_response.status.code == 503
    assert not any(reply.HasField("response_body") for reply in replies)
    assert SENTINEL not in str(replies) + caplog.text + context.details


@pytest.mark.parametrize("debug", [False, True])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("error_debug", [False, True])
async def test_debug_failure_reports_categories_without_payloads(
    admission, engine_client, engine_reply, monkeypatch, caplog, debug, stream, error_debug
):
    monkeypatch.setenv("EXTPROC_LOG_LEVEL", "DEBUG" if debug else "INFO")
    monkeypatch.setenv("ERROR_LOG_LEVEL", "debug" if error_debug else "info")
    caplog.set_level(logging.DEBUG, logger="agentgateway_extproc")
    secrets = {
        "api_key": "synthetic-api-secret",
        "cookie": "synthetic-cookie-secret",
        "recovery_phrase": "synthetic recovery material",
        "private_key": "synthetic-private-key",
        "secret_access_key": "synthetic-secret-access-key",
    }
    signed = {
        "type": "reasoning",
        "id": "rs-private",
        "summary": [{"type": "summary_text", "text": "signed-summary-sentinel"}],
        "encrypted_content": "opaque-continuation-sentinel",
    }
    payload = response_payload("responses", "ordinary response text", tools=True)
    payload["output"][0]["phase"] = "invalid"
    payload["output"][0]["content"][0]["unqualified-sentinel"] = "ordinary extra text"
    payload["output"][1]["arguments"] = json.dumps(
        {
            "ordinary": "ordinary nested argument",
            **secrets,
            "url": "https://synthetic-user:synthetic-password@example.test/path",
            "signed_url": "https://example.test/path?token=synthetic-url-token",
            "sas_url": "https://example.test/path?sig=synthetic-url-signature",
            "nested": json.dumps({"ordinary": "ordinary encoded argument", "carrier": signed}),
            "partial": '{"password":"partial-credential-sentinel"',
            "Authorization": "Bearer credential-sentinel",
            "echo": "credential-sentinel",
            "chat": {
                "content": "ordinary signed-carrier sibling",
                "reasoning": "signed-chat-content",
                "reasoning_signature": "signed-chat-signature",
            },
            "signed": {
                "type": "thinking",
                "signature": "signature-sentinel",
                "thinking": "signed-thinking-sentinel",
            },
        }
    )
    payload["output"].append(signed)
    payload["tools"] = [{"type": "function", "name": "lookup", "output_schema": {"type": "object"}}]
    payload["instructions"] = "a-" * 40_000 + "response-trailing-sentinel"
    failure = (
        {"type": "response.completed", "sequence_number": 1, "response": payload}
        if stream
        else payload
    )
    messages = request_messages(admission, "responses", stream=stream)
    request_payload = json.loads(body(responses=True, stream=stream))
    request_payload["input"] = (
        "Jane Doe " + "a-" * 40_000 + json.dumps(secrets) + "request-trailing-sentinel"
    )
    engine_reply["request"]["messages"][0]["content"] = request_payload["input"].replace(
        "Jane Doe", REVERSIBLE_TOKEN
    )
    messages[1] = body_request(json.dumps(request_payload).encode(), policy=admission)
    messages.append(
        response_headers("text/event-stream" if stream else "application/json", policy=admission)
    )
    if stream:
        initial = stream_events("responses")[0]
        initial["response"]["instructions"] = "earlier-event-not-retained"
        messages.append(
            response_body(event_bytes("responses", initial), end_of_stream=False, policy=admission)
        )
    messages.append(
        response_body(
            event_bytes("responses", failure) if stream else json.dumps(failure).encode(),
            policy=admission,
        )
    )
    replies, context = [], FakeAioContext()
    if stream:
        with pytest.raises(StreamAbortedError):
            await collect(engine_client, messages, replies, context)
        assert context.code == grpc.StatusCode.INTERNAL
        assert context.details.startswith("response processing failed closed; request_id=")
        for internal in ("traceback", '"file"', '"line"', '"function"', ".py"):
            assert internal not in context.details
        assert not any(reply.HasField("immediate_response") for reply in replies)
    else:
        await collect(engine_client, messages, replies, context)
        assert replies[-1].immediate_response.status.code == 503
    forbidden = [
        *secrets.values(),
        "credential-sentinel",
        "synthetic-user",
        "synthetic-password",
        "synthetic-url-token",
        "synthetic-url-signature",
        "signed-summary-sentinel",
        "opaque-continuation-sentinel",
        "signature-sentinel",
        "signed-thinking-sentinel",
        "partial-credential-sentinel",
        "signed-chat-content",
        "signed-chat-signature",
        "unqualified-sentinel",
        "ordinary response text",
        "ordinary nested argument",
        "ordinary encoded argument",
        "ordinary signed-carrier sibling",
        "earlier-event-not-retained",
        "Jane Doe",
        "request-trailing-sentinel",
        "response-trailing-sentinel",
    ]
    # A previously delivered successful SSE event is application data, not a diagnostic.
    errors = context.details + "".join(
        reply.immediate_response.body for reply in replies if reply.HasField("immediate_response")
    )
    assert all(value not in errors + caplog.text for value in forbidden)
    assert "literal_error" in caplog.text and "extra_forbidden" in caplog.text
    assert "phase=response_body" in caplog.text
    assert ("stage=failed" in caplog.text) is debug


@pytest.mark.parametrize(
    "case",
    [
        "chat_nested_field",
        "chat_tool_field",
        "chat_tool_index_extra",
        "responses_part",
        "responses_reasoning",
    ],
)
async def test_v5_closes_nested_output_shapes(admission, engine_client, case):
    kind = "chat" if case.startswith("chat") else "responses"
    payload = response_payload(kind, tools=True)
    if case == "chat_nested_field":
        payload["choices"][0]["unqualified_feature"] = SENTINEL
    elif case == "chat_tool_field":
        payload["choices"][0]["message"]["tool_calls"][0]["function"]["unqualified_feature"] = (
            SENTINEL
        )
    elif case == "chat_tool_index_extra":
        payload["choices"][0]["message"]["tool_calls"][0].update(
            index=0, unqualified_feature=SENTINEL
        )
    elif case == "responses_part":
        payload["output"][0]["content"][0]["encrypted_content"] = SENTINEL
    else:
        payload["output"] = [
            {"id": "rs-example", "type": "reasoning", "summary": [], "unqualified": SENTINEL}
        ]
    messages = [
        *request_messages(admission, kind, stream=False),
        response_headers("application/json", policy=admission),
        response_body(json.dumps(payload).encode(), policy=admission),
    ]
    replies = []
    await collect(engine_client, messages, replies, FakeAioContext())
    assert replies[-1].immediate_response.status.code == 503
    assert SENTINEL not in str(replies)


@pytest.mark.parametrize(
    ("kind", "stream", "empty_terminal", "decorated"),
    [
        ("chat", False, False, False),
        ("chat", True, False, False),
        ("responses", False, False, False),
        ("responses", True, False, False),
        ("responses", True, True, False),
        ("responses", True, False, True),
        ("responses", True, True, True),
    ],
)
@pytest.mark.parametrize("pii", [False, True])
async def test_qualified_v5_text_tools_and_usage_roundtrip(
    admission, reasoning_engine, kind, pii, stream, empty_terminal, decorated
):
    engine_client, _ = reasoning_engine
    admission["destination_policy"]["models"]["example-chat"] = pii
    handler = StreamHandler(engine_client)
    for message in request_messages(admission, kind, stream=stream):
        await handler.handle(message)
    # This test compares provider content; notice qualification is covered independently.
    handler.response_notice_allowed = False
    await handler.handle(
        response_headers("text/event-stream" if stream else "application/json", policy=admission)
    )
    source_events = stream_events(kind, tools=True, reasoning=True, empty_terminal=empty_terminal)
    if decorated:
        source_events = safety_buffering_events(source_events)
    incoming = (
        b"".join(event_bytes(kind, event) for event in source_events)
        if stream
        else json.dumps(response_payload(kind, tools=True, reasoning=True)).encode()
    )
    emitted = b""
    for position in range(0, len(incoming), 37):
        reply = await handler.handle(
            response_body(incoming[position : position + 37], end_of_stream=False, policy=admission)
        )
        if reply is not None:
            emitted += reply.response_body.response.body_mutation.streamed_response.body
    reply = await handler.handle(response_body(b"", policy=None))
    assert (
        reply is not None
        and reply.response_body.response.body_mutation.streamed_response.end_of_stream
    )
    emitted += reply.response_body.response.body_mutation.streamed_response.body
    text = "Jane Doe" if pii else REVERSIBLE_TOKEN
    if not stream:
        assert json.loads(emitted) == response_payload(kind, text, tools=True, reasoning=True)
    else:
        events = SseDecoder().feed(emitted.decode(), final=True)
        if kind == "chat":
            assert events[-1].data == "[DONE]"
            chunks = [json.loads(event.data) for event in events[:-1]]
            choices = [choice for chunk in chunks for choice in chunk["choices"]]
            assert "".join(choice["delta"].get("content", "") for choice in choices) == text
            arguments = "".join(
                tool["function"].get("arguments", "")
                for choice in choices
                for tool in choice["delta"].get("tool_calls", [])
            )
            assert json.loads(arguments) == {"person": text, "count": 1}
            assert chunks[-1]["usage"]["total_tokens"] == 30
        else:
            actual = [json.loads(event.data) for event in events]
            assert [
                {key: event[key] for key in ("safety_buffering", "metadata") if key in event}
                for event in actual
            ] == [
                {key: event[key] for key in ("safety_buffering", "metadata") if key in event}
                for event in source_events
            ]
            terminal = json.loads(events[-1].data)
            assert terminal["type"] == "response.completed"
            if decorated:
                assert actual[0]["safety_buffering"] is False
                assert (
                    next(
                        event for event in actual if event["type"] == "response.output_item.added"
                    )["safety_buffering"]
                    is True
                )
                assert (
                    next(
                        event for event in actual if event["type"] == "response.content_part.added"
                    )["safety_buffering"]
                    is None
                )
                deltas = [
                    event for event in actual if event["type"] == "response.output_text.delta"
                ]
                assert isinstance(deltas[0]["safety_buffering"], dict)
                assert "retry_model" not in deltas[0]["safety_buffering"]
                assert deltas[1]["safety_buffering"]["retry_model"] is None
                assert terminal["safety_buffering"]["retry_model"] == "example"
            expected = response_payload(kind, text, tools=True, reasoning=True)
            completed_items = [
                json.loads(event.data)["item"]
                for event in events
                if json.loads(event.data)["type"] == "response.output_item.done"
            ]
            assert completed_items == expected["output"]
            if empty_terminal:
                expected["output"] = []
            assert terminal["response"] == expected
    assert handler.reversal_map == {}


@pytest.mark.parametrize(
    ("tagged", "value"),
    [
        (False, "false"),
        (False, 0),
        (False, []),
        (False, {"use_cases": []}),
        (True, {"reasons": []}),
        (False, {"use_cases": [], "reasons": [], "unknown": True}),
        (True, {"use_cases": [], "reasons": [], "unknown": True}),
        (False, {"use_cases": [1], "reasons": []}),
        (True, {"use_cases": [], "reasons": "reason"}),
        (True, {"use_cases": [], "reasons": [], "retry_model": False}),
        (False, {"use_cases": [REVERSIBLE_TOKEN], "reasons": []}),
        (True, {"use_cases": [], "reasons": [REVERSIBLE_TOKEN]}),
        (True, {"use_cases": [], "reasons": [], "retry_model": REVERSIBLE_TOKEN}),
    ],
)
async def test_safety_buffering_rejects_malformed_or_reflected_metadata(
    admission, engine_client, tagged, value
):
    events = stream_events("responses")
    if tagged:
        events.insert(
            1,
            {
                "type": "response.metadata",
                "response_id": events[0]["response"]["id"],
                "metadata": {"type": "safety_buffering", **value},
            },
        )
    else:
        events[0]["safety_buffering"] = value
    for index, event in enumerate(events):
        event["sequence_number"] = index
    replies, context = [], FakeAioContext()
    with pytest.raises(StreamAbortedError):
        await collect(
            engine_client,
            [
                *request_messages(admission, "responses", stream=True),
                response_headers("text/event-stream", policy=admission),
                response_body(
                    b"".join(event_bytes("responses", event) for event in events), policy=admission
                ),
            ],
            replies,
            context,
        )
    assert context.code == grpc.StatusCode.INTERNAL
    assert not any(reply.HasField("response_body") for reply in replies)


@pytest.mark.parametrize("kind", ["chat", "responses"])
@pytest.mark.parametrize("stream", [False, True])
async def test_v5_response_format_must_match_admitted_stream_flag(
    admission, engine_client, kind, stream
):
    messages = request_messages(admission, kind, stream=stream)
    messages.append(
        response_headers("application/json" if stream else "text/event-stream", policy=admission)
    )
    replies, context = [], FakeAioContext()
    await collect(engine_client, messages, replies, context)
    assert replies[-1].immediate_response.status.code == 503
    assert not any(reply.HasField("response_headers") for reply in replies)
    assert context.code is None


@pytest.mark.parametrize("kind", ["chat", "responses"])
@pytest.mark.parametrize("ending", ["body", "iterator", "trailers"])
async def test_v5_truncated_stream_aborts_after_commit(admission, engine_client, kind, ending):
    events = stream_events(kind, tools=True)
    if kind == "chat":
        events = [events[1]]  # A lone Chat delta is not a complete choice or stream.
    else:
        index = next(
            index
            for index, event in enumerate(events)
            if event["type"] == "response.function_call_arguments.delta"
        )
        events = events[: index + 1]
        events[-1]["delta"] = '{"incomplete":'
    messages = [
        *request_messages(admission, kind, stream=True),
        response_headers("text/event-stream", policy=admission),
        response_body(
            b"".join(event_bytes(kind, event) for event in events),
            end_of_stream=False,
            policy=admission,
        ),
    ]
    if ending == "body":
        messages.append(response_body(b"", policy=None))
    elif ending == "trailers":
        messages.append(add_policy(ext_proc_pb2.ProcessingRequest(response_trailers={}), admission))
    replies, context = [], FakeAioContext()
    with pytest.raises(StreamAbortedError):
        await collect(engine_client, messages, replies, context)
    assert context.code == grpc.StatusCode.INTERNAL
    assert any(reply.HasField("response_body") for reply in replies)
    assert not any(
        reply.response_body.response.body_mutation.streamed_response.end_of_stream
        for reply in replies
    )
    assert not any(
        reply.HasField("immediate_response") or reply.HasField("response_trailers")
        for reply in replies
    )


@pytest.mark.parametrize(
    "case",
    [
        "chat_missing_finish",
        "chat_open_arguments",
        "responses_missing_args_done",
        "responses_open_arguments",
        "responses_missing_item_done",
        "responses_missing_part_done",
        "responses_changed_snapshot",
        "responses_after_terminal",
    ],
)
@pytest.mark.parametrize("pii", [False, True])
async def test_v5_stream_requires_closed_consistent_tool_lifecycle(
    admission, engine_client, case, pii
):
    admission["destination_policy"]["models"]["example-chat"] = pii
    kind = "chat" if case.startswith("chat") else "responses"
    events = stream_events(kind, tools=True, empty_terminal=case != "responses_changed_snapshot")
    if case == "chat_missing_finish":
        events = [*events[:-3], "[DONE]"]
    elif case == "chat_open_arguments":
        events[3]["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"] = (
            '{"incomplete":'
        )
        del events[4]
    elif case in {"responses_missing_args_done", "responses_missing_part_done"}:
        missing_type = {
            "responses_missing_args_done": "response.function_call_arguments.done",
            "responses_missing_part_done": "response.content_part.done",
        }[case]
        events = [event for event in events if event["type"] != missing_type]
    elif case == "responses_open_arguments":
        delta_seen = False
        for event in events:
            if event["type"] == "response.function_call_arguments.delta":
                event["delta"] = "" if delta_seen else '{"incomplete":'
                delta_seen = True
            elif event["type"] == "response.function_call_arguments.done":
                event["arguments"] = '{"incomplete":'
    elif case == "responses_missing_item_done":
        events = [
            event
            for event in events
            if not (event["type"] == "response.output_item.done" and event["output_index"] == 1)
        ]
    elif case == "responses_changed_snapshot":
        events[-1]["response"]["output"][1]["arguments"] = '{"different":true}'
    else:
        events.append(deepcopy(events[-1]))
        events[-1]["sequence_number"] += 1
    messages = [
        *request_messages(admission, kind, stream=True),
        response_headers("text/event-stream", policy=admission),
        response_body(b"".join(event_bytes(kind, event) for event in events), policy=admission),
    ]
    replies, context = [], FakeAioContext()
    with pytest.raises(StreamAbortedError):
        await collect(engine_client, messages, replies, context)
    assert context.code == grpc.StatusCode.INTERNAL
    assert not any(reply.HasField("response_body") for reply in replies)


def refusal_parts(value):
    if isinstance(value, dict):
        if value.get("type") in {
            "output_text",
            "response.output_text.delta",
            "response.output_text.done",
        }:
            value["type"] = value["type"].replace("output_text", "refusal")
            if "text" in value:
                value["refusal"] = value.pop("text")
            value.pop("logprobs", None)
            value.pop("annotations", None)
        for nested in value.values():
            refusal_parts(nested)
    elif isinstance(value, list):
        for nested in value:
            refusal_parts(nested)


@pytest.mark.parametrize("kind", ["chat", "responses"])
async def test_v5_refusals_are_restored_instead_of_becoming_opaque_streams(
    admission, engine_client, kind
):
    events = stream_events(kind)
    if kind == "chat":
        for event in events[:-1]:
            for choice in event["choices"]:
                if "content" in choice["delta"]:
                    choice["delta"]["refusal"] = choice["delta"].pop("content")
    else:
        refusal_parts(events)
    messages = [
        *request_messages(admission, kind, stream=True),
        response_headers("text/event-stream", policy=admission),
        response_body(b"".join(event_bytes(kind, event) for event in events), policy=admission),
    ]
    replies = []
    await collect(engine_client, messages, replies, FakeAioContext())
    assert replies[-1].HasField("response_body")
    emitted = replies[-1].response_body.response.body_mutation.streamed_response.body
    assert b"Jane Doe" in emitted and REVERSIBLE_TOKEN.encode() not in emitted
