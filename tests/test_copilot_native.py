"""Synthetic Copilot Responses operations with independent provider evidence."""

import json

import pytest
from pydantic import ValidationError

from agentgateway_extproc.lib.pipeline.conversation import ConversationState
from agentgateway_extproc.lib.pipeline.copilot import parse_text_conversation
from agentgateway_extproc.lib.pipeline.function_tools import immutable_values
from agentgateway_extproc.lib.pipeline.openai_response import (
    OpenAIStreamValidator,
    validate_json_response,
)
from agentgateway_extproc.lib.pipeline.response import WebSocketResponseProcessor
from agentgateway_extproc.lib.pipeline.stream_handler import StreamHandler
from agentgateway_extproc.lib.request_segments import extract_request
from agentgateway_extproc.models.exceptions import GatewayPolicyError, InvalidReversalError
from agentgateway_extproc.models.openai_response import COPILOT_RESPONSES

from .conftest import REVERSIBLE_TOKEN, body_request, header_request
from .openai_fixtures import event_bytes, response_payload, stream_events
from .test_native_profiles import native_engine as native_engine
from .test_native_profiles import start_subscription, stream_part, subscription_turn
from .test_reasoning import reasoning_engine as reasoning_engine

ROOT = "resp_" + "Ab+/" * 254 + "1A="
CHILD = ROOT[:-1] + "B"
ITEM = "msg_" + "B" * 1020
TASK = "12345678-1234-1234-1234-123456789abc"


def advertisement():
    return {
        "type": "function",
        "name": "read_file",
        "strict": False,
        "description": "Read a file for Jane Doe",
        "parameters": {
            "type": "object",
            "properties": {
                "filePath": {"type": "string", "description": "Path for Jane Doe"},
                "mode": {"type": "string", "enum": ["excerpt", "entire"]},
            },
            "required": ["filePath"],
            "additionalProperties": False,
        },
    }


def ask():
    return {
        "store": False,
        "include": ["reasoning.encrypted_content"],
        "reasoning": {"effort": "high"},
        "text": {"verbosity": "low"},
        "prompt_cache_key": "test-conversation:provider-chat",
        "prompt_cache_options": {"mode": "implicit"},
        "parallel_tool_calls": True,
        "tool_choice": "none",
        "tools": [advertisement()],
    }


def test_operation_metadata_is_immutable_and_requires_full_inspection():
    _, _, payload = subscription_turn("responses")
    extra = {"headers": {"X-Agent-Task-Id": TASK}, "initiator": "user"}
    payload.update(ask(), **extra)
    with pytest.raises(GatewayPolicyError):
        parse_text_conversation(payload, "responses")
    controls = {}
    request = parse_text_conversation(payload, "responses", operation_controls=controls)
    assert request.model_dump(exclude_unset=True) | controls == payload
    assert controls == extra | {"prompt_cache_options": {"mode": "implicit"}}
    inspected = immutable_values(extract_request(request), controls)
    assert {TASK, "X-Agent-Task-Id", "user", "high", "implicit", "read_file", "excerpt"} <= set(
        inspected
    )


@pytest.mark.parametrize(
    "update",
    [
        {"headers": {"Authorization": "synthetic"}},
        {"headers": {"traceparent": "synthetic"}},
        {"headers": {"x-request-id": TASK, "X-Request-ID": TASK}},
        {"headers": {"x-agent-task-id": TASK + "\n"}},
        {"initiator": "unknown"},
        {"reasoning": {"effort": "high", "extra": "uninspected"}},
        {"reasoning": {"effort": "unreviewed"}},
        {"parallel_tool_calls": 1},
        {"prompt_cache_key": "a" * 257},
        {"prompt_cache_options": {"mode": "implicit", "comparison_response_id": ROOT}},
        {"tool_choice": "required"},
        {"tool_choice": {"type": "function", "name": "read_file"}},
        {"tools": [advertisement() | {"name": "run_command"}]},
        {"tools": [advertisement(), advertisement()]},
        {"tools": [advertisement() | {"description": "a" * 4097}]},
        {"tools": [advertisement() | {"parameters": {"type": "object", "$ref": "external"}}]},
        {"tools": [advertisement() | {"parameters": {"type": "object", "title": "a" * 65536}}]},
        {"input": [{"type": "function_call_output", "call_id": "c", "output": "result"}]},
    ],
)
def test_unsupported_operation_controls_and_tools_are_rejected(update):
    with pytest.raises((GatewayPolicyError, ValidationError)):
        parse_text_conversation(
            {"model": "provider-chat", "input": "Question", **ask(), **update},
            "responses",
            operation_controls={},
        )


async def test_subscription_preserves_controls_and_inspects_both_tool_surfaces(reasoning_engine):
    client, state = reasoning_engine
    admission, headers, payload = subscription_turn("responses")
    payload.update(ask(), stream=True)
    handler, wire = await start_subscription((admission, headers, payload), client)
    for key, value in ask().items():
        if key != "tools":
            assert wire[key] == value
    assert wire["tools"] == json.loads(
        json.dumps(payload["tools"]).replace("Jane Doe", REVERSIBLE_TOKEN)
    )
    protected = {s["text"] for s in state["segments"] if s["id"].startswith("i")}
    expected = {"read_file", "filePath", "excerpt", "implicit", payload["prompt_cache_key"]}
    assert expected <= protected
    events = provider_stream(ROOT)
    events[0]["response"]["tools"] = wire["tools"]
    first = await stream_part(handler, admission, event_bytes("responses", events[0]))
    assert b"Read a file for Jane Doe" in first and REVERSIBLE_TOKEN.encode() not in first
    emitted = b""
    for event in events[1:-1]:
        emitted += await stream_part(handler, admission, event_bytes("responses", event))
    assert b"Jane Doe" in emitted and b"<REV_" not in emitted
    terminal = await stream_part(
        handler, admission, event_bytes("responses", events[-1]), final=True
    )
    assert b"response.completed" in terminal and b"total_nano_aiu" in terminal


async def test_schema_enum_cannot_be_rewritten_or_dispatched(reasoning_engine):
    client, state = reasoning_engine
    admission, headers, payload = subscription_turn("responses")
    payload.update(ask(), input="Hello")
    payload["tools"][0]["parameters"]["properties"]["mode"]["enum"].append("Jane Doe")
    handler = StreamHandler(client)
    await handler.handle(header_request(headers, policy=admission))
    with pytest.raises(GatewayPolicyError) as error:
        await handler.handle(body_request(json.dumps(payload).encode(), policy=admission))
    assert error.value.code == "permission_denied"
    assert any(s["text"] == "Jane Doe" and s["id"].startswith("i") for s in state["segments"])


def provider_stream(response_id, item_id=ITEM):
    """Build provider events without access to any create request or operation."""
    events = stream_events("responses", text="Safe: " + REVERSIBLE_TOKEN)
    for event in events:
        if "response" in event:
            event["response"]["id"] = response_id
            event["response"]["prompt_cache_options"] = {"mode": "implicit", "ttl": "30m"}
        if "item_id" in event:
            event["item_id"] = item_id
        if "item" in event:
            event["item"]["id"] = item_id
    terminal = events[-1]
    terminal["response"]["output"][0]["id"] = item_id
    terminal["response"]["usage"]["input_tokens_details"].update(
        cached_tokens=12, cache_write_tokens=8
    )
    terminal["copilot_usage"] = {"total_nano_aiu": 1234}
    return events


async def socket_handler(client):
    admission, headers, _ = subscription_turn("responses")
    handler = StreamHandler(client)
    await handler.handle(header_request(headers, policy=admission))
    return handler


@pytest.mark.parametrize("warmup", [False, True])
async def test_socket_inspects_controls_and_rebuilds_tool_text(reasoning_engine, warmup):
    client, scans = reasoning_engine
    handler = await socket_handler(client)
    create: dict[str, object] = {
        "type": "response.create",
        "model": "provider-chat",
        "stream_id": "lane-1",
        "headers": {"X-Agent-Task-Id": TASK, "x-request-id": TASK},
        "initiator": "agent",
        **ask(),
    }
    create.update({"generate": False} if warmup else {"input": "Ask Jane Doe"})
    operation = await ConversationState().prepare(handler, create)
    wire = operation.payload
    protected = {s["text"] for s in scans["segments"] if s["id"].startswith("i")}
    assert {
        "lane-1",
        "provider-chat",
        "X-Agent-Task-Id",
        "x-request-id",
        TASK,
        "agent",
        "implicit",
        "high",
        "read_file",
        "filePath",
        "excerpt",
        create["prompt_cache_key"],
    } <= protected
    assert {k: v for k, v in wire.items() if k != "instructions"} == json.loads(
        json.dumps(create).replace("Jane Doe", REVERSIBLE_TOKEN)
    )
    assert handler.correlation_id != TASK and not handler.request_headers
    assert handler.max_tool_calls_per_response == 0


async def test_socket_blocks_mutation_of_inspected_operation_header(native_engine, engine_reply):
    client, calls = native_engine
    handler = await socket_handler(client)
    engine_reply["reversal"][REVERSIBLE_TOKEN] = TASK
    create: dict[str, object] = {
        "type": "response.create",
        "model": "provider-chat",
        "headers": {"x-request-id": TASK},
        "input": "Question",
    }
    with pytest.raises(GatewayPolicyError) as denied:
        await ConversationState().prepare(handler, create)
    assert denied.value.code == "permission_denied"
    assert any(s["text"] == TASK and s["id"].startswith("i") for s in calls[0]["segments"])
    assert not handler.reversal_map


async def test_socket_revalidates_advertisements_after_masking(reasoning_engine):
    client, scans = reasoning_engine
    handler = await socket_handler(client)
    tool = advertisement()
    tool["description"] = "Jane Doe".ljust(4096, ".")
    create: dict[str, object] = {
        "type": "response.create",
        "model": "provider-chat",
        "input": "Question",
        "tools": [tool],
    }
    with pytest.raises(GatewayPolicyError) as denied:
        await ConversationState().prepare(handler, create)
    assert denied.value.code == "unsupported_feature"
    assert any(s["text"] == tool["description"] for s in scans["segments"])
    assert not handler.reversal_map


async def test_incremental_continuation_streams_and_restores_history(reasoning_engine):
    client, scans = reasoning_engine
    state = ConversationState()
    create = {"type": "response.create", "model": "provider-chat", "store": False}
    root = await state.prepare(await socket_handler(client), create | {"input": "Jane Doe"})
    assert root.payload["input"] == REVERSIBLE_TOKEN
    for event in provider_stream(ROOT, "msg-root"):
        await root.feed(event)
    scans["segments"].clear()
    assert len(ROOT) == 1024
    for unknown in (ROOT[:-1], CHILD, ROOT + "x"):
        with pytest.raises(GatewayPolicyError):
            await state.prepare(
                await socket_handler(client),
                create | {"input": "Continue", "previous_response_id": unknown},
            )
    assert not scans["segments"]
    child = await state.prepare(
        await socket_handler(client), create | {"input": "Continue", "previous_response_id": ROOT}
    )
    assert child.payload["previous_response_id"] == ROOT
    assert child.payload["input"] == "Continue"
    scanned = {s["text"] for s in scans["segments"]}
    assert "Continue" in scanned and "Jane Doe" not in scanned
    events = provider_stream(CHILD)
    events[0]["response"].update(previous_response_id=ROOT, instructions=REVERSIBLE_TOKEN)
    events[0]["headers"] = {"X-GitHub-Copilot-Request-Te": "abc123"}
    events[-1]["response"]["previous_response_id"] = ROOT
    (start,) = await child.feed(events[0])
    response = start["response"]
    assert isinstance(response, dict)
    assert response["id"] == CHILD and response["previous_response_id"] == ROOT
    assert response["instructions"] == "Jane Doe"
    assert start["headers"] == {"X-GitHub-Copilot-Request-Te": "abc123"}
    deltas = []
    for event in events[1:-1]:
        for item in await child.feed(event):
            if item["type"] == "response.output_text.delta":
                delta = item["delta"]
                assert isinstance(delta, str) and item["item_id"] == ITEM and "<REV" not in delta
                deltas.append(delta)
    assert deltas == ["Safe: ", "Jane Doe"] and not child.processor.terminal
    output = await child.feed(events[-1])
    terminal = output[-1]
    completed = terminal["response"]
    assert isinstance(completed, dict)
    assert completed["output"][0]["content"][0]["text"] == "".join(deltas)
    assert terminal["copilot_usage"] == {"total_nano_aiu": 1234}
    assert child.processor.usage == {
        "input_tokens": 20,
        "output_tokens": 10,
        "total_tokens": 30,
        "input_tokens_details": {"cached_tokens": 12, "cache_write_tokens": 8},
        "output_tokens_details": {"reasoning_tokens": 0},
    }
    assert child.processor.outcome == "completed"
    third = await state.prepare(
        await socket_handler(client), create | {"input": "Next", "previous_response_id": CHILD}
    )
    assert third.payload["previous_response_id"] == CHILD


@pytest.fixture
async def restored_handler(reasoning_engine):
    client, _ = reasoning_engine
    handler = await socket_handler(client)
    _, _, payload = subscription_turn("responses")
    await ConversationState().prepare(handler, {"type": "response.create", **payload})
    return handler


@pytest.mark.parametrize("parent", ["missing", None, "short", ROOT[:-1] + "X"])
async def test_continuation_requires_creation_evidence_before_restoration(restored_handler, parent):
    processor = WebSocketResponseProcessor(restored_handler, previous_response_id=ROOT)
    event = provider_stream(CHILD)[0]
    response = event["response"]
    response["metadata"] = {"probe": REVERSIBLE_TOKEN}
    if parent == "missing":
        del response["previous_response_id"]
    else:
        response["previous_response_id"] = parent
    with pytest.raises(InvalidReversalError, match="parent"):
        processor.feed(event)
    assert response["metadata"]["probe"] == REVERSIBLE_TOKEN
    assert processor.response_id is None and not processor.terminal


@pytest.mark.parametrize("stage", ["in_progress", "completed", "failed"])
async def test_conflicting_later_evidence_is_never_delivered(restored_handler, stage):
    processor = WebSocketResponseProcessor(restored_handler, previous_response_id=ROOT)
    created = provider_stream(CHILD)[0]
    created["response"]["previous_response_id"] = ROOT
    processor.feed(created)
    response = {**created["response"], "status": stage, "previous_response_id": "unrelated"}
    if stage == "failed":
        response["error"] = {"message": "synthetic"}
    with pytest.raises(InvalidReversalError, match="parent"):
        processor.feed({"type": f"response.{stage}", "sequence_number": 1, "response": response})
    assert not processor.terminal


async def test_long_reasoning_item_and_metadata_keep_exact_coordinates(restored_handler):
    processor = WebSocketResponseProcessor(restored_handler, previous_response_id=None)
    events = stream_events("responses", reasoning=True)
    for event in events:
        if "response" in event:
            event["response"]["id"] = ROOT
        if event.get("item_id") == "rs-example":
            event["item_id"] = ITEM
        if event.get("item", {}).get("type") == "reasoning":
            event["item"]["id"] = ITEM
    events[-1]["response"]["output"][0]["id"] = ITEM
    events.insert(
        1,
        {
            "type": "response.metadata",
            "metadata": {"type": "safety_buffering", "use_cases": [], "reasons": []},
            "response_id": ROOT,
        },
    )
    output = []
    for index, event in enumerate(events):
        output.extend(processor.feed(event | {"sequence_number": index}))
    response = output[-1]["response"]
    assert isinstance(response, dict)
    reasoning = response["output"][0]
    assert reasoning["summary"][0]["text"] == "Summary Jane Doe"
    assert reasoning["encrypted_content"] == "opaque-responses-state"
    assert restored_handler.reasoning_digests


@pytest.mark.parametrize("failure", ["item", "sequence", "model", "response", "usage", "snapshot"])
async def test_malformed_provider_stream_rejects_completion(restored_handler, failure):
    processor = WebSocketResponseProcessor(restored_handler, previous_response_id=None)
    events = provider_stream(ROOT)
    if failure == "item":
        events[3]["item_id"] = ITEM[:-1] + "C"
    elif failure == "sequence":
        events[3]["sequence_number"] = 2
    elif failure == "model":
        events[0]["response"]["model"] = "another-model"
    elif failure == "response":
        events[-1]["response"]["id"] = CHILD
    elif failure == "usage":
        events[-1]["copilot_usage"]["total_nano_aiu"] = True
    else:
        events[-1]["response"]["output"][0]["content"][0]["text"] = "different"
    with pytest.raises(InvalidReversalError):
        for event in events:
            processor.feed(event)
    assert not processor.terminal


@pytest.mark.parametrize(
    "extra",
    [
        {"headers": {"Set-Cookie": "synthetic"}},
        {"headers": {"x-github-request-id": "a" * 257}},
        {"headers": {"X-Request-ID": "one", "x-request-id": "two"}},
        {"copilot_usage": {"total_nano_aiu": 1}},
    ],
)
async def test_unqualified_creation_metadata_never_reaches_client(restored_handler, extra):
    processor = WebSocketResponseProcessor(restored_handler, previous_response_id=None)
    with pytest.raises(InvalidReversalError):
        processor.feed(provider_stream(ROOT)[0] | extra)
    assert processor.response_id is None


def test_handle_and_metadata_exceptions_do_not_widen_other_profiles():
    payload = response_payload("responses")
    validate_json_response("responses", payload | {"id": ROOT}, profile=COPILOT_RESPONSES)
    for value in (ROOT + "x", "with spaces", "newline\n", ""):
        with pytest.raises(ValidationError):
            validate_json_response("responses", payload | {"id": value}, profile=COPILOT_RESPONSES)
    with pytest.raises(ValidationError):
        validate_json_response("responses", payload | {"model": ROOT}, profile=COPILOT_RESPONSES)
    with pytest.raises(ValidationError):
        validate_json_response("responses", payload | {"id": ROOT})
    created = stream_events("responses")[0]
    del created["response"]["previous_response_id"]
    validator = OpenAIStreamValidator("responses", profile="openai-responses-v1")
    validator.accept_websocket(created, previous_response_id="ordinary-parent")
    with pytest.raises(ValidationError):
        OpenAIStreamValidator("responses").accept_websocket(
            created | {"headers": {}}, previous_response_id=None
        )


async def test_copilot_error_quota_facts_are_validated_and_withheld(restored_handler):
    snapshot = {
        "entitlement": "10",
        "percent_remaining": 0,
        "overage_permitted": False,
        "overage_count": 0,
    }
    event: dict[str, object] = {
        "type": "error",
        "error": {"code": "quota_exceeded", "message": "synthetic private detail"},
        "copilot_quota_snapshots": {"chat": snapshot},
    }
    processor = WebSocketResponseProcessor(restored_handler, previous_response_id=None)
    result = processor.feed(event)
    assert processor.outcome == "error"
    assert "synthetic" not in str(result) and "quota" not in str(result)
    snapshot["percent_remaining"] = 101
    with pytest.raises(InvalidReversalError):
        WebSocketResponseProcessor(restored_handler, previous_response_id=None).feed(event)


def test_advertisement_cannot_authorize_provider_function_calls():
    validator = OpenAIStreamValidator("responses", profile=COPILOT_RESPONSES)
    start, *rest = stream_events("responses", tools=True)
    start["response"]["tools"] = [advertisement()]
    validator.accept_websocket(start, previous_response_id=None)
    call = next(event for event in rest if event.get("item", {}).get("type") == "function_call")
    call["output_index"] = 0
    call["item"]["name"] = "read_file"
    with pytest.raises(InvalidReversalError, match="tool call limit"):
        validator.accept_websocket(call, previous_response_id=None)
