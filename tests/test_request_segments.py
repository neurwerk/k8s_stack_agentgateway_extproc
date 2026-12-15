"""Security and compatibility regressions for the canonical shared extraction."""

import json

import httpx
import pytest
from neurwerk_request_segments import (
    CompatibilitySettings,
    ExtractionLimitError,
    TextSegment,
    UnsupportedFeatureError,
    extract_request,
    parse_request,
)
from pydantic import ValidationError

from agentgateway_extproc.config.settings import EngineSettings, Settings
from agentgateway_extproc.lib.engine.client import EngineClient
from agentgateway_extproc.lib.pipeline.conversation import ConversationState
from agentgateway_extproc.lib.pipeline.guard import inject_guard_instruction
from agentgateway_extproc.lib.pipeline.mcp_sources import source_marker
from agentgateway_extproc.lib.pipeline.request import _converted_request, inspect_websocket_request
from agentgateway_extproc.lib.pipeline.stream_handler import StreamHandler
from agentgateway_extproc.models.admission import AdmissionEnvelope
from agentgateway_extproc.models.engine import EngineChatRequest, EngineReply
from agentgateway_extproc.models.exceptions import GatewayPolicyError, InvalidEngineReplyError

from .conftest import REVERSIBLE_TOKEN, body_request, header_request, mock_http_session
from .test_admission import admission as admission


def _socket_handler(client, admission, profile="openai-responses-v1"):
    admission["request_context"]["protocol_profile"] = profile
    handler = StreamHandler(client)
    handler.admission = AdmissionEnvelope.model_validate(admission)
    handler.destination_policy = handler.admission.destination_policy
    handler.request_headers = {":path": "/v1/responses", "x-session-id": "untrusted"}
    return handler


@pytest.mark.parametrize(
    "scan,profile,output",
    [
        ("complete", "openai-responses-v1", "result"),
        ("complete", "openai-codex-responses-v1", [{"type": "input_text", "text": "result"}]),
        ("complete", "openai-responses-v1", {"nested": [{"type": "ticket", "value": "result"}]}),
        ("immutable", "openai-responses-v1", "result"),
        ("lane", "openai-responses-v1", "result"),
        ("incomplete", "openai-responses-v1", "result"),
        ("failed", "openai-responses-v1", "result"),
    ],
)
async def test_socket_requires_full_scan_and_rebuilds_metadata(
    admission, engine_reply, scan, profile, output
):
    payload: dict[str, object] = {
        "model": "example-chat",
        "instructions": "Inspect",
        "metadata": {"contact": "support" if scan == "immutable" else "Jane Doe"},
        "tools": [
            {
                "type": "function",
                "name": "lookup",
                "description": "Find person",
                "parameters": {"properties": {"name": {"enum": ["approved"]}}},
            }
        ],
        "input": [
            {"role": "user", "id": "Jane Doe" if scan == "immutable" else "msg-1", "content": "Hi"},
            {
                "type": "function_call",
                "id": "fc-1",
                "name": "lookup",
                "call_id": "c1",
                "arguments": '{"name":"query"}',
            },
            {
                "type": "function_call_output",
                "call_id": "c1",
                "status": "completed",
                "output": output,
            },
            {
                "type": "reasoning",
                "id": "rs-1",
                "summary": [{"type": "summary_text", "text": "Found a match"}],
            },
        ],
    }

    lane = "Jane.Doe" if scan == "lane" else "lane-1"
    sensitive = lane if scan == "lane" else "Jane Doe"

    def analyze(request):
        wire = json.loads(request.content)
        assert wire["scope"] == "request"
        texts = {segment["text"] for segment in wire["segments"]}
        assert lane in texts
        if scan == "lane":
            assert texts == {"", lane}
        else:
            assert {"Inspect", "Jane Doe", "Find person", "approved", "query", "result"} <= texts
            assert {"fc-1", "completed", "rs-1"} <= texts
        if scan == "failed":
            return httpx.Response(503, json={"error": "sensitive upstream detail"})
        engine_reply.pop("request")
        engine_reply["api_version"] = "v2"
        engine_reply["reversal"] = {REVERSIBLE_TOKEN: sensitive}
        engine_reply["analysis"]["text_leaf_count"] = len(wire["segments"]) - int(
            scan == "incomplete"
        )
        engine_reply["segments"] = [
            {**segment, "text": segment["text"].replace(sensitive, REVERSIBLE_TOKEN)}
            for segment in wire["segments"]
        ]
        return httpx.Response(200, json=engine_reply)

    async with mock_http_session(transport=httpx.MockTransport(analyze)) as http:
        client = EngineClient(EngineSettings(base_url="https://engine.example.test"), http)
        handler = _socket_handler(client, admission, profile)
        if scan == "lane":
            payload = {"model": "example-chat", "generate": False}
        operation = ConversationState().prepare(
            handler, payload | {"type": "response.create", "stream_id": lane}
        )
        if scan in {"immutable", "lane"}:
            with pytest.raises(GatewayPolicyError) as denied:
                await operation
            assert denied.value.code == "permission_denied"
            return
        if scan != "complete":
            with pytest.raises(InvalidEngineReplyError) as error:
                await operation
            assert error.value.__cause__ is None
            assert not handler.reversal_map
            return
        approved = (await operation).payload
    assert approved["stream_id"] == lane
    assert approved["model"] == "provider-chat"
    assert approved["metadata"] == {"contact": REVERSIBLE_TOKEN}
    assert "Jane Doe" not in json.dumps(approved)
    assert approved["input"] == payload["input"]
    assert "subagents" in str(approved["instructions"])
    assert handler.reversal_map == {REVERSIBLE_TOKEN: "Jane Doe"}
    assert handler.request_stats.analysis.policy_version == "test"


@pytest.mark.parametrize(
    "output",
    [
        [{"type": "input_text", "text": "ok"}, {"type": "input_image", "image_url": "x"}],
        {"nested": [{"part": {"type": "input_file", "file_id": "x"}}]},
        {"type": "input_audio", "data": "x"},
    ],
)
async def test_socket_rejects_tool_media_before_scan(admission, source_engine, output):
    client, calls = source_engine
    with pytest.raises(GatewayPolicyError) as error:
        await inspect_websocket_request(
            _socket_handler(client, admission),
            {
                "model": "example-chat",
                "input": [{"type": "function_call_output", "call_id": "c1", "output": output}],
            },
            inherited_sources=["MCP_TOOL_PARENT"],
            session_id="gateway",
        )
    assert error.value.code == "unsupported_feature"
    assert not calls


async def test_socket_enforces_inherited_sources_even_without_text_pii(admission, source_engine):
    client, calls = source_engine
    admission["destination_policy"]["models"]["example-chat"] = False
    payload: dict[str, object] = {
        "model": "example-chat",
        "input": source_marker(["MCP_TOOL_CHILD"]),
    }
    handler = _socket_handler(client, admission)
    approved = await inspect_websocket_request(
        handler, payload, inherited_sources=["MCP_TOOL_PARENT"], session_id="gateway"
    )
    assert calls[0]["mcp_sources"] == handler.mcp_sources == ["MCP_TOOL_CHILD", "MCP_TOOL_PARENT"]
    assert calls[0]["text_pii_enabled"] is False
    assert "stable_placeholders" not in calls[0]
    assert "subagents" in str(approved["instructions"])
    with pytest.raises(GatewayPolicyError):
        await inspect_websocket_request(
            _socket_handler(client, admission),
            payload,
            inherited_sources=[f"MCP_TOOL_{i}" for i in range(32)],
            session_id="gateway",
        )
    assert len(calls) == 1


@pytest.mark.parametrize("kind", ["chat", "responses", "anthropic", "google"])
def test_long_history_roundtrip_preserves_every_leaf_and_control(kind):
    count = 2_100
    messages = [{"role": "user", "content": f"text {index}"} for index in range(count)]
    payload = {"model": "test", "messages": messages}
    if kind == "responses":
        payload = {"model": "test", "input": messages}
    elif kind == "anthropic":
        payload["max_tokens"] = 10
    elif kind == "google":
        payload = {
            "contents": [
                {"role": "user", "parts": [{"text": f"text {index}"}]} for index in range(count)
            ]
        }
    extracted = extract_request(parse_request(payload, kind=kind))
    assert len(extracted.segments) == count
    replacements = [TextSegment(id=s.id, text=f"masked {s.id}") for s in extracted.segments]
    rebuilt = extracted.rebuild(replacements)
    assert extract_request(rebuilt).segments == replacements
    assert extract_request(rebuilt).control_shape() == extracted.control_shape()


@pytest.mark.parametrize("max_tokens", [None, 2_000_001])
def test_chat_roundtrip_preserves_controls_null_false_and_argument_encoding(max_tokens):
    payload = {
        "model": "test",
        "store": False,
        "max_tokens": max_tokens,
        "max_completion_tokens": 2_000_001,
        "parallel_tool_calls": False,
        "seed": 0,
        "reasoning_effort": "low",
        "metadata": {"trace": "opaque"},
        "messages": [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "arguments": '{ "person": "Jane", "nested": ["Doe", 2] }',
                        },
                    }
                ],
            }
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "Find Jane",
                    "strict": False,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "person": {
                                "type": "string",
                                "description": "Person name",
                                "enum": ["KEEP"],
                            }
                        },
                        "additionalProperties": False,
                    },
                },
            }
        ],
    }
    extracted = extract_request(parse_request(payload))
    assert [s.text for s in extracted.segments] == ["Jane", "Doe", "Find Jane", "Person name"]
    assert extracted.diagnostic_path("s1") == (
        "messages",
        0,
        "tool_calls",
        0,
        "function",
        "arguments",
        "nested",
        0,
    )
    assert extracted.rebuild(extracted.segments).model_dump(exclude_unset=True) == payload
    changed = extracted.rebuild([TextSegment(id=s.id, text="MASK") for s in extracted.segments])
    wire = changed.model_dump(exclude_unset=True)
    assert wire["store"] is False and wire["max_tokens"] == max_tokens
    assert "stream" not in wire and "name" not in wire["messages"][0]
    assert json.loads(wire["messages"][0]["tool_calls"][0]["function"]["arguments"]) == {
        "person": "MASK",
        "nested": ["MASK", 2],
    }
    assert wire["tools"][0]["function"]["parameters"]["properties"]["person"]["enum"] == ["KEEP"]
    assert extracted.control_shape() == extract_request(changed).control_shape()


async def test_engine_client_rebuilds_more_than_2048_analyzed_leaves(engine_reply, engine_client):
    messages = [{"role": "user", "content": "text"} for _ in range(2_099)]
    original = {"model": "test", "messages": [*messages, {"role": "user", "content": "Jane Doe"}]}
    engine_reply["request"] = {
        "model": "test",
        "messages": [*messages, {"role": "user", "content": REVERSIBLE_TOKEN}],
    }
    engine_reply["analysis"]["text_leaf_count"] = 2_100
    result = await engine_client.analyze_request(parse_request(original), "session")
    assert result.analysis.text_leaf_count == 2_100
    assert result.request.model_dump(exclude_unset=True) == engine_reply["request"]


def test_responses_flat_tools_and_short_messages():
    payload = {
        "model": "test",
        "store": False,
        "max_output_tokens": 2_000_001,
        "input": [{"role": "user", "content": "Jane"}],
        "tools": [
            {
                "type": "function",
                "name": "lookup",
                "strict": None,
                "description": "Find Jane",
                "parameters": {"type": "object"},
            }
        ],
    }
    extracted = extract_request(parse_request(payload, kind="responses"))
    assert [s.text for s in extracted.segments] == ["Jane", "Find Jane"]
    assert extracted.rebuild(extracted.segments).model_dump(exclude_unset=True) == payload
    with pytest.raises((ValidationError, UnsupportedFeatureError)):
        parse_request(
            {**payload, "tools": [{"type": "function", "function": {"name": "lookup"}}]},
            kind="responses",
        )
    with pytest.raises((ValidationError, UnsupportedFeatureError)):
        parse_request(payload, kind="chat")


@pytest.mark.parametrize("output_schema", [None, {"type": "object"}])
def test_response_only_output_schema_remains_rejected_on_requests(output_schema):
    with pytest.raises((ValidationError, UnsupportedFeatureError)):
        parse_request(
            {
                "model": "test",
                "input": "Hello",
                "tools": [{"type": "function", "name": "lookup", "output_schema": output_schema}],
            },
            kind="responses",
        )


@pytest.mark.parametrize("phase", ["analysis", True, {"text": "Jane"}])
def test_responses_replay_rejects_invalid_phase(phase):
    with pytest.raises((ValidationError, UnsupportedFeatureError)):
        parse_request(
            {"model": "test", "input": [{"role": "assistant", "content": "Jane", "phase": phase}]},
            kind="responses",
        )


def test_mcp_analyzes_only_argument_values_and_preserves_metadata():
    payload = {
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "lookup",
            "arguments": {"Jane": ["Doe", {"query": "mail"}]},
            "_meta": {"token": "KEEP"},
        },
    }
    extracted = extract_request(parse_request(payload))
    assert [s.text for s in extracted.segments] == ["Doe", "mail"]
    assert extracted.rebuild(extracted.segments).model_dump(exclude_unset=True) == payload
    omitted = {**payload, "params": {"name": "lookup"}}
    mcp = parse_request(omitted)
    assert mcp.model_dump(by_alias=True) == omitted
    fields = mcp.model_json_schema()["$defs"]["EngineMcpParams"]["properties"]
    assert all(
        fields[name]["type"] == "object" and "default" not in fields[name]
        for name in ("arguments", "_meta")
    )


@pytest.mark.parametrize(
    "replacement",
    [
        [],
        [TextSegment(id="s9", text="x")],
        [TextSegment(id="s0", text="x"), TextSegment(id="s0", text="y")],
    ],
)
def test_rebuild_rejects_missing_extra_and_wrong_id_segments(replacement):
    extracted = extract_request(parse_request({"model": "test", "input": "Jane"}))
    with pytest.raises(ValueError, match="identities"):
        extracted.rebuild(replacement)


async def test_reviewed_controls_are_scoped_typed_and_preserved_through_rebuild(
    engine_reply, engine_client
):
    controls = CompatibilitySettings.model_validate(
        {
            "controls": [
                {
                    "endpoint": "chat",
                    "location": "request",
                    "field": "vendor_mode",
                    "kinds": ["string"],
                    "enum": ["fast", "safe"],
                },
                {
                    "endpoint": "chat",
                    "location": "message",
                    "field": "vendor_flag",
                    "kinds": ["boolean"],
                },
            ]
        }
    )
    payload = {
        "model": "test",
        "messages": [{"role": "user", "content": "Jane"}],
        "vendor_mode": "safe",
    }
    with pytest.raises(UnsupportedFeatureError):
        parse_request(payload)
    request = parse_request(payload, controls=controls)
    extracted = extract_request(request)
    assert (
        extracted.rebuild([TextSegment(id="s0", text="MASK")]).model_dump(exclude_unset=True)[
            "vendor_mode"
        ]
        == "safe"
    )
    with pytest.raises(ValidationError):
        parse_request({**payload, "vendor_mode": {"text": "Jane"}}, controls=controls)
    with pytest.raises(UnsupportedFeatureError):
        parse_request({"model": "test", "input": "Jane", "vendor_mode": "safe"}, controls=controls)
    document = {
        **payload,
        "max_tokens": None,
        "messages": [
            {
                "role": "user",
                "vendor_flag": False,
                "content": [{"type": "file", "file": {"file_data": "opaque"}}],
            }
        ],
    }
    original = parse_request(document, controls=controls)
    converted, _ = _converted_request(document, ["Jane"], controls=original._controls)
    inspected = extract_request(converted)
    reconstructed = inspected.rebuild(inspected.segments)
    reply = EngineReply.model_validate({**engine_reply, "request": reconstructed})
    assert isinstance(reply.request, EngineChatRequest)
    guarded = inject_guard_instruction(reply.request)
    wire = guarded.model_dump(exclude_unset=True)
    assert wire["vendor_mode"] == "safe" and wire["max_tokens"] is None
    assert wire["messages"][1]["vendor_flag"] is False
    assert "stream" not in wire and "tools" not in wire
    handler = StreamHandler(engine_client, Settings(compatibility=controls))
    await handler.handle(header_request())
    response = await handler.handle(
        body_request(
            json.dumps(
                {
                    **payload,
                    "messages": [{"role": "user", "content": "Jane Doe", "vendor_flag": False}],
                }
            ).encode()
        )
    )
    assert response is not None and response.HasField("request_body")
    forwarded = json.loads(response.request_body.response.body_mutation.body)
    assert forwarded["vendor_mode"] == "safe"
    assert forwarded["messages"][1]["vendor_flag"] is False


@pytest.mark.parametrize(
    "rule",
    [
        {"field": name, "kinds": ["string"], "enum": ["fixed"]}
        for name in [
            "messages",
            "parameters",
            "content",
            "tools",
            "prediction",
            "reasoning_content",
            "store",
            "previous_response_id",
        ]
    ]
    + [
        {"field": "vendor_mode", "kinds": ["string"]},
        {"field": "vendor_mode", "kinds": ["number"], "enum": [float("inf")]},
        {"field": "vendor_mode", "kinds": ["boolean", "boolean"]},
    ],
)
def test_controls_cannot_override_content_structure_or_known_controls(rule):
    with pytest.raises(ValidationError):
        CompatibilitySettings.model_validate({"controls": [{"endpoint": "chat", **rule}]})


@pytest.mark.parametrize(
    "arguments",
    [
        '{"x":"Jane","x":"Doe"}',
        '{"x":NaN}',
        '{"x":1e999}',
        "not JSON",
        "[" * 2_000 + '"text"' + "]" * 2_000,
    ],
    ids=["duplicate-key", "nan", "infinity", "malformed", "deep-encoded-json"],
)
def test_encoded_arguments_fail_closed_without_collapsing_content(arguments):
    request = parse_request(
        {
            "model": "test",
            "input": [
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "lookup",
                    "arguments": arguments,
                }
            ],
        }
    )
    with pytest.raises(ValueError) as rejected:
        extract_request(request)
    if arguments.startswith("[["):
        assert isinstance(rejected.value, ExtractionLimitError)
        assert (rejected.value.measured, rejected.value.maximum, rejected.value.exact) == (
            33,
            32,
            False,
        )
        with pytest.raises(ExtractionLimitError) as configured:
            extract_request(request, max_depth=4)
        assert (configured.value.measured, configured.value.maximum) == (5, 4)
        escaped = '\\"' + "[" * 100
        safe = parse_request(
            {
                "model": "test",
                "input": [
                    {
                        "type": "function_call",
                        "call_id": "call_1",
                        "name": "lookup",
                        "arguments": json.dumps({"text": escaped}),
                    }
                ],
            }
        )
        assert extract_request(safe, max_depth=1).segments[0].text == escaped


def test_nested_schema_prose_not_identifiers_or_enums():
    schema = {
        "$defs": {"Jane": {"enum": ["Doe"], "description": "scan"}},
        "if": {"properties": {"name": {"title": "scan too"}}},
        "x-extension": {"description": "opaque"},
    }
    request = parse_request(
        {
            "model": "test",
            "input": "hello",
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "output",
                    "schema": schema,
                    "strict": False,
                }
            },
        }
    )
    assert [s.text for s in extract_request(request).segments] == ["hello", "scan", "scan too"]

    for control in (
        {"tool_choice": {"type": "function", "function": {"name": "lookup", "prose": "hidden"}}},
        {"response_format": {"type": "json_object", "prose": "hidden"}},
        {
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "output", "schema": schema, "prose": "hidden"},
            }
        },
    ):
        with pytest.raises(UnsupportedFeatureError):
            parse_request(
                {"model": "test", "messages": [{"role": "user", "content": "hello"}], **control}
            )
    with pytest.raises(UnsupportedFeatureError):
        parse_request({"model": "test", "input": "hello", "previous_response_id": "resp_1"})
    nullable = parse_request({"model": "test", "input": "hello", "previous_response_id": None})
    assert nullable.model_dump(exclude_unset=True)["previous_response_id"] is None
