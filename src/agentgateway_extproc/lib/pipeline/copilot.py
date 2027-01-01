"""Inspect native Copilot payloads before dispatch to the user's GitHub subscription."""

from __future__ import annotations

import json
import re
import secrets
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Any, Literal

from neurwerk_request_segments import parse_request
from neurwerk_request_segments.native import AnthropicRequest
from pydantic import BaseModel, ConfigDict, Field

from agentgateway_extproc.config.copilot import ModelCompatibility, model_compatibility
from agentgateway_extproc.gen import ext_proc_pb2
from agentgateway_extproc.lib.masking.reversal import placeholder_entity_prefixes
from agentgateway_extproc.lib.pipeline.copilot_stream import CopilotCompletionStream
from agentgateway_extproc.lib.pipeline.copilot_suggestions import is_nes_route
from agentgateway_extproc.lib.pipeline.copilot_tool_stream import CopilotDiagnosticStream
from agentgateway_extproc.lib.pipeline.copilot_tools import (
    diagnostic_conversation,
    separate_cache_breakpoints,
)
from agentgateway_extproc.lib.pipeline.function_tools import FunctionTools, immutable_values
from agentgateway_extproc.lib.pipeline.guard import inject_guard_instruction
from agentgateway_extproc.lib.pipeline.mcp_sources import collect_sources
from agentgateway_extproc.lib.pipeline.native_request import _inject_guard
from agentgateway_extproc.lib.pipeline.profiles import (
    ModelRequestKind,
    copilot_engine_id,
    model_profile,
)
from agentgateway_extproc.lib.pipeline.reply_validation import (
    validate_request_mutation,
    validate_reversal,
)
from agentgateway_extproc.lib.request_segments import extract_request
from agentgateway_extproc.lib.session import make_session_key
from agentgateway_extproc.models.admission import COPILOT_SUBSCRIPTION
from agentgateway_extproc.models.engine import (
    EngineChatRequest,
    EngineMessage,
    EngineReply,
    EngineResponsesRequest,
)
from agentgateway_extproc.models.exceptions import GatewayPolicyError, InvalidEngineReplyError
from agentgateway_extproc.models.types import RequestStats

if TYPE_CHECKING:
    from agentgateway_extproc.lib.pipeline.stream_handler import StreamHandler


class _InlineExtra(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    language: str | None = None
    trim_by_indentation: bool | None = None
    force_indent: int | None = None
    next_indent: int | None = None
    prompt_tokens: int | None = None
    suffix_tokens: int | None = None
    context: Annotated[list[str], Field(max_length=256)] | None = None


class _InlineRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    prompt: str
    suffix: str
    stream: bool
    max_tokens: int = Field(ge=1)
    n: int = Field(ge=1, le=16)
    temperature: float = Field(ge=0, le=2)
    top_p: float = Field(ge=0, le=1)
    stop: list[str] = Field(max_length=64)
    nwo: str | None = None
    code_annotations: bool | None = None
    extra: _InlineExtra


def _inline_projection(payload: object, model: str) -> EngineChatRequest:
    inline = _InlineRequest.model_validate(payload)
    if not inline.stream or inline.code_annotations:
        raise GatewayPolicyError("unsupported_feature")
    # The existing object-argument extractor collects and rebuilds *every* string
    # leaf, including stop sequences, repository names and nested context. Only
    # opaque segments go to the Engine; this local wrapper never goes to GitHub.
    call = {
        "id": "completion",
        "type": "function",
        "function": {"name": "completion", "arguments": inline.model_dump(exclude_unset=True)},
    }
    return EngineChatRequest.model_validate(
        {"model": model, "messages": [{"role": "assistant", "tool_calls": [call]}]}
    )


def _validate_text_controls(data: dict[str, Any]) -> None:
    if (
        data.get("store", False) is not False
        or data.get("include", []) not in ([], ["reasoning.encrypted_content"])
        or data.get("truncation", "disabled") not in ("auto", "disabled")
        or (isinstance(text := data.get("text"), dict) and text.keys() != {"verbosity"})
    ):
        raise GatewayPolicyError("unsupported_feature")


def _conversation_controls(
    payload: dict[str, Any], kind: Literal["chat", "responses"], *, subscription_responses: bool
) -> None:
    _validate_text_controls(payload)
    fields = {"model", "stream", "stream_options", "temperature", "top_p", "store", "tools"}
    fields |= (
        {"messages", "max_tokens", "max_completion_tokens", "n"}
        if kind == "chat"
        else {"input", "instructions", "max_output_tokens", "include", "truncation", "text"}
    )
    if payload.get("tools", []) != [] and (
        not subscription_responses
        or payload.get("stream") is not True
        or payload.get("tool_choice") != "auto"
        or not payload["tools"]
    ):
        raise GatewayPolicyError("unsupported_feature")
    if subscription_responses:
        fields.update(("reasoning", "tool_choice"))
        # The shared schema also accepts free-form reasoning strings and named tools.
        if payload.get("tool_choice", "auto") != "auto" or (
            "reasoning" in payload
            and payload["reasoning"] != {"effort": "medium", "summary": "auto"}
        ):
            raise GatewayPolicyError("unsupported_feature")
    if payload.keys() - fields:
        raise GatewayPolicyError("unsupported_feature")


def parse_text_conversation(
    payload: object,
    kind: Literal["chat", "responses"],
    *,
    replay_items: int = 0,
    subscription_tools: FunctionTools | None = None,
) -> EngineChatRequest | EngineResponsesRequest:
    """Keep HTTP subscription functions separate from fixed-model text and socket replay."""
    if not isinstance(payload, dict):
        raise GatewayPolicyError("unsupported_feature")
    subscription_responses = subscription_tools is not None and kind == "responses"
    _conversation_controls(payload, kind, subscription_responses=subscription_responses)
    messages = payload.get("messages" if kind == "chat" else "input")
    if not (kind == "responses" and isinstance(messages, str)):
        if not isinstance(messages, list):
            raise GatewayPolicyError("invalid_request")
        # Only the new client delta needs these wire restrictions. The
        # verified prefix also contains provider phases and reasoning receipts.
        for message in messages[replay_items:]:
            if payload.get("tools") and _function_item(message):
                continue
            _validate_message(message, kind, allow_annotations=subscription_responses)
    request = parse_request(payload, kind=kind)
    if not isinstance(request, EngineChatRequest | EngineResponsesRequest):
        raise GatewayPolicyError("invalid_request")
    if subscription_tools is not None:
        subscription_tools.validate(request)
    return request


def _function_item(item: object) -> bool:
    """The typed schema permits extra provider IDs and statuses; HTTP history does not."""
    if not isinstance(item, dict):
        return False
    if item.get("type") == "function_call":
        return item.keys() == {"type", "call_id", "name", "arguments"}
    if item.get("type") == "function_call_output":
        return item.keys() == {"type", "call_id", "output"}
    return False


def _validate_message(
    message: object, kind: Literal["chat", "responses"], *, allow_annotations: bool
) -> None:
    fields = {"role", "content", "type"} if kind == "responses" else {"role", "content"}
    if (
        not isinstance(message, dict)
        or message.keys() - fields
        or message.get("type", "message") != "message"
        or message.get("role") not in ("system", "developer", "user", "assistant")
    ):
        raise GatewayPolicyError("unsupported_feature")
    content = message.get("content")
    if isinstance(content, str):
        return
    part_types = ("text",) if kind == "chat" else ("input_text", "output_text")
    if not isinstance(content, list) or not content:
        raise GatewayPolicyError("unsupported_feature")
    for part in content:
        if not isinstance(part, dict) or part.get("type") not in part_types:
            raise GatewayPolicyError("unsupported_feature")
        if set(part) == {"type", "text"}:
            continue
        if not (
            allow_annotations
            and message["role"] == "assistant"
            and part["type"] == "output_text"
            and set(part) == {"type", "text", "annotations"}
            and part["annotations"] == []
        ):
            raise GatewayPolicyError("unsupported_feature")


def parse_socket_conversation(
    payload: dict[str, Any], tools: FunctionTools
) -> EngineResponsesRequest:
    """Project a subscription create into the shared Responses inspection contract."""
    data = payload.copy()
    # These are per-message client diagnostics, never authentication or HTTP headers.
    headers = data.pop("headers", {})
    task = data.pop("agent_task_id", "")
    _validate_text_controls(data)
    if (
        not isinstance(headers, dict)
        or len(headers) > 32
        or any(
            not re.fullmatch(r"[a-zA-Z0-9-]{1,64}", key)
            or not isinstance(value, str)
            or len(value) > 512
            or not value.isprintable()
            for key, value in headers.items()
        )
        or not isinstance(task, str)
        or len(task) > 256
        or data.keys()
        - {
            "model",
            "input",
            "instructions",
            "temperature",
            "top_p",
            "max_output_tokens",
            "store",
            "include",
            "truncation",
            "text",
            "reasoning",
            "tools",
            "tool_choice",
            "parallel_tool_calls",
        }
    ):
        raise GatewayPolicyError("unsupported_feature")
    items = data.get("input")
    for item in items if isinstance(items, list) else ():
        if not isinstance(item, dict):
            raise GatewayPolicyError("invalid_request")
        if item.get("type", "message") != "message":
            continue
        parts = item.get("content")
        for part in parts if isinstance(parts, list) else ():
            if not isinstance(part, dict) or part.get("type") not in ("input_text", "output_text"):
                raise GatewayPolicyError("unsupported_feature")
            if "prompt_cache_breakpoint" in part and (
                item.get("role") != "system"
                or part.get("type") != "input_text"
                or part.pop("prompt_cache_breakpoint") != {"mode": "explicit"}
            ):
                raise GatewayPolicyError("unsupported_feature")
    request = EngineResponsesRequest.model_validate(data)
    tools.validate(request)
    return request


@dataclass
class _Options:
    """Copilot controls outside the shared provider schemas, local to one request."""

    tools: FunctionTools | None
    compatibility: ModelCompatibility
    controls: dict[str, Any] = field(default_factory=dict)
    marks: dict[str, list[int]] = field(default_factory=dict)
    omitted: dict[str, Any] = field(default_factory=dict)
    diagnostic_id: str | None = None
    prediction: bool = False

    def apply_subscription(self, data: dict[str, Any]) -> None:
        """Restore qualified controls and hand the authorized destination to model routing."""
        data.update(self.controls)
        if self.compatibility.omit_sampling:
            for name in ("temperature", "top_p", "top_k"):
                data.pop(name, None)
        data["model"] = COPILOT_SUBSCRIPTION


def _parse(
    payload: object,
    kind: ModelRequestKind,
    path: str,
    options: _Options,
) -> EngineChatRequest | EngineResponsesRequest | AnthropicRequest:
    try:
        if kind == "completion":
            return _inline_projection(payload, copilot_engine_id(path))
        if not isinstance(payload, dict):
            raise GatewayPolicyError("invalid_request")
        if kind == "anthropic" and options.tools is not None:
            request = _messages(payload, options)
            options.tools.validate(request)
            return request
        if kind == "chat":
            return _chat(payload, options)
        if kind == "responses":
            return parse_text_conversation(payload, kind, subscription_tools=options.tools)
    except (ValueError, TypeError):
        # Validation locations may contain caller-controlled keys.
        raise GatewayPolicyError("invalid_request") from None
    raise GatewayPolicyError("unsupported_feature")


def _chat(payload: dict[str, Any], options: _Options) -> EngineChatRequest | EngineResponsesRequest:
    if options.tools is not None and "snippy" in payload:
        snippy = payload.pop("snippy")
        if (
            not isinstance(snippy, dict)
            or set(snippy) != {"enabled"}
            or type(snippy["enabled"]) is not bool
        ):
            raise GatewayPolicyError("unsupported_feature")
        options.controls["snippy"] = snippy
    if not payload.get("tools"):
        options.prediction = "prediction" in payload
        if options.prediction:
            return _predicted_conversation(payload)
        return parse_text_conversation(payload, "chat")
    conversation, options.marks["messages"] = separate_cache_breakpoints(payload)
    if options.tools is None:
        request, options.diagnostic_id = diagnostic_conversation(conversation)
        return request
    conversation, options.marks["tools"] = separate_cache_breakpoints(conversation, field="tools")
    if (
        conversation.keys()
        - {
            "model",
            "tools",
            "messages",
            "stream",
            "stream_options",
            "n",
            "temperature",
            "top_p",
            "max_tokens",
            "max_completion_tokens",
            "frequency_penalty",
            "presence_penalty",
            "parallel_tool_calls",
            "tool_choice",
            "store",
        }
        or conversation.get("store", False) is not False
        or conversation.get("stream") is not True
        or conversation.get("n", 1) != 1
    ):
        raise GatewayPolicyError("unsupported_feature")
    chat = EngineChatRequest.model_validate(conversation)
    options.tools.validate(chat)
    return chat


def _messages(payload: dict[str, Any], options: _Options) -> AnthropicRequest:
    """Keep the native Messages schema closed; qualify Copilot-only negotiation separately."""
    if payload.get("stream") is not True:
        raise GatewayPolicyError("unsupported_feature")
    if "thinking" in payload:
        thinking = payload.pop("thinking")
        if not isinstance(thinking, dict):
            raise GatewayPolicyError("unsupported_feature")
        options.controls["thinking"] = _thinking(thinking, options)
    if "output_config" in payload:
        output = payload.pop("output_config")
        if (
            not isinstance(output, dict)
            or set(output) != {"effort"}
            or output["effort"] not in ("low", "medium", "high", "xhigh", "max")
        ):
            raise GatewayPolicyError("unsupported_feature")
        options.controls["output_config"] = output
    _discard_cache_hints(payload)
    return AnthropicRequest.model_validate(payload)


def _thinking(value: dict[str, Any], options: _Options) -> dict[str, Any]:
    """Only forward known adaptive settings; inspect optional nested IDE hints locally."""
    if value == {"type": "disabled"}:
        return value
    if value.get("type") != "adaptive" or "budget_tokens" in value:
        raise GatewayPolicyError("unsupported_feature")
    result = {"type": "adaptive"}
    if "display" in value:
        if value["display"] not in ("summarized", "omitted"):
            raise GatewayPolicyError("unsupported_feature")
        result["display"] = value["display"]
    hints = {key: v for key, v in value.items() if key not in result}
    if hints:
        if not options.compatibility.inspect_thinking_hints or len(hints) > 4:
            raise GatewayPolicyError("unsupported_feature")
        _check_hints(hints)
        options.omitted["thinking_hints"] = hints
    return result


def _check_hints(hints: dict[str, Any], depth: int = 0, budget: int = 64) -> int:
    """These settings cannot carry free-form text, arrays or provider extensions."""
    budget -= len(hints)
    if depth > 4 or len(hints) > 16 or budget < 0:
        raise GatewayPolicyError("unsupported_feature")
    for key, value in hints.items():
        if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{0,47}", key):
            raise GatewayPolicyError("unsupported_feature")
        if isinstance(value, dict):
            budget = _check_hints(value, depth + 1, budget)
        elif not (
            value is None
            or type(value) is bool
            or (type(value) is int and 0 <= value <= 1_000_000)
            or (
                isinstance(value, str)
                and (
                    (depth > 0 and re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_.-]{0,31}", value))
                    or value
                    in ("low", "medium", "high", "xhigh", "max", "auto", "summarized", "omitted")
                )
            )
        ):
            raise GatewayPolicyError("unsupported_feature")
    return budget


def _discard_cache_hints(payload: dict[str, Any]) -> None:
    nodes = [payload]
    for name in ("tools", "system", "messages"):
        if isinstance(payload.get(name), list):
            nodes.extend(payload[name])
    for message in payload.get("messages", []):
        if isinstance(message, dict) and isinstance(message.get("content"), list):
            nodes.extend(message["content"])
    for node in nodes:
        if (
            isinstance(node, dict)
            and "cache_control" in node
            and node.pop("cache_control")
            not in (
                {"type": "ephemeral"},
                {"type": "ephemeral", "ttl": "5m"},
                {"type": "ephemeral", "ttl": "1h"},
            )
        ):
            raise GatewayPolicyError("unsupported_feature")


def _predicted_conversation(payload: dict[str, object]) -> EngineChatRequest:
    conversation = payload.copy()
    prediction = conversation.pop("prediction")
    if (
        not isinstance(prediction, dict)
        or prediction.keys() != {"type", "content"}
        or prediction["type"] != "content"
        or not isinstance(prediction["content"], str)
        or not prediction["content"]
    ):
        raise GatewayPolicyError("unsupported_feature")
    request = parse_text_conversation(conversation, "chat")
    if not isinstance(request, EngineChatRequest):
        raise GatewayPolicyError("invalid_request")
    # Give the edit window its own inspected leaf. The local message is converted
    # back to prediction.content only after the Engine reply has been validated.
    request.messages.append(EngineMessage(role="user", content=prediction["content"]))
    return request


async def process_copilot_request(
    handler: StreamHandler, payload: object
) -> ext_proc_pb2.ProcessingResponse:
    """Require a current full scan and dispatch only its rebuilt, authorized native body."""
    from agentgateway_extproc.lib.pipeline.request import (
        _literalize_request_placeholders,
        _raise_output_limit,
        immediate_response,
        request_mutation,
        validate_current_scan,
    )

    admission = handler.admission
    if admission is None:
        raise GatewayPolicyError("permission_denied")
    kind = model_profile(admission).request_kind
    model = (
        copilot_engine_id(handler.request_headers[":path"])
        if kind == "completion"
        else payload.get("model")
        if isinstance(payload, dict)
        else None
    )
    if not isinstance(model, str):
        raise GatewayPolicyError("invalid_request")
    context = handler.request_context = admission.resolve_model(model)
    subscription = context.destination_id == COPILOT_SUBSCRIPTION
    options = _Options(
        FunctionTools(handler.max_tool_calls_per_response)
        if subscription and kind in {"chat", "anthropic", "responses"}
        else None,
        compatibility=model_compatibility(kind, context.resolved_model),
    )
    request = _parse(payload, kind, handler.request_headers[":path"], options)
    if (
        request.model != context.resolved_model
        or not context.pii_policy.enabled
        or (context.content_tracing_enabled and (kind != "chat" or is_nes_route(context)))
    ):
        raise GatewayPolicyError("permission_denied")
    handler.response_api_kind = kind
    handler.expected_response_format = "sse" if kind == "completion" or request.stream else "json"
    handler.request_body_chunks.clear()
    handler.request_headers.clear()
    original = _literalize_request_placeholders(request)
    extracted = extract_request(original)
    segments = extracted.segments
    protected = (options.diagnostic_id,) if options.diagnostic_id else ()
    if subscription:
        protected = immutable_values(extracted, options.controls | options.omitted)
    handler.mcp_sources = collect_sources([*(segment.text for segment in segments), *protected])
    key = make_session_key(
        admission.destination_policy,
        request.model_copy(update={"model": context.destination_id}),
        request_nonce=secrets.token_bytes(32),
    )
    reply = await handler.client.analyze_request(
        original,
        key,
        document=True,  # Engine's request scope prevents cached session-only decisions.
        inspection_only=protected,
        mcp_sources=handler.mcp_sources,
        destination_model=context.destination_id,
        correlation_id=handler.correlation_id,
    )
    if copilot_blocked(handler, reply):
        handler.record_dispatch("policy_block")
        return immediate_response(403, '{"error":"request blocked by policy"}')
    validate_request_mutation(original, reply)
    validate_reversal(original, reply)
    validate_current_scan(original, reply, text_enabled=True, inspection_only=len(protected))
    if not isinstance(reply.request, EngineChatRequest | EngineResponsesRequest | AnthropicRequest):
        raise InvalidEngineReplyError
    handler.response_notice_allowed = kind == "responses"
    handler.notice_messages = (
        list(reply.notices.response) if handler.response_notice_allowed else []
    )
    handler.reversal_map.update(reply.reversal)
    handler.reversal_entity_prefixes = placeholder_entity_prefixes(handler.reversal_map)
    handler.request_stats = RequestStats(reply.report, reply.analysis, reply.decision)
    data = _provider_body(handler, reply.request, options)
    if subscription:
        options.apply_subscription(data)
    body = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    if len(body) > handler.max_transformed_request_bytes:
        _raise_output_limit(len(body), handler.max_transformed_request_bytes)
    handler.record_dispatch("model_analyzed")
    return request_mutation(body, {}, True)


def _provider_body(
    handler: StreamHandler,
    request: EngineChatRequest | EngineResponsesRequest | AnthropicRequest,
    options: _Options,
) -> dict[str, Any]:
    """Configure response validation from the same reconstructed request that will dispatch."""
    if handler.response_api_kind == "completion":
        data = request.model_dump(exclude_unset=True)["messages"][0]["tool_calls"][0]["function"][
            "arguments"
        ]
        handler.copilot_stream = CopilotCompletionStream(handler.reversal_map, data["n"])
        return data
    handler.guard_injected = True
    if options.tools is not None:
        options.tools.validate(request)
        handler.function_tools = options.tools
        handler.max_tool_calls_per_response = options.tools.limit
    if isinstance(request, AnthropicRequest):
        data = request.model_dump(mode="json", exclude_unset=True)
        _inject_guard(data, "anthropic")
        return data
    if isinstance(request, EngineChatRequest) and request.tools:
        if options.tools is None:
            handler.max_tool_calls_per_response = (
                0 if options.diagnostic_id else min(1, handler.max_tool_calls_per_response)
            )
        handler.copilot_stream = CopilotDiagnosticStream(handler, request.model)
    elif not isinstance(request, EngineResponsesRequest) or options.tools is None:
        handler.max_tool_calls_per_response = 0
    data = inject_guard_instruction(request).model_dump(exclude_unset=True)
    for name, indexes in options.marks.items():
        for index in indexes:
            data[name][index + int(name == "messages")]["copilot_cache_control"] = {
                "type": "ephemeral"
            }
    if options.prediction:
        data["prediction"] = {"type": "content", "content": data["messages"].pop()["content"]}
    return data


def copilot_blocked(handler: StreamHandler, reply: EngineReply) -> bool:
    """Respect explicit pass decisions and the Engine's strictest-action overlap resolution."""
    if reply.decision in {"block", "reroute"}:
        return True
    # One union may cover many detections. Never spend an unrelated overlap as
    # credit for a missing transformation, even when talking to an older Engine.
    missing = {
        row.entity_type: row.detected_count - row.transformed_count
        for row in reply.report.rows
        if row.action != "pass"
        and row.entity_type not in handler.mcp_sources
        and row.detected_count != row.transformed_count
    }
    return missing != reply.overlap_covered or bool(missing and not reply.analysis.overlap_count)
