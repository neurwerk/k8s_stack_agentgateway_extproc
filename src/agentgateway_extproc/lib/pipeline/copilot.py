"""Inspect native Copilot payloads before dispatch to the user's GitHub subscription."""

from __future__ import annotations

import json
import secrets
from typing import TYPE_CHECKING, Annotated, Literal

from neurwerk_request_segments import parse_request
from pydantic import BaseModel, ConfigDict, Field

from agentgateway_extproc.gen import ext_proc_pb2
from agentgateway_extproc.lib.masking.reversal import placeholder_entity_prefixes
from agentgateway_extproc.lib.pipeline.copilot_stream import CopilotCompletionStream
from agentgateway_extproc.lib.pipeline.copilot_suggestions import is_nes_route
from agentgateway_extproc.lib.pipeline.copilot_tool_stream import CopilotDiagnosticStream
from agentgateway_extproc.lib.pipeline.copilot_tools import (
    diagnostic_conversation,
    separate_cache_breakpoints,
    verify_call_linkage,
)
from agentgateway_extproc.lib.pipeline.guard import inject_guard_instruction
from agentgateway_extproc.lib.pipeline.mcp_sources import collect_sources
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


def parse_text_conversation(
    payload: object, kind: Literal["chat", "responses"]
) -> EngineChatRequest | EngineResponsesRequest:
    """Admit only the qualified Copilot text conversation on either transport."""
    # Limit existing OpenAI validators to text messages and scalar generation
    # controls. Optional metadata, tool schemas, history handles or opaque media
    # could contain client context outside the message-text extraction paths.
    fields = {"model", "stream", "stream_options", "temperature", "top_p", "store", "tools"}
    fields |= (
        {"messages", "max_tokens", "max_completion_tokens", "n"}
        if kind == "chat"
        else {"input", "instructions", "max_output_tokens", "include", "truncation", "text"}
    )
    if (
        not isinstance(payload, dict)
        or payload.keys() - fields
        or payload.get("store", False) is not False
        or payload.get("tools", []) != []
        or payload.get("include", []) not in ([], ["reasoning.encrypted_content"])
        or payload.get("truncation", "disabled") not in ("auto", "disabled")
        or (
            isinstance(text_config := payload.get("text"), dict)
            and text_config.keys() != {"verbosity"}
        )
    ):
        raise GatewayPolicyError("unsupported_feature")
    messages = payload.get("messages" if kind == "chat" else "input")
    if not (kind == "responses" and isinstance(messages, str)):
        if not isinstance(messages, list):
            raise GatewayPolicyError("invalid_request")
        for message in messages:
            _validate_message(message, kind)
    request = parse_request(payload, kind=kind)
    if not isinstance(request, EngineChatRequest | EngineResponsesRequest):
        raise GatewayPolicyError("invalid_request")
    return request


def _validate_message(message: object, kind: Literal["chat", "responses"]) -> None:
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
    if (
        not isinstance(content, list)
        or not content
        or any(
            not isinstance(part, dict)
            or set(part) != {"type", "text"}
            or part["type"] not in part_types
            for part in content
        )
    ):
        raise GatewayPolicyError("unsupported_feature")


def _parse(
    payload: object, kind: ModelRequestKind, path: str
) -> tuple[EngineChatRequest | EngineResponsesRequest, list[int]]:
    try:
        if kind == "completion":
            return _inline_projection(payload, copilot_engine_id(path)), []
        if kind == "chat" and isinstance(payload, dict) and payload.get("tools"):
            conversation, marks = separate_cache_breakpoints(payload)
            return diagnostic_conversation(conversation), marks
        if kind == "chat" and isinstance(payload, dict) and "prediction" in payload:
            return _predicted_conversation(payload), []
        if kind == "chat" or kind == "responses":
            return parse_text_conversation(payload, kind), []
    except (ValueError, TypeError):
        # Validation locations may contain caller-controlled keys.
        raise GatewayPolicyError("invalid_request") from None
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
    request, cache_breakpoints = _parse(payload, kind, handler.request_headers[":path"])
    context = handler.request_context = admission.resolve_model(request.model)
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
    segments = extract_request(original).segments
    handler.mcp_sources = collect_sources(segment.text for segment in segments)
    key = make_session_key(
        admission.destination_policy,
        request.model_copy(update={"model": context.destination_id}),
        request_nonce=secrets.token_bytes(32),
    )
    reply = await handler.client.analyze_request(
        original,
        key,
        document=True,  # Engine's request scope prevents cached session-only decisions.
        mcp_sources=handler.mcp_sources,
        destination_model=context.destination_id,
        correlation_id=handler.correlation_id,
    )
    if copilot_blocked(handler, reply):
        handler.record_dispatch("policy_block")
        return immediate_response(403, '{"error":"request blocked by policy"}')
    validate_request_mutation(original, reply)
    validate_reversal(original, reply)
    validate_current_scan(original, reply, text_enabled=True)
    if not isinstance(reply.request, EngineChatRequest | EngineResponsesRequest):
        raise InvalidEngineReplyError
    handler.response_notice_allowed = kind == "responses"
    handler.notice_messages = (
        list(reply.notices.response) if handler.response_notice_allowed else []
    )
    handler.reversal_map.update(reply.reversal)
    handler.reversal_entity_prefixes = placeholder_entity_prefixes(handler.reversal_map)
    handler.request_stats = RequestStats(reply.report, reply.analysis, reply.decision)
    if kind == "completion":
        data = reply.request.model_dump(exclude_unset=True)["messages"][0]["tool_calls"][0][
            "function"
        ]["arguments"]
        handler.copilot_stream = CopilotCompletionStream(handler.reversal_map, data["n"])
    else:
        if isinstance(reply.request, EngineChatRequest) and reply.request.tools:
            prior_call = verify_call_linkage(reply.request)
            handler.max_tool_calls_per_response = (
                0 if prior_call is not None else min(1, handler.max_tool_calls_per_response)
            )
            handler.copilot_stream = CopilotDiagnosticStream(
                handler.reversal_map,
                request.model,
                handler.max_tool_calls_per_response,
            )
        else:
            handler.max_tool_calls_per_response = 0
        data = inject_guard_instruction(reply.request).model_dump(exclude_unset=True)
        for index in cache_breakpoints:
            data["messages"][index + 1]["copilot_cache_control"] = {"type": "ephemeral"}
        if kind == "chat" and isinstance(payload, dict) and "prediction" in payload:
            data["prediction"] = {"type": "content", "content": data["messages"].pop()["content"]}
        handler.guard_injected = True
    body = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    if len(body) > handler.max_transformed_request_bytes:
        _raise_output_limit(len(body), handler.max_transformed_request_bytes)
    handler.record_dispatch("model_analyzed")
    return request_mutation(body, {}, True)


def copilot_blocked(handler: StreamHandler, reply: EngineReply) -> bool:
    """Copilot permits only fully protected text on the original subscription."""
    return reply.decision in {"block", "reroute"} or any(
        row.transformed_count != row.detected_count and row.entity_type not in handler.mcp_sources
        for row in reply.report.rows
    )
