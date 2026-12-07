"""Closed native Chat contract for VS Code's get_errors tool (5863f5a)."""

from __future__ import annotations

import json
import re
from typing import cast

from agentgateway_extproc.lib.json_limits import strict_json_loads
from agentgateway_extproc.models.engine import EngineChatRequest, EngineMessage
from agentgateway_extproc.models.exceptions import GatewayPolicyError

TOOL_NAME = "get_errors"
CALL_ID = re.compile(r"call_[A-Za-z0-9]{1,64}")
MAX_ARGUMENT_CHARS = 65536


def separate_cache_breakpoints(payload: dict[str, object]) -> tuple[dict[str, object], list[int]]:
    """Keep only positions of the pinned serializer's fixed ephemeral cache marker."""
    messages = payload.get("messages")
    if not isinstance(messages, list):
        raise GatewayPolicyError("unsupported_feature")
    projected = []
    positions = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise GatewayPolicyError("unsupported_feature")
        if "copilot_cache_control" in message:
            message = message.copy()
            if message.pop("copilot_cache_control") != {"type": "ephemeral"} or len(positions) >= 4:
                raise GatewayPolicyError("unsupported_feature")
            positions.append(index)
        projected.append(message)
    return payload | {"messages": projected}, positions


def diagnostic_arguments(encoded: object) -> dict[str, list[str]]:
    """Decode only the contributed filePaths signature, never an arbitrary tool schema."""
    if not isinstance(encoded, str) or len(encoded) > MAX_ARGUMENT_CHARS:
        raise GatewayPolicyError("unsupported_feature")
    args = strict_json_loads(encoded)
    if not isinstance(args, dict) or args.keys() - {"filePaths"}:
        raise GatewayPolicyError("unsupported_feature")
    paths = args.get("filePaths", [])
    if (
        not isinstance(paths, list)
        or len(paths) > 32
        or any(not isinstance(path, str) or not 1 <= len(path) <= 4096 for path in paths)
    ):
        raise GatewayPolicyError("unsupported_feature")
    return cast(dict[str, list[str]], args)


def _validate_definition(request: EngineChatRequest) -> None:
    if not request.tools or len(request.tools) != 1:
        raise GatewayPolicyError("unsupported_feature")
    function = request.tools[0].function
    schema = function.parameters or {}
    match schema:
        case {"properties": {"filePaths": {"description": str(description)}}}:
            pass
        case _:
            raise GatewayPolicyError("unsupported_feature")
    if (
        function.model_fields_set != {"name", "description", "parameters"}
        or function.name != TOOL_NAME
        or not function.description
        or len(function.description) > 4096
        or not 1 <= len(description) <= 2048
        or schema
        != {
            "type": "object",
            "properties": {
                "filePaths": {
                    "description": description,
                    "type": "array",
                    "items": {"type": "string"},
                }
            },
        }
    ):
        raise GatewayPolicyError("unsupported_feature")


def _historical_call(message: EngineMessage) -> str:
    if (
        message.role != "assistant"
        or message.model_fields_set != {"role", "content", "tool_calls"}
        or not message.tool_calls
        or len(message.tool_calls) != 1
    ):
        raise GatewayPolicyError("unsupported_feature")
    call = message.tool_calls[0]
    if call.function.name != TOOL_NAME or not CALL_ID.fullmatch(call.id):
        raise GatewayPolicyError("unsupported_feature")
    # Canonicalize escapes and whitespace even when the Engine makes no replacement.
    call.function.arguments = json.dumps(
        diagnostic_arguments(call.function.arguments), ensure_ascii=False, separators=(",", ":")
    )
    return call.id


def diagnostic_conversation(payload: dict[str, object]) -> EngineChatRequest:
    """Admit one advertised tool and at most one adjacent, linked call/result pair."""
    fields = {"model", "tools", "messages", "stream", "n", "temperature", "top_p", "max_tokens"}
    request = EngineChatRequest.model_validate(payload)
    if (
        payload.keys() - fields
        or request.stream is not True
        or payload.get("n", 1) != 1
        or (request.max_tokens is not None and request.max_tokens > 131072)
    ):
        raise GatewayPolicyError("unsupported_feature")
    _validate_definition(request)
    call_id = pending = None
    for message in request.messages:
        if not isinstance(message.content, str) or len(message.content) > 262144:
            raise GatewayPolicyError("unsupported_feature")
        if pending is not None:
            if (
                message.role != "tool"
                or message.model_fields_set != {"role", "content", "tool_call_id"}
                or message.tool_call_id != pending
            ):
                raise GatewayPolicyError("unsupported_feature")
            pending = None
        elif "tool_calls" in message.model_fields_set and call_id is None:
            call_id = pending = _historical_call(message)
        elif message.role not in {"system", "user", "assistant"} or message.model_fields_set != {
            "role",
            "content",
        }:
            raise GatewayPolicyError("unsupported_feature")
    if pending is not None:
        raise GatewayPolicyError("unsupported_feature")
    if call_id is not None:
        # IDs are excluded by the shared extractor. Inspect the single shared value
        # as text too, and deny if it would need changing rather than break linkage.
        request.messages.append(EngineMessage(role="user", content=call_id))
    return request


def verify_call_linkage(request: EngineChatRequest) -> str | None:
    """Remove the inspection-only ID segment; an ID requiring protection cannot dispatch."""
    for message in request.messages:
        if message.role == "tool":
            call_id = message.tool_call_id
            if request.messages.pop().content != call_id:
                raise GatewayPolicyError("permission_denied")
            return call_id
    return None
