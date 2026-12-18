"""Single-choice Copilot Chat SSE for inspected client tools."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from agentgateway_extproc.lib.json_limits import strict_json_loads
from agentgateway_extproc.lib.masking.reversal import PlaceholderStreamRewriter
from agentgateway_extproc.lib.pipeline.copilot_tools import (
    CALL_ID,
    MAX_ARGUMENT_CHARS,
    TOOL_NAME,
    diagnostic_arguments,
)
from agentgateway_extproc.lib.pipeline.function_tools import restored_input
from agentgateway_extproc.lib.pipeline.guard import GuardStreamStripper
from agentgateway_extproc.lib.pipeline.openai_response import OpenAIStreamValidator
from agentgateway_extproc.lib.pipeline.sse import SseDecoder
from agentgateway_extproc.models.exceptions import GatewayPolicyError, InvalidReversalError
from agentgateway_extproc.models.types import RESERVED_PLACEHOLDER_PREFIX_RE

if TYPE_CHECKING:
    from agentgateway_extproc.lib.pipeline.stream_handler import StreamHandler


class CopilotDiagnosticStream:
    """Stream plain text; release a proposed tool call only after a valid terminal and EOF."""

    def __init__(self, handler: StreamHandler, model: str) -> None:
        """Bind validated response coordinates and reversal to this request."""
        self._handler = handler
        self._profile = OpenAIStreamValidator(
            "chat", max_tool_calls=handler.max_tool_calls_per_response, retain_chat_arguments=True
        )
        self.incomplete = False
        self._model = model
        self._text = PlaceholderStreamRewriter(handler.reversal_map)
        self._guard = GuardStreamStripper()
        self._decoder = SseDecoder()
        self._held: list[dict[str, Any]] = []
        self._argument_length = 0
        self._positions: dict[int, int] = {}
        self._last_function: dict[int, dict[str, Any]] = {}

    def feed(self, text: str, *, final: bool) -> str:
        """Check each frame with the shared Chat lifecycle and the narrower tool contract."""
        output = []
        for event in self._decoder.feed(text, final=final):
            if any(name != "data" for name, _ in event.lines) or not self._profile.frame(event):
                raise InvalidReversalError
            if event.data == "[DONE]":
                self._profile.done(event)
                continue
            payload = strict_json_loads(event.data)
            if self._handler.function_tools is not None and isinstance(payload, dict):
                self._normalize(payload)
            self._profile.accept(event, payload)
            self._transform(payload)
            if self._profile.tools:
                # Bound retained frame objects separately from the stream byte budget.
                if len(self._held) >= 512:
                    raise InvalidReversalError
                self._held.append(payload)
            else:
                output.append(_frame(payload))
        if final:
            self._profile.finish()
            self.incomplete = self._profile.incomplete
            if (
                self._handler.function_tools
                and self._handler.function_tools.required
                and not self._held
            ):
                raise InvalidReversalError
            if self._held:
                self._restore_arguments()
                output.extend(_frame(chunk) for chunk in self._held)
            output.append("data: [DONE]\n\n")
        return "".join(output)

    def _normalize(self, payload: dict[str, Any]) -> None:
        """Discard vendor metadata and non-answer reasoning, never forwarding opaque bytes."""
        payload.setdefault("object", "chat.completion.chunk")
        for key in ("copilot_usage", "copilot_annotations"):
            payload.pop(key, None)
        created = payload.get("created")
        if self._profile.identity and type(created) is int:
            first = self._profile.identity[2]
            if not first <= created <= first + 600:
                raise InvalidReversalError
            payload["created"] = first
        choices = payload.get("choices")
        if isinstance(choices, list):
            for choice in choices:
                if isinstance(choice, dict) and isinstance(delta := choice.get("delta"), dict):
                    for key in (
                        "reasoning_text",
                        "reasoning_opaque",
                        "reasoning_content",
                        "reasoning_signature",
                    ):
                        value = delta.pop(key, None)
                        if value is not None and not isinstance(value, str):
                            raise InvalidReversalError

    def _transform(self, payload: dict[str, Any]) -> None:
        if (
            payload.keys()
            - {
                "id",
                "object",
                "model",
                "created",
                "choices",
                "system_fingerprint",
                "usage",
                "service_tier",
            }
            or payload["model"] != self._model
            or not payload["id"].isascii()
            or not payload["id"].replace("-", "").replace("_", "").isalnum()
            or RESERVED_PLACEHOLDER_PREFIX_RE.search(payload["id"])
            or len(payload["choices"]) > 1
            or RESERVED_PLACEHOLDER_PREFIX_RE.search(payload.get("system_fingerprint") or "")
        ):
            raise InvalidReversalError
        if not payload["choices"]:
            return  # The shared validator permits usage only after choice completion.
        choice = payload["choices"][0]
        delta = choice["delta"]
        if (
            choice.keys() - {"index", "delta", "finish_reason", "logprobs"}
            or choice["index"] != 0
            or delta.keys() - {"role", "content", "tool_calls"}
            or (self._profile.tools and delta.get("content"))
        ):
            raise InvalidReversalError
        finish_reason = choice.get("finish_reason")
        finished = finish_reason is not None
        if finished and bool(self._profile.tools) != (finish_reason == "tool_calls"):
            raise InvalidReversalError
        guarded = self._guard.feed(
            delta.get("content") or "", final=finished, allow_literal_lt=True
        )
        rendered, _, misses = self._text.feed(guarded, final=finished, allow_literal_tail=True)
        if misses:
            raise InvalidReversalError
        if rendered or isinstance(delta.get("content"), str):
            delta["content"] = rendered
        for tool in delta.get("tool_calls") or []:
            self._collect(tool)

    def _collect(self, tool: dict[str, Any]) -> None:
        index = tool["index"]
        function = tool.get("function") or {}
        if self._handler.function_tools is None and (
            index != 0
            or (tool.get("id") is not None and not CALL_ID.fullmatch(tool["id"]))
            or function.get("name") not in {None, TOOL_NAME}
        ):
            raise InvalidReversalError
        # The shared validator checked the identity. Clients may concatenate
        # repeated fields, so emit it only on the first delta for each call.
        if index in self._positions:
            tool.pop("id", None)
            tool.pop("type", None)
            function.pop("name", None)
        tool["index"] = self._positions.setdefault(index, len(self._positions))
        if isinstance(fragment := function.get("arguments"), str):
            self._argument_length += len(fragment)
            if self._argument_length > MAX_ARGUMENT_CHARS:
                raise InvalidReversalError
            function["arguments"] = ""
            self._last_function[index] = function

    def _restore_arguments(self) -> None:
        from agentgateway_extproc.lib.pipeline.response import _reverse_json_values

        for (_, index), call in self._profile.tools.items():
            if index not in self._last_function or call.completed is None:
                raise InvalidReversalError
            if tools := self._handler.function_tools:
                encoded = restored_input(
                    self._handler, tools.response(call.id, call.name), call.completed
                )
            else:
                try:
                    value = diagnostic_arguments(
                        json.dumps(call.completed, ensure_ascii=False, separators=(",", ":"))
                    )
                    restored = _reverse_json_values(self._handler, value, protocol_fields=False)
                    encoded = json.dumps(restored, ensure_ascii=False, separators=(",", ":"))
                    diagnostic_arguments(encoded)
                except (ValueError, GatewayPolicyError):
                    raise InvalidReversalError from None
            self._last_function[index]["arguments"] = encoded


def _frame(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, allow_nan=False, separators=(',', ':'))}\n\n"
