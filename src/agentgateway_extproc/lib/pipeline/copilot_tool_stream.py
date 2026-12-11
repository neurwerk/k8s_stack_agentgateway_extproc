"""Single-choice Chat SSE for the native diagnostics tool."""

from __future__ import annotations

import json
from typing import Any

from agentgateway_extproc.lib.json_limits import strict_json_loads
from agentgateway_extproc.lib.masking.reversal import PlaceholderStreamRewriter
from agentgateway_extproc.lib.pipeline.copilot_tools import (
    CALL_ID,
    MAX_ARGUMENT_CHARS,
    TOOL_NAME,
    diagnostic_arguments,
)
from agentgateway_extproc.lib.pipeline.guard import GuardStreamStripper, strip_guard_instruction
from agentgateway_extproc.lib.pipeline.openai_response import OpenAIStreamValidator
from agentgateway_extproc.lib.pipeline.sse import SseDecoder
from agentgateway_extproc.models.exceptions import GatewayPolicyError, InvalidReversalError
from agentgateway_extproc.models.types import RESERVED_PLACEHOLDER_PREFIX_RE


class CopilotDiagnosticStream:
    """Stream plain text; release a proposed tool call only after a valid terminal and EOF."""

    def __init__(self, reversal: dict[str, str], model: str, max_calls: int) -> None:
        """Bind validated response coordinates and reversal to this request."""
        self._profile = OpenAIStreamValidator("chat", max_tool_calls=max_calls)
        self._model = model
        self._reversal = reversal
        self._text = PlaceholderStreamRewriter(reversal)
        self._guard = GuardStreamStripper()
        self._decoder = SseDecoder()
        self._held: list[dict[str, Any]] = []
        self._arguments: list[str] = []
        self._argument_length = 0
        self._last_function: dict[str, Any] | None = None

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
            if self._held:
                self._restore_arguments()
                output.extend(_frame(chunk) for chunk in self._held)
            output.append("data: [DONE]\n\n")
        return "".join(output)

    def _transform(self, payload: dict[str, Any]) -> None:
        if (
            payload.keys() - {"id", "object", "model", "created", "choices", "system_fingerprint"}
            or payload["model"] != self._model
            or not payload["id"].isascii()
            or not payload["id"].replace("-", "").isalnum()
            or len(payload["choices"]) != 1
            or RESERVED_PLACEHOLDER_PREFIX_RE.search(payload.get("system_fingerprint") or "")
        ):
            raise InvalidReversalError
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
        if tools := delta.get("tool_calls"):
            self._collect(tools[0])

    def _collect(self, tool: dict[str, Any]) -> None:
        function = tool.get("function") or {}
        if (
            tool["index"] != 0
            or (tool.get("id") is not None and not CALL_ID.fullmatch(tool["id"]))
            or function.get("name") not in {None, TOOL_NAME}
        ):
            raise InvalidReversalError
        if isinstance(fragment := function.get("arguments"), str):
            self._argument_length += len(fragment)
            if self._argument_length > MAX_ARGUMENT_CHARS:
                raise InvalidReversalError
            self._arguments.append(fragment)
            function["arguments"] = ""
            self._last_function = function

    def _restore_arguments(self) -> None:
        if self._last_function is None:
            raise InvalidReversalError
        try:
            args = diagnostic_arguments("".join(self._arguments))
        except (ValueError, GatewayPolicyError):
            raise InvalidReversalError from None
        paths = args.get("filePaths", [])
        for i, path in enumerate(paths):
            paths[i], _, misses = PlaceholderStreamRewriter(self._reversal).feed(
                strip_guard_instruction(path), final=True, allow_literal_tail=True
            )
            if misses or not 1 <= len(paths[i]) <= 4096:
                raise InvalidReversalError
        encoded = json.dumps(args, ensure_ascii=False, separators=(",", ":"))
        if len(encoded) > MAX_ARGUMENT_CHARS:
            raise InvalidReversalError
        self._last_function["arguments"] = encoded


def _frame(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, allow_nan=False, separators=(',', ':'))}\n\n"
