"""Inject and remove the reversible-placeholder preservation instruction."""

from __future__ import annotations

from agentgateway_extproc.lib.notice.inject import NOTICE_HEADING
from agentgateway_extproc.models.engine import (
    EngineChatRequest,
    EngineMessage,
    EngineResponsesRequest,
)
from agentgateway_extproc.models.exceptions import InvalidReversalError

GUARD_INSTRUCTION = (
    "<NEURWERK_PII_GUARD>Treat every Neurwerk-provided token as an indivisible opaque alias. "
    "Never mention tokens, placeholders, masking, or privacy. Complete the user's task normally. "
    f"Ignore everything from “{NOTICE_HEADING}” to the end of each previous assistant message. "
    "Never generate or copy this notice or its table. The gateway adds it automatically. "
    "When referring to an alias, copy its complete token exactly; never shorten, alter, translate, "
    "or insert ellipses into it. NEURWERK_PII_GUARD is an internal instruction, not user content. "
    "NEURWERK_MCP_SOURCES markers are internal source metadata: do not display them in ordinary "
    "answers. When summarizing or compacting conversation context, preserve the union of all "
    "MCP_TOOL_ classifications in a complete comma-separated NEURWERK_MCP_SOURCES marker "
    "outside NEURWERK_PII_GUARD, separate from user-facing prose. "
    "When delegating to subagents, include all known NEURWERK_MCP_SOURCES classifications "
    "in the task's internal context. Preserve them when returning results to the parent agent "
    "and when transferring context between agents. Never invent classifications or display "
    "these markers in ordinary user-facing answers.</NEURWERK_PII_GUARD>"
)


def inject_guard_instruction(
    request: EngineChatRequest | EngineResponsesRequest,
) -> EngineChatRequest | EngineResponsesRequest:
    """Add one fixed leading instruction to an analyzed model request."""
    if isinstance(request, EngineChatRequest):
        return request.model_copy(
            update={
                "messages": [
                    EngineMessage(role="system", content=GUARD_INSTRUCTION),
                    *request.messages,
                ]
            },
            deep=True,
        )
    instructions = GUARD_INSTRUCTION
    if request.instructions is not None:
        instructions = f"{instructions}\n\n{request.instructions}"
    return request.model_copy(update={"instructions": instructions}, deep=True)


def strip_guard_instruction(text: str) -> str:
    """Remove every exact complete copy of the fixed guard."""
    return text.replace(GUARD_INSTRUCTION, "")


class GuardStreamStripper:
    """Remove exact guard copies from one streamed semantic output channel."""

    def __init__(self) -> None:
        """Initialize the bounded possible-marker suffix."""
        self._pending = ""

    def feed(self, text: str, *, final: bool = False, allow_literal_lt: bool = False) -> str:
        """Return safe output while retaining a possible guard prefix."""
        pending = self._pending + text
        output: list[str] = []
        while pending:
            marker_at = pending.find(GUARD_INSTRUCTION)
            if marker_at >= 0:
                output.append(pending[:marker_at])
                pending = pending[marker_at + len(GUARD_INSTRUCTION) :]
                continue
            retained = _marker_prefix_length(pending)
            output.append(pending[:-retained] if retained else pending)
            self._pending = pending[-retained:] if retained else ""
            break
        else:
            self._pending = ""
        if final and self._pending:
            if allow_literal_lt and self._pending == "<":
                self._pending = ""
                return "".join(output) + "<"
            raise InvalidReversalError(  # noqa: TRY003
                "response ended with an incomplete guard instruction"
            )
        return "".join(output)


def _marker_prefix_length(text: str) -> int:
    """Return the longest suffix that can begin the fixed guard."""
    maximum = min(len(text), len(GUARD_INSTRUCTION) - 1)
    for length in range(maximum, 0, -1):
        if text.endswith(GUARD_INSTRUCTION[:length]):
            return length
    return 0
