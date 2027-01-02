"""Text-only Copilot completion streams, with isolated reversal for each choice."""

from __future__ import annotations

import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from agentgateway_extproc.lib.json_limits import strict_json_loads
from agentgateway_extproc.lib.masking.reversal import PlaceholderStreamRewriter
from agentgateway_extproc.lib.pipeline.sse import SseDecoder
from agentgateway_extproc.models.exceptions import InvalidReversalError


class _WireModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _Choice(_WireModel):
    index: int = Field(ge=0, lt=16)
    text: str = ""
    finish_reason: Literal["stop", "length", "content_filter"] | None = None
    logprobs: None = None
    copilot_annotations: Annotated[dict[str, None], Field(max_length=0)] | None = None


class _TokenDetails(_WireModel):
    audio_tokens: int = Field(ge=0)
    reasoning_tokens: int = Field(ge=0)


class _Usage(_WireModel):
    completion_tokens: int = Field(ge=0)
    prompt_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    completion_tokens_details: _TokenDetails | None = None
    prompt_tokens_details: _TokenDetails | None = None


type _Identifier = Annotated[str, Field(max_length=256, pattern=r"^[a-zA-Z0-9._:/-]+$")]


class _Chunk(_WireModel):
    choices: list[_Choice] = Field(max_length=16)
    object: Literal["text_completion"] = "text_completion"
    id: _Identifier | None = None
    created: int | None = None
    model: _Identifier | None = None
    system_fingerprint: _Identifier | None = None
    usage: _Usage | None = None


class CopilotCompletionStream:
    """Restore only choices[].text after validation; never rewrite citation or token data."""

    def __init__(self, reversal: dict[str, str], choices: int) -> None:
        """Bind the expected choice indices to the inspected request."""
        self._active = {i: PlaceholderStreamRewriter(reversal) for i in range(choices)}
        self._decoder = SseDecoder()
        self._done = False
        self._usage_seen = False

    def feed(self, text: str, *, final: bool) -> str:
        """Require complete data-only events, one finish per choice and a terminal marker."""
        output = []
        for event in self._decoder.feed(text, final=final):
            if self._done or any(name != "data" for name, _ in event.lines):
                raise InvalidReversalError
            if event.data == "[DONE]":
                if self._active:
                    raise InvalidReversalError
                self._done = True
            else:
                try:
                    chunk = _Chunk.model_validate(strict_json_loads(event.data))
                except ValueError:
                    raise InvalidReversalError from None
                if (usage := chunk.usage) is not None:
                    if (
                        self._usage_seen
                        or usage.prompt_tokens + usage.completion_tokens != usage.total_tokens
                    ):
                        raise InvalidReversalError
                    self._usage_seen = True
                for choice in chunk.choices:
                    self._restore(choice)
                event.replace_data(json.dumps(chunk.model_dump(exclude_unset=True)))
            output.append(event.render())
        if final and not self._done:
            raise InvalidReversalError
        return "".join(output)

    def _restore(self, choice: _Choice) -> None:
        rewriter = self._active.get(choice.index)
        if rewriter is None:
            raise InvalidReversalError
        rendered, _, misses = rewriter.feed(
            choice.text, final=choice.finish_reason is not None, allow_literal_tail=True
        )
        if misses:
            raise InvalidReversalError
        if rendered or "text" in choice.model_fields_set:
            choice.text = rendered
        if choice.finish_reason is not None:
            del self._active[choice.index]
