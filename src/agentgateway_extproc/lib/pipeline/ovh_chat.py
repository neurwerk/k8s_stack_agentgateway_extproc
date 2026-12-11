"""Compatibility for the OVH DeepSeek Chat endpoint."""

from agentgateway_extproc.models.admission import RequestContext
from agentgateway_extproc.models.openai_response import ChatChunk


def is_ovh_deepseek(context: RequestContext | None) -> bool:
    """Match the authorized upstream selection, excluding local reroutes."""
    return (
        context is not None
        and context.provider_id == "ovh"
        and context.dispatch_binding_id == context.binding_id
        and context.resolved_model == "DeepSeek-V4.1-Flash-1017"
    )


def ovh_chat_chunk(payload: object, started: set[tuple[int, int]]) -> ChatChunk:
    """Normalize the assistant label and paired tool fragments before lifecycle checks."""
    if not isinstance(payload, dict) or not isinstance(payload.get("choices"), list):
        return ChatChunk.model_validate(payload)
    for choice in payload["choices"]:
        delta = choice.get("delta") if isinstance(choice, dict) else None
        if isinstance(delta, dict) and delta.get("name") == "assistant":
            del delta["name"]

    chunk = ChatChunk.model_validate(payload)
    for choice, raw in zip(chunk.choices, payload["choices"], strict=True):
        tools = choice.delta.tool_calls
        if not tools or len(tools) != 2:
            continue
        first, continuation = tools
        if (
            first.index == continuation.index
            and (choice.index, first.index) not in started
            and first.type == "function"
            and first.id
            and first.function
            and first.function.name
            and first.function.arguments is None
            and continuation.type is None
            and continuation.id is None
            and continuation.function
            and continuation.function.name is None
            and continuation.function.arguments is not None
        ):
            first.function.arguments = continuation.function.arguments
            tools.pop()
            raw["delta"]["tool_calls"] = [first.model_dump(exclude_unset=True)]
    return chunk
