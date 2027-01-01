"""Copilot Responses must release the same checked arguments in every carrier."""

import json

import pytest

from agentgateway_extproc.models.exceptions import InvalidReversalError

from .conftest import REVERSIBLE_TOKEN
from .openai_fixtures import stream_events
from .test_native_profiles import copilot_socket
from .test_native_profiles import lookup_tool as lookup_tool
from .test_native_profiles import native_engine as native_engine


@pytest.mark.parametrize("case", ["known", "unknown", "mixed"])
async def test_copilot_socket_escaped_arguments_are_atomic(native_engine, lookup_tool, case):
    operation = await copilot_socket(native_engine[0], business=True)(tools=[lookup_tool])
    events = stream_events("responses", tools=True, tool_count=2)
    # Leave the first call valid to check that a bad second call withholds both.
    call = events[-1]["response"]["output"][-1]
    escaped = REVERSIBLE_TOKEN.replace("<", r"\u003c")
    if case == "unknown":
        escaped = escaped.replace("0123456789abcdef", "1111111111111111")
    elif case == "mixed":
        escaped += " and " + REVERSIBLE_TOKEN
    arguments = call["arguments"].replace(REVERSIBLE_TOKEN, escaped)
    call["arguments"] = arguments
    split = arguments.index(r"\u003c") + 3
    fragments = iter((arguments[:split], arguments[split:]))
    for event in events:
        if event.get("item_id") == call["id"]:
            if event["type"] == "response.function_call_arguments.delta":
                event["delta"] = next(fragments)
            else:
                event["arguments"] = arguments
        if event["type"] == "response.output_item.done" and event["item"]["id"] == call["id"]:
            event["item"]["arguments"] = arguments

    early = [reply for event in events[:-1] for reply in await operation.feed(event)]
    assert not any(
        e["type"].startswith("response.function_call_arguments.")
        or e.get("item", {}).get("type") == "function_call"
        for e in early
    )
    if case == "unknown":
        with pytest.raises(InvalidReversalError):
            await operation.feed(events[-1])
        assert not operation.processor.terminal and not operation.processor.call_ids
        return

    emitted = await operation.feed(events[-1])
    calls = emitted[-1]["response"]["output"][1:]
    expected = ["Jane Doe", "Jane Doe and Jane Doe" if case == "mixed" else "Jane Doe"]
    for item, person in zip(calls, expected, strict=True):
        parts = [e for e in emitted if e.get("item_id") == item["id"]]
        deltas = "".join(e["delta"] for e in parts if e["type"].endswith(".delta"))
        done = next(e["arguments"] for e in parts if e["type"].endswith(".done"))
        closed = next(
            e["item"]
            for e in emitted
            if e["type"] == "response.output_item.done" and e["item"]["id"] == item["id"]
        )
        assert deltas == done == closed["arguments"] == item["arguments"]
        assert json.loads(deltas) == {"person": person, "count": 1}
