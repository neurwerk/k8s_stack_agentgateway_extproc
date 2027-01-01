"""Verified Responses continuations on one upstream connection."""

from __future__ import annotations

import json
import re
import secrets
import time
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from agentgateway_extproc.lib.masking.reversal import placeholder_entity_prefixes
from agentgateway_extproc.lib.pipeline.function_tools import FunctionTools, immutable_values
from agentgateway_extproc.lib.pipeline.guard import GUARD_INSTRUCTION
from agentgateway_extproc.lib.pipeline.profiles import is_copilot, model_profile
from agentgateway_extproc.lib.pipeline.reasoning import reasoning_scope
from agentgateway_extproc.lib.pipeline.request import inspect_websocket_request
from agentgateway_extproc.lib.pipeline.response import WebSocketResponseProcessor
from agentgateway_extproc.lib.request_segments import extract_request
from agentgateway_extproc.models.engine import EngineResponsesRequest
from agentgateway_extproc.models.exceptions import (
    EnginePolicyError,
    GatewayPolicyError,
    InvalidEngineReplyError,
)
from agentgateway_extproc.models.types import REVERSIBLE_CANDIDATE_RE

if TYPE_CHECKING:
    from agentgateway_extproc.lib.pipeline.stream_handler import StreamHandler
    from agentgateway_extproc.models.admission import RequestContext

_MAX_PARENTS = 16
_MAX_RESPONSE_IDS = 4096
_MAX_CALLS = 1024
_MAX_MAPPINGS = 2048
_MAX_MAPPING_BYTES = 256 * 1024
# Only Copilot needs local replay. Cap retained UTF-8 data across the entire socket.
_MAX_HISTORY_ITEMS = 2048
_MAX_HISTORY_BYTES = 4 * 1024 * 1024
_HISTORY_TTL = 1800.0
_WS_FIELDS = {"type", "generate", "previous_response_id", "stream_id"}


def _scope(context: RequestContext) -> tuple[object, ...]:
    # The controller pins application and upstream credentials for this socket.
    return (
        reasoning_scope(context),
        context.credential_kind,
        context.entry_mode,
        context.upstream_authority,
        context.binding_id,
        context.destination_id,
        context.target_credential_mode,
        context.pii_policy.observe,
    )


@dataclass(frozen=True, repr=False)
class _Parent:
    scope: tuple[object, ...]
    session_id: str
    policy_version: str | None
    sources: tuple[str, ...]
    mappings: dict[str, str]
    calls: frozenset[str]
    pending: frozenset[str] = frozenset()
    history: bytes = b""
    expires: float | None = None


def _readable(value: object) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    return isinstance(value, list) and any(
        isinstance(part, dict) and isinstance(text := part.get("text"), str) and text.strip()
        for part in value
    )


def _replayable_reasoning(item: dict[str, object]) -> bool:
    """Require readable content or encrypted data checked by the shared receipt verifier."""
    encrypted = item.get("encrypted_content")
    return (
        (isinstance(encrypted, str) and bool(encrypted.strip()))
        or _readable(item.get("summary"))
        or _readable(item.get("content"))
    )


def _items(value: object) -> list[dict[str, Any]]:
    if isinstance(value, str):
        return [{"type": "message", "role": "user", "content": value}]
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise GatewayPolicyError("invalid_request")
    return value


def encode_frame(data: dict[str, object]) -> str:
    """Use the same compact JSON for wire frames and replay budgets."""
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _replay(content: dict[str, object], parent: _Parent | None, *, generate: bool) -> int:
    """Rebuild masked semantic leaves and identify the verified prefix for a fresh scan."""
    incoming = _items(content.get("input", []))
    prefix = 0
    if parent is not None:
        if generate and not any(
            item.get("type") == "function_call_output"
            or (item.get("type", "message") == "message" and _readable(item.get("content")))
            for item in incoming
        ):
            raise GatewayPolicyError("invalid_request")
        history = EngineResponsesRequest.model_validate_json(parent.history)
        extracted = extract_request(history)
        restored = extracted.rebuild(
            [
                part.model_copy(
                    update={
                        "text": REVERSIBLE_CANDIDATE_RE.sub(
                            lambda m: parent.mappings.get(m[0], m[0]), part.text
                        )
                    }
                )
                for part in extracted.segments
            ]
        ).model_dump(exclude_unset=True, by_alias=True)
        # An empty string stands in for absent input during a non-generating warm-up.
        prior = restored.pop("input")
        previous = _items(prior) if prior != "" else []
        prefix = len(previous)
        incoming = [*previous, *incoming]
        content["input"] = incoming
        instructions = content.get("instructions")
        if instructions is None or (isinstance(instructions, str) and not instructions.strip()):
            content.pop("instructions", None)
        for key in ("instructions", "tools", "parallel_tool_calls", "tool_choice"):
            if key in restored:
                content.setdefault(key, restored[key])
    if (
        len(incoming) > _MAX_HISTORY_ITEMS
        or len(encode_frame(content).encode()) > _MAX_HISTORY_BYTES
    ):
        raise GatewayPolicyError("invalid_request")
    return prefix


def _append_output(items: list[dict[str, Any]], output: dict[int, dict[str, Any]]) -> bool:
    """Keep complete, replayable assistant output without injected notices."""
    usable = False
    for index in range(len(output)):
        item = output[index]
        if item["type"] == "message":
            if not item["content"] or any(p["type"] != "output_text" for p in item["content"]):
                return False
            usable |= _readable(item["content"])
            item = {k: item[k] for k in ("type", "role", "phase", "content") if k in item}
            item["content"] = [{"type": "output_text", "text": p["text"]} for p in item["content"]]
        elif item["type"] == "function_call":
            usable = True
            item = {k: item[k] for k in ("type", "call_id", "name", "arguments")}
        elif not _replayable_reasoning(item):
            return False
        else:
            # The handle correlates provider events, not history on a fresh root.
            # Replay the checked content; opaque state still requires its receipt.
            item.pop("id", None)
        items.append(item)
    return usable


def _snapshot_history(
    payload: dict[str, object], output: dict[int, dict[str, Any]], *, generate: bool
) -> bytes | None:
    """Keep the masked request and validated item snapshots within the socket budget."""
    items = _items(payload.get("input", [])).copy()
    if len(items) + len(output) > _MAX_HISTORY_ITEMS:
        return None
    if generate and not _append_output(items, output):
        return None
    snapshot = {"model": payload["model"], "input": items or ""}
    instructions = payload.get("instructions")
    if isinstance(instructions, str) and instructions != GUARD_INSTRUCTION:
        snapshot["instructions"] = instructions.removeprefix(GUARD_INSTRUCTION + "\n\n")
    if not generate:
        for key in ("tools", "parallel_tool_calls", "tool_choice"):
            if key in payload:
                snapshot[key] = payload[key]
    data = encode_frame(snapshot).encode()
    return data if len(data) <= _MAX_HISTORY_BYTES else None


def _check_result_capacity(
    parent: _Parent, model: object, pending: frozenset[str], max_request_bytes: int
) -> None:
    """Reserve one minimal result per call against the restored replay's actual limits."""
    results = [{"type": "function_call_output", "call_id": key, "output": ""} for key in pending]
    try:
        content: dict[str, object] = {"model": model, "input": results}
        prefix = _replay(content, parent, generate=True)
        if len(encode_frame(content).encode()) > max_request_bytes:
            raise InvalidEngineReplyError
        request = EngineResponsesRequest.model_validate(content)
        FunctionTools(limit=0, replay_items=prefix).validate(request)
        immutable_values(extract_request(request), {})
    except (GatewayPolicyError, EnginePolicyError, ValueError) as exc:
        raise InvalidEngineReplyError from exc


def _validate_history(items: object, parent: _Parent | None) -> frozenset[str]:
    """Only a newly inspected history can introduce client-submitted calls."""
    calls: set[str] = set(parent.calls) if parent else set()
    pending: set[str] = set(parent.pending) if parent else set()
    for item in items if isinstance(items, list) else ():
        if not isinstance(item, dict):
            continue
        if item.get("type") == "reasoning" and not _replayable_reasoning(item):
            raise GatewayPolicyError("unverified_reasoning")
        if item.get("type") not in ("function_call", "function_call_output"):
            continue
        call_id = item.get("call_id")
        if not isinstance(call_id, str) or not 1 <= len(call_id) <= 256:
            raise GatewayPolicyError("invalid_request")
        if item["type"] == "function_call":
            if parent or call_id in calls or len(calls) >= _MAX_CALLS:
                raise GatewayPolicyError("invalid_request")
            calls.add(call_id)
            pending.add(call_id)
        elif call_id in pending:
            pending.remove(call_id)
        else:
            raise GatewayPolicyError("invalid_request")
    if pending:
        raise GatewayPolicyError("invalid_request")
    return frozenset(calls)


def _merge_mappings(handler: StreamHandler, parent: _Parent | None) -> str | None:
    """Merge only after the shared inspector has validated this turn in isolation."""
    version = handler.request_stats.analysis.policy_version if handler.request_stats else None
    mappings = handler.reversal_map
    if parent:
        if parent.policy_version != version:
            raise GatewayPolicyError("invalid_request")
        for token, value in parent.mappings.items():
            if mappings.get(token, value) != value:
                raise InvalidEngineReplyError
        # A replayed root may restore only aliases present in its own inspection.
        # A provider-cached continuation still needs its parent's mappings.
        if not parent.history:
            mappings.update(parent.mappings)
            handler.reversal_entity_prefixes = placeholder_entity_prefixes(mappings)
    if (
        len(mappings) > _MAX_MAPPINGS
        or sum(len(k.encode()) + len(v.encode()) for k, v in mappings.items()) > _MAX_MAPPING_BYTES
    ):
        raise GatewayPolicyError("invalid_request")
    return version


class ConversationState:
    """Keep bounded evidence for sequential operations on one authenticated socket."""

    def __init__(self) -> None:
        """Start without any resolvable history."""
        self._parents: dict[str, _Parent] = {}
        self._seen: set[str] = set()

    def clear(self) -> None:
        """Drop all connection-local evidence on expiration or disconnect."""
        self._parents.clear()
        self._seen.clear()

    def _prune(self) -> None:
        now = time.monotonic()
        for key, parent in list(self._parents.items()):
            if parent.expires is not None and parent.expires <= now:
                del self._parents[key]

    async def prepare(
        self, handler: StreamHandler, payload: dict[str, object]
    ) -> ResponseOperation:
        """Resolve a parent into inspected history and bind the authorized target."""
        admission = handler.admission
        if (
            admission is None
            or model_profile(admission).request_kind != "responses"
            or payload.get("type") != "response.create"
            or {"stream", "stream_options", "background"} & payload.keys()
        ):
            raise GatewayPolicyError("unsupported_feature")
        model = payload.get("model")
        previous = payload.get("previous_response_id")
        stream_id = payload.get("stream_id")
        generate = payload.get("generate", True)
        if (
            not isinstance(model, str)
            or not isinstance(generate, bool)
            or (previous is not None and not isinstance(previous, str))
            or (stream_id is None and "stream_id" in payload)
            or (stream_id is not None and not isinstance(stream_id, str))
            or (stream_id is not None and not re.fullmatch(r"[A-Za-z0-9_.-]{1,256}", stream_id))
            or len(self._seen) >= _MAX_RESPONSE_IDS
        ):
            raise GatewayPolicyError("invalid_request")
        self._prune()
        scope = _scope(admission.resolve_model(model))
        parent = self._parents.get(previous) if previous is not None else None
        if previous is not None and (parent is None or parent.scope != scope):
            raise GatewayPolicyError("invalid_request")
        content = {key: value for key, value in payload.items() if key not in _WS_FIELDS}
        # Validate the delta against outstanding calls before adding trusted history.
        calls = _validate_history(content.get("input"), parent)
        replay = is_copilot(admission)
        replay_items = _replay(content, parent, generate=generate) if replay else 0
        # A tools/instructions-only warm-up can omit input. The shared parser
        # requires an input, so use empty text for inspection only.
        empty_warmup = not generate and ("input" not in content or content["input"] == [])
        if empty_warmup:
            content["input"] = ""
        session_id = parent.session_id if parent else secrets.token_hex(32)
        upstream = await inspect_websocket_request(
            handler,
            content,
            inherited_sources=list(parent.sources) if parent else [],
            session_id=session_id,
            stream_id=stream_id,
            replay_items=replay_items,
        )
        context = handler.request_context
        if (
            context is None
            or _scope(context) != scope
            or upstream.get("model") != context.resolved_model
        ):
            raise GatewayPolicyError("unsupported_reroute")
        version = _merge_mappings(handler, parent)
        if empty_warmup:
            upstream.pop("input")
            if "input" in payload:
                upstream["input"] = []
        fields = _WS_FIELDS - {"previous_response_id"} if replay else _WS_FIELDS
        upstream.update({key: payload[key] for key in fields if key in payload})
        return ResponseOperation(
            upstream,
            stream_id,
            generate,
            WebSocketResponseProcessor(
                handler, previous_response_id=None if replay else previous, generate=generate
            ),
            handler,
            self,
            _Parent(
                scope,
                session_id,
                version,
                tuple(handler.mcp_sources),
                handler.reversal_map.copy(),
                calls,
            ),
            replay,
        )

    def _commit(self, response_id: str, parent: _Parent) -> None:
        while len(self._parents) >= _MAX_PARENTS or (
            sum(len(p.history) for p in self._parents.values()) + len(parent.history)
            > _MAX_HISTORY_BYTES
        ):
            del self._parents[next(iter(self._parents))]
        self._parents[response_id] = parent


@dataclass(repr=False)
class ResponseOperation:
    """One inspected create and its correlated provider event stream."""

    payload: dict[str, object]
    stream_id: str | None
    generate: bool
    processor: WebSocketResponseProcessor
    _handler: StreamHandler
    _state: ConversationState
    _snapshot: _Parent
    _replay: bool
    _turn_output: dict[int, dict[str, Any]] = field(default_factory=dict)

    async def feed(self, payload: dict[str, object]) -> list[dict[str, object]]:
        """Validate routing separately from lineage and publish only completed turns."""
        event = payload.copy()
        if (
            self.processor.terminal
            or ("stream_id" in event and self.stream_id is None)
            or event.pop("stream_id", None) != self.stream_id
        ):
            raise InvalidEngineReplyError
        if not self.generate:
            _validate_warmup(event)
        if event.get("type") == "response.created":
            context = self._handler.request_context
            response = event.get("response")
            if (
                context is None
                or not isinstance(response, dict)
                or response.get("model") != context.resolved_model
            ):
                raise InvalidEngineReplyError
        # Capture before restoration mutates the item. Use it only after the stream
        # validates, including when the terminal omits already closed output items.
        if self._replay:
            self._remember_output(event)
        output = self.processor.feed(event, closed_items=self._turn_output)
        self._check_identifiers(event)
        if self.stream_id is not None:
            for item in output:
                item["stream_id"] = self.stream_id
        if self.processor.outcome == "completed":
            await self._complete(output)
        elif not self._replay and self.processor.outcome in ("failed", "error"):
            self._forget_missing_parent(event)
        return output

    def _remember_output(self, event: dict[str, object]) -> None:
        if event.get("type") == "response.output_item.done":
            index, item = event.get("output_index"), event.get("item")
            if isinstance(index, int) and isinstance(item, dict):
                self._turn_output[index] = deepcopy(item)

    def _check_identifiers(self, event: dict[str, object]) -> None:
        if event["type"] == "response.created":
            response_id = self.processor.response_id
            if not response_id or response_id in self._state._seen:
                raise InvalidEngineReplyError
            self._state._seen.add(response_id)
        if event["type"] == "response.output_item.added":
            item = event["item"]
            if isinstance(item, dict) and item.get("call_id") in self._snapshot.calls:
                raise InvalidEngineReplyError

    def _forget_missing_parent(self, event: dict[str, object]) -> None:
        response = event.get("response", event)
        error = response.get("error", event) if isinstance(response, dict) else None
        previous = self.payload.get("previous_response_id")
        if (
            isinstance(previous, str)
            and isinstance(error, dict)
            and error.get("code") == "previous_response_not_found"
        ):
            self._state._parents.pop(previous, None)

    async def _complete(self, output: list[dict[str, object]]) -> None:
        # A restored terminal batch must fit in full before issuing receipts,
        # committing its parent or allowing the client to act on any call.
        remaining = self._handler.max_response_bytes - self._handler.response_emitted_bytes
        for item in output:
            remaining -= len(encode_frame(item).encode())
            if remaining < 0:
                raise GatewayPolicyError("invalid_request")
        response_id = self.processor.response_id
        snapshot = self._snapshot
        pending = frozenset(self.processor.call_ids)
        if not response_id or len(snapshot.calls) + len(pending) > _MAX_CALLS:
            raise InvalidEngineReplyError
        if self._replay:
            history = _snapshot_history(self.payload, self._turn_output, generate=self.generate)
            if history is None:
                self._handler.progress("history", "dropped")
                if pending:
                    # Do not publish a function call whose result cannot be correlated.
                    raise InvalidEngineReplyError
                await self._handler.record_reasoning()
                return
            snapshot = replace(snapshot, history=history, expires=time.monotonic() + _HISTORY_TTL)
            if pending:
                _check_result_capacity(
                    snapshot, self.payload["model"], pending, self._handler.max_request_bytes
                )
        await self._handler.record_reasoning()
        self._state._commit(
            response_id,
            replace(snapshot, calls=snapshot.calls | pending, pending=pending),
        )


def _validate_warmup(event: dict[str, object]) -> None:
    response = event.get("response")
    if event.get("type") not in (
        "response.created",
        "response.in_progress",
        "response.completed",
        "response.failed",
        "response.incomplete",
        "error",
    ) or (isinstance(response, dict) and response.get("output")):
        raise InvalidEngineReplyError
