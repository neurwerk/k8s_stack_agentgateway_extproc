"""Verified Responses continuations for one dedicated upstream connection."""

from __future__ import annotations

import re
import secrets
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from agentgateway_extproc.lib.masking.reversal import placeholder_entity_prefixes
from agentgateway_extproc.lib.pipeline.profiles import model_profile
from agentgateway_extproc.lib.pipeline.reasoning import reasoning_scope
from agentgateway_extproc.lib.pipeline.request import inspect_websocket_request
from agentgateway_extproc.lib.pipeline.response import WebSocketResponseProcessor
from agentgateway_extproc.models.exceptions import GatewayPolicyError, InvalidEngineReplyError

if TYPE_CHECKING:
    from agentgateway_extproc.lib.pipeline.stream_handler import StreamHandler
    from agentgateway_extproc.models.admission import RequestContext

_MAX_PARENTS = 16
_MAX_RESPONSE_IDS = 4096
_MAX_CALLS = 1024
_MAX_MAPPINGS = 2048
_MAX_MAPPING_BYTES = 256 * 1024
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


def _validate_reasoning(item: dict[str, object]) -> None:
    """Require readable content or encrypted data checked by the shared receipt verifier."""
    encrypted = item.get("encrypted_content")
    if isinstance(encrypted, str) and encrypted.strip():
        return
    for field in ("summary", "content"):
        parts = item.get(field)
        if isinstance(parts, list):
            for part in parts:
                text = part.get("text") if isinstance(part, dict) else None
                if isinstance(text, str) and text.strip():
                    return
    raise GatewayPolicyError("unverified_reasoning")


def _validate_history(items: object, parent: _Parent | None) -> frozenset[str]:
    """Only a newly inspected history can introduce client-submitted calls."""
    calls: set[str] = set(parent.calls) if parent else set()
    pending: set[str] = set(parent.pending) if parent else set()
    for item in items if isinstance(items, list) else ():
        if not isinstance(item, dict):
            continue
        if item.get("type") == "reasoning":
            _validate_reasoning(item)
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
        mappings.update(parent.mappings)
        handler.reversal_entity_prefixes = placeholder_entity_prefixes(mappings)
    if (
        len(mappings) > _MAX_MAPPINGS
        or sum(len(k.encode()) + len(v.encode()) for k, v in mappings.items()) > _MAX_MAPPING_BYTES
    ):
        raise GatewayPolicyError("invalid_request")
    return version


class ConversationState:
    """Keep bounded snapshots, never request bodies, across sequential operations."""

    def __init__(self) -> None:
        """Start without any resolvable history."""
        self._parents: dict[str, _Parent] = {}
        self._seen: set[str] = set()

    def clear(self) -> None:
        """Drop all connection-local evidence on expiration or disconnect."""
        self._parents.clear()
        self._seen.clear()

    async def prepare(
        self, handler: StreamHandler, payload: dict[str, object]
    ) -> ResponseOperation:
        """Validate the envelope, inspect new content and bind the authorized target."""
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
        scope = _scope(admission.resolve_model(model))
        parent = self._parents.get(previous) if previous is not None else None
        if previous is not None and (parent is None or parent.scope != scope):
            raise GatewayPolicyError("invalid_request")
        calls = _validate_history(payload.get("input"), parent)
        content = {key: value for key, value in payload.items() if key not in _WS_FIELDS}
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
        upstream.update({key: payload[key] for key in _WS_FIELDS if key in payload})
        return ResponseOperation(
            upstream,
            stream_id,
            generate,
            WebSocketResponseProcessor(handler, previous_response_id=previous),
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
        )

    def _commit(self, response_id: str, parent: _Parent) -> None:
        if len(self._parents) >= _MAX_PARENTS:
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
        output = self.processor.feed(event)
        self._check_identifiers(event)
        if self.processor.outcome == "completed":
            await self._complete()
        elif self.processor.outcome in ("failed", "error"):
            self._forget_missing_parent(event)
        if self.stream_id is not None:
            for item in output:
                item["stream_id"] = self.stream_id
        return output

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

    async def _complete(self) -> None:
        response_id = self.processor.response_id
        snapshot = self._snapshot
        pending = frozenset(self.processor.call_ids)
        if not response_id or len(snapshot.calls) + len(pending) > _MAX_CALLS:
            raise InvalidEngineReplyError
        self._handler.response_processed = True
        await self._handler._record_reasoning()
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
