"""Content-free admission audits and individual Responses WebSocket accounting."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from agentgateway_extproc.lib.pipeline.response import _response_usage
from agentgateway_extproc.models.exceptions import InvalidReversalError

if TYPE_CHECKING:
    from agentgateway_extproc.lib.pipeline.conversation import ResponseOperation
    from agentgateway_extproc.lib.pipeline.stream_handler import StreamHandler
    from agentgateway_extproc.models.admission import MissingGrantError

_log = logging.getLogger(__name__)
_TERMINALS = {"completed", "incomplete", "failed"}
_DIMENSIONS = {
    "principal_id",
    "credential_id",
    "credential_kind",
    "entry_mode",
    "provider_id",
    "destination_kind",
    "protocol_profile",
    "operation_id",
    "provider_credential_source",
    "policy_revision",
    "requested_model",
    "resolved_model",
    "billing_classification",
}


def configure_events() -> None:
    """Write raw JSON lines without the application's log prefix or a second copy."""
    _log.handlers = [logging.StreamHandler()]
    _log.propagate = False
    _log.setLevel(logging.INFO)


def _emit(event: str, **fields: object) -> None:
    _log.info(json.dumps({"event": event, **fields}, separators=(",", ":")))


def grant_denial(
    handler: StreamHandler, error: MissingGrantError, transport: Literal["http", "websocket"]
) -> None:
    """Attribute a rejected invocation from verified admission, without a usage record."""
    if handler.admission is None:
        return
    context = handler.admission.request_context
    audit = context.model_dump(
        include={
            "principal_id",
            "credential_id",
            "credential_kind",
            "entry_mode",
            "binding_id",
            "provider_id",
            "destination_kind",
            "protocol_profile",
            "operation_id",
            "policy_revision",
        },
        exclude_none=True,
    )
    audit.update(
        request_id=handler.correlation_id,
        transport=transport,
        destination_id=error.destination_id,
        decision=error.code,
        stage="request_admission",
    )
    _emit("grant_denial", grant_denial=audit)


def _counters(value: object) -> dict[str, int]:
    # Apply the same consistency rules to every profile for accounting only.
    try:
        usage = _response_usage(value, check_totals=True)
    except InvalidReversalError:
        return {}
    if not usage:
        return {}
    values = {key: usage.get(key) for key in ("input_tokens", "output_tokens", "total_tokens")}
    inputs = usage.get("input_tokens_details")
    if isinstance(inputs, dict):
        values["cache_read_tokens"] = inputs.get("cached_tokens")
        values["cache_write_tokens"] = inputs.get("cache_write_tokens")
    outputs = usage.get("output_tokens_details")
    if isinstance(outputs, dict):
        values["reasoning_tokens"] = outputs.get("reasoning_tokens")
    # Reject the entire snapshot if Fluent Bit's Lua numbers would lose precision.
    counts = {key: count for key, count in values.items() if type(count) is int}
    return counts if all(count < 2**53 for count in counts.values()) else {}


@dataclass
class SocketAttempt:
    """Track validation independently of the subsequent client writes."""

    id: str = field(default_factory=lambda: str(uuid4()))
    started: float = field(default_factory=time.monotonic)
    occurred_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    validation: Literal["unknown", "accepted", "rejected"] = "unknown"
    counters: dict[str, int] = field(default_factory=dict)

    def accept(self, outcome: str, response: object) -> None:
        """Only the validated terminal's own usage can establish token counts."""
        self.validation = "accepted"
        if outcome in _TERMINALS and isinstance(response, dict):
            self.counters = _counters(response.get("usage"))

    def finish(
        self, app_id: str | None, handler: StreamHandler, operation: ResponseOperation | None
    ) -> None:
        """Emit once for a written generation, even when the client disconnected."""
        context = handler.request_context
        if operation is None:
            _emit("inspection_decision", transport="websocket", id=self.id, outcome="not_written")
            return
        if not operation.generate or context is None:
            return
        dimensions = context.model_dump(include=_DIMENSIONS, exclude_none=True)
        dimensions.update(
            transport="websocket",
            destination_id=context.dispatch_destination_id,
            binding_id=context.dispatch_binding_id,
            model=context.resolved_model,
        )
        if app_id:
            dimensions["app_id"] = app_id
        outcome = operation.processor.outcome
        if outcome not in _TERMINALS:
            outcome = "failed" if outcome == "error" else "unknown"
        if handler.response_processed:
            delivery = "written"
        elif handler.response_emitted_bytes:
            delivery = "partial"
        else:
            delivery = "withheld" if self.validation != "unknown" else "unknown"
        record = {
            "version": 1,
            "id": self.id,
            "occurred_at": self.occurred_at,
            "dimensions": dimensions,
            "provider_outcome": outcome,
            "validation": self.validation,
            "delivery": delivery,
            "usage_evidence": "validated" if self.counters else "unavailable",
            "duration_ms": int((time.monotonic() - self.started) * 1000),
            **self.counters,
        }
        _emit("websocket_operation", studio_websocket=record)
