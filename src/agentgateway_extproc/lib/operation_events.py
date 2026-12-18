"""Restricted decision logs and dispatched WebSocket usage, never protocol payloads."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from uuid import uuid4

from agentgateway_extproc.models.exceptions import (
    EnginePolicyError,
    EngineUnavailableError,
    GatewayPolicyError,
    InvalidEngineReplyError,
    InvalidReversalError,
    TrustedMetadataError,
)

if TYPE_CHECKING:
    from agentgateway_extproc.lib.pipeline.conversation import ResponseOperation
    from agentgateway_extproc.lib.pipeline.stream_handler import StreamHandler
    from agentgateway_extproc.lib.websocket_admission import WebSocketConnection
    from agentgateway_extproc.models.admission import AdmissionContext, RequestContext

_log = logging.getLogger(__name__)
_DIMENSIONS = {
    "principal_id",
    "identity_source",
    "identity_assurance",
    "identity_mode",
    "credential_id",
    "credential_kind",
    "entry_mode",
    "provider_id",
    "binding_id",
    "destination_kind",
    "destination_id",
    "protocol_profile",
    "operation_id",
    "provider_credential_source",
    "policy_revision",
}


def configure_events() -> None:
    """Write one raw JSON object per line for the existing Fluent Bit parser."""
    _log.handlers = [logging.StreamHandler()]
    _log.propagate = False
    _log.setLevel(logging.INFO)


def decision(
    context: AdmissionContext | None,
    request_id: str,
    stage: str,
    outcome: str,
    *,
    transport: str = "websocket",
    dispatched: bool | None = False,
    operation_id: str | None = None,
    result: str | None = None,
    inspection: str | None = None,
) -> None:
    """Record a bounded decision without promoting it to inference usage."""
    fields = context.model_dump(include=_DIMENSIONS, exclude_none=True) if context else {}
    if operation_id:
        fields["id"] = operation_id
    if inspection:
        fields["inspection"] = inspection
    if result and context and context.destination_kind == "model":
        fields["studio_inspection"] = _inspection(context, transport, result, operation_id)
    _log.info(
        json.dumps(
            {
                "event": "inspection_decision",
                "stage": stage,
                "outcome": outcome,
                "request_id": request_id,
                "transport": transport,
                "dispatched": dispatched,
                **fields,
            },
            separators=(",", ":"),
        )
    )


def _inspection(
    context: AdmissionContext, transport: str, outcome: str, execution_id: str | None = None
) -> dict[str, object]:
    # A decision is not a usage event. Do not copy raw input model names,
    # connection identifiers, reasons or token counters into Studio.
    return {
        "version": 1,
        "id": execution_id or str(uuid4()),
        "occurred_at": datetime.now(UTC).isoformat(),
        "dimensions": {
            **context.model_dump(include=_DIMENSIONS, exclude_none=True),
            "transport": transport,
        },
        "outcome": outcome,
    }


def _inspection_action(handler: StreamHandler) -> str:
    if handler.policy_blocked:
        return "denied"
    stats = handler.request_stats
    if stats is None:
        return "unknown"
    return "masked" if any(row.transformed_count for row in stats.report.rows) else "allowed"


def http_decision(handler: StreamHandler, *, response: bool, rejection: str | None) -> None:
    """Finalize one inspection without inferring provider dispatch or client receipt."""
    context = handler.request_context or (
        handler.admission.request_context if handler.admission else None
    )
    if not response:
        if not rejection:
            return
        stage, result = "inspection", "blocked"
        if handler.policy_blocked:
            rejection = "policy_block"
    elif context is None or context.destination_kind != "model":
        if not rejection:
            return
        stage, result = "provider_response", "interrupted"
    elif 400 <= handler.response_status <= 599:
        stage, result = "provider_response", "failed"
    elif rejection or not handler.response_processed:
        stage, result = "stream_aborted", "interrupted"
    else:
        # The profile processor only marks a response processed after its
        # terminal and output validation. It cannot observe the downstream hop.
        stage = "provider_response"
        result = "incomplete" if handler.response_incomplete else "validated"
    sse = handler.response_format == "sse" or handler.expected_response_format == "sse"
    decision(
        context,
        handler.correlation_id,
        stage,
        rejection or result,
        transport="sse" if sse else "http",
        dispatched=None if response else False,
        result=result,
        inspection=_inspection_action(handler),
    )


def failure_reason(exc: Exception) -> str:
    """Keep arbitrary remote errors, parser details and exception text out of audit."""
    if isinstance(exc, GatewayPolicyError):
        return exc.code
    if isinstance(exc, EnginePolicyError):
        return f"engine_{exc.code}"
    if isinstance(exc, InvalidReversalError):
        return "invalid_reversal"
    if isinstance(exc, InvalidEngineReplyError):
        return "invalid_engine_reply"
    if isinstance(exc, EngineUnavailableError):
        return "engine_unavailable"
    if isinstance(exc, TrustedMetadataError):
        return "invalid_metadata"
    if isinstance(exc, (UnicodeError, ValueError)):
        return "invalid_data"
    return "internal"


def _counters(usage: dict[str, object] | None) -> dict[str, int]:
    if usage is None:
        return {}
    values = {key: usage.get(key) for key in ("input_tokens", "output_tokens", "total_tokens")}
    details = usage.get("input_tokens_details")
    if isinstance(details, dict):
        values["cache_read_tokens"] = details.get("cached_tokens")
        values["cache_write_tokens"] = details.get("cache_write_tokens")
    # Preserve missing counters. Only integers exactly representable through Lua are portable.
    return {k: v for k, v in values.items() if type(v) is int and 0 <= v < 2**53}


def _consistent(counts: dict[str, int]) -> bool:
    cached = counts.get("cache_read_tokens", 0) + counts.get("cache_write_tokens", 0)
    if cached > counts.get("input_tokens", cached):
        return False
    minimum = counts.get("input_tokens", cached) + counts.get("output_tokens", 0)
    total = counts.get("total_tokens", minimum)
    if "input_tokens" in counts and "output_tokens" in counts:
        return total == minimum
    return total >= minimum


@dataclass
class SocketAttempt:
    """One local execution, finalized once by its session even on cancellation."""

    started: float = field(default_factory=time.monotonic)
    occurred_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    stage: str = "revalidation"
    reason: str = "interrupted"
    dispatched: bool | None = False
    validation: str = "unknown"
    delivery: str = "unknown"
    generate: bool = True

    def reject_response(self, handler: StreamHandler) -> None:
        """A locally rejected stream does not cancel an earlier dispatch."""
        self.reason = "validation_failed"
        self.validation = "rejected"
        self.delivery = "partial" if handler.response_emitted_bytes else "withheld"

    def finish(
        self,
        connection: WebSocketConnection,
        handler: StreamHandler,
        operation: ResponseOperation | None,
    ) -> None:
        """Only an actual create on the provider socket may enter the usage stream."""
        admission = connection.envelope.request_context
        context = handler.request_context
        audit: dict[str, object] = {
            "event": "websocket_operation",
            "id": handler.correlation_id,
            "request_id": admission.request_id,
            "stage": self.stage,
            "outcome": self.reason,
            "dispatched": self.dispatched,
            "transport": "websocket",
            **(context or admission).model_dump(include=_DIMENSIONS, exclude_none=True),
        }
        audit["inspection"] = _inspection_action(handler)
        if handler.policy_blocked:
            audit["outcome"] = "policy_block"
        if self.dispatched is False and self.generate:
            audit["studio_inspection"] = _inspection(
                context or admission, "websocket", "blocked", handler.correlation_id
            )
        elif self.dispatched and operation is not None and context is not None:
            if operation.generate:
                audit["studio_websocket"] = self._usage(
                    connection, context, handler.correlation_id, operation
                )
            else:
                audit["stage"] = "warmup"
        _log.info(json.dumps(audit, separators=(",", ":")))

    def _usage(
        self,
        connection: WebSocketConnection,
        context: RequestContext,
        execution_id: str,
        operation: ResponseOperation,
    ) -> dict[str, object]:
        dimensions = context.model_dump(
            include=_DIMENSIONS
            | {
                "requested_model",
                "resolved_model",
                "billing_classification",
            },
            exclude_none=True,
        )
        dimensions.update(
            transport="websocket",
            destination_id=context.dispatch_destination_id,
            binding_id=context.dispatch_binding_id,
            model=context.resolved_model,
        )
        if connection.app_id:
            dimensions["app_id"] = connection.app_id
        if connection.subscription and context.provider_credential_source == "override":
            dimensions["billing_classification"] = "subscription"
        outcome = operation.processor.outcome or operation.processor.reported_outcome or "unknown"
        if outcome == "error":
            outcome = "failed"
        counters = _counters(operation.processor.usage)
        evidence = "unavailable"
        if counters:
            valid = self.validation == "accepted" and _consistent(counters)
            evidence = "validated" if valid else "unvalidated"
        return {
            "version": 1,
            "id": execution_id,
            "occurred_at": self.occurred_at,
            "dimensions": dimensions,
            "provider_outcome": outcome,
            "validation": self.validation,
            "delivery": self.delivery,
            "usage_evidence": evidence,
            "duration_ms": int((time.monotonic() - self.started) * 1000),
            **counters,
        }
