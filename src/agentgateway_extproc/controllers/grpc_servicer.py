"""Envoy ExternalProcessor gRPC controller with fail-closed handling."""

# ruff: noqa: BLE001

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass
from functools import partial
from typing import NoReturn, Protocol, cast, override
from uuid import uuid4

import grpc
import grpc.aio

from agentgateway_extproc.config.settings import Settings
from agentgateway_extproc.gen import ext_proc_pb2, ext_proc_pb2_grpc
from agentgateway_extproc.lib.docling import DoclingClient
from agentgateway_extproc.lib.engine.client import EngineClient
from agentgateway_extproc.lib.native_admission import (
    NATIVE_ADMISSION,
    NATIVE_ADMISSION_HEADER,
    NATIVE_NOT_FORWARDED,
    NATIVE_PROOF,
    NativeRequest,
    NativeRequestError,
)
from agentgateway_extproc.lib.notice.preferences import NoticePreferencesClient
from agentgateway_extproc.lib.operation_events import decision, failure_reason, http_decision
from agentgateway_extproc.lib.pipeline.diagnostics import (
    diagnostic_json,
    exception_diagnostic,
    exception_summary,
    safe_diagnostic,
    validation_details,
)
from agentgateway_extproc.lib.pipeline.mcp import McpProtocolError, McpUnsupportedFeatureError
from agentgateway_extproc.lib.pipeline.profiles import is_copilot
from agentgateway_extproc.lib.pipeline.request import immediate_response
from agentgateway_extproc.lib.pipeline.stream_handler import StreamHandler
from agentgateway_extproc.lib.rejections import annotate_rejection, log_limit_rejection
from agentgateway_extproc.metrics import active_streams, errors_total, response_failures_total
from agentgateway_extproc.models.admission import COPILOT_SUBSCRIPTION
from agentgateway_extproc.models.exceptions import (
    ContextForgeAccountRequiredError,
    EnginePolicyError,
    EngineUnavailableError,
    GatewayPolicyError,
    InvalidEngineReplyError,
    McpHttpError,
)

_logger = logging.getLogger(__name__)


class AbortContext(Protocol):
    """Describe the aio context operation needed for a committed stream failure."""

    async def abort(self, code: grpc.StatusCode, details: str = "") -> NoReturn:
        """Terminate the gRPC stream with a fixed safe status."""


@dataclass
class StreamPhase:
    """Track whether an upstream response can still become an ImmediateResponse."""

    response_headers_committed: bool = False
    received_response: bool = False
    rejection: str | None = None

    def observe(self, response: ext_proc_pb2.ProcessingResponse) -> None:
        """Mark the downstream response committed when its header acknowledgement is sent."""
        if response.HasField("response_headers"):
            self.response_headers_committed = True
        if response.HasField("immediate_response"):
            self.rejection = f"rejected_{response.immediate_response.status.code}"


class ExtProcServicer(ext_proc_pb2_grpc.ExternalProcessorServicer):
    """Create isolated stream handlers and never forward failed processing."""

    def __init__(
        self,
        client: EngineClient,
        settings: Settings | None = None,
        docling: DoclingClient | None = None,
        preferences_client: NoticePreferencesClient | None = None,
        *,
        gateway: str | None = None,
    ) -> None:
        """Store the shared engine client used by all streams."""
        self._client = client
        self._settings = settings or Settings()
        self._docling = docling
        self._preferences_client = preferences_client
        self._gateway = gateway
        self._active = 0
        self._buffered_bytes = 0
        self._native_body_units = 0

    @override
    async def Process(
        self, request_iterator: AsyncIterator[ext_proc_pb2.ProcessingRequest], context: object
    ) -> AsyncGenerator[ext_proc_pb2.ProcessingResponse, None]:
        """Process one Envoy bidirectional stream."""
        if self._gateway is not None:
            peer = cast(
                grpc.aio.ServicerContext[
                    ext_proc_pb2.ProcessingRequest, ext_proc_pb2.ProcessingResponse
                ],
                context,
            )
            if list(peer.auth_context().get("x509_common_name", ())) != [self._gateway.encode()]:
                decision(None, uuid4().hex, "admission", "invalid_peer", transport="http")
                await peer.abort(grpc.StatusCode.PERMISSION_DENIED, "Gateway certificate required")
        correlation_id = _initial_request_id(context)
        if self._active >= self._settings.grpc_maximum_concurrent_rpcs:
            yield await self._soft_overload(request_iterator, correlation_id)
            return
        self._active += 1
        try:
            first = await anext(request_iterator, None)
            processing = (
                self._process_native(first, request_iterator, correlation_id)
                if first is not None and NATIVE_ADMISSION in first.metadata_context.filter_metadata
                else self._process(
                    _request_messages(first, request_iterator), context, correlation_id
                )
            )
            del first
            async with aclosing(processing) as stream:
                async for response in stream:
                    yield response
        finally:
            self._active -= 1

    async def _soft_overload(
        self,
        requests: AsyncIterator[ext_proc_pb2.ProcessingRequest],
        correlation_id: str | None,
    ) -> ext_proc_pb2.ProcessingResponse:
        native_post = False
        if self._settings.native.enabled and correlation_id is not None:
            # The transport hard cap bounds these lookaheads. Never acknowledge
            # headers or request upload bytes while at the application limit.
            try:
                async with asyncio.timeout(1):
                    first = await anext(requests, None)
                if first is not None and NATIVE_ADMISSION in first.metadata_context.filter_metadata:
                    native = NativeRequest.from_headers(
                        first, correlation_id, self._settings.native
                    )
                    native_post = bool(native.media_type)
            except (TimeoutError, ValueError):
                pass
        return _overloaded(
            correlation_id,
            debug=self._settings.error_log_level == "debug",
            native_not_forwarded=native_post,
        )

    async def _process_native(
        self,
        first: ext_proc_pb2.ProcessingRequest,
        request_iterator: AsyncIterator[ext_proc_pb2.ProcessingRequest],
        correlation_id: str | None,
    ) -> AsyncGenerator[ext_proc_pb2.ProcessingResponse, None]:
        active_streams.inc()
        reserved = 0
        worker: asyncio.Task[bytes | None] | None = None
        try:
            native = NativeRequest.from_headers(first, correlation_id, self._settings.native)
            admission = first.metadata_context.filter_metadata[NATIVE_ADMISSION].SerializeToString(
                deterministic=True
            )
            del first
            headers = ext_proc_pb2.ProcessingResponse(
                request_headers=ext_proc_pb2.HeadersResponse()
            )
            if not native.media_type:
                headers.dynamic_metadata.update({NATIVE_PROOF: native.admission.proof()})
                yield headers
                return
            # Use the verified wire ceiling, even when Content-Length is absent.
            # Two Whisper uploads fit within the Pod's native body budget.
            units = (
                1
                if native.admission.operation_id == "audio-transcriptions"
                and 2 * native.admission.max_request_bytes
                <= self._settings.native.max_request_bytes
                else 2
            )
            if self._native_body_units + units > 2:
                yield _overloaded(correlation_id, native_not_forwarded=True)
                return
            self._native_body_units += units
            reserved = units
            yield headers
            body = await _native_body(
                admission, request_iterator, native.admission.max_request_bytes
            )
            worker = asyncio.create_task(asyncio.to_thread(native.validate_body, body))
            del body
            replacement = await asyncio.shield(worker)
            yield _native_body_response(native, replacement)
        except NativeRequestError as exc:
            yield immediate_response(
                exc.status,
                '{"error":{"code":"native_request_rejected","message":"Native request rejected"}}',
            )
        except Exception:
            errors_total.labels(type="processing").inc()
            yield immediate_response(
                503,
                '{"error":{"code":"native_processing_failed",'
                '"message":"Native processing failed"}}',
            )
        finally:
            if reserved:
                if worker is not None and not worker.done():
                    # The client may leave while the validator still owns the payload.
                    worker.add_done_callback(partial(self._native_finished, units=reserved))
                else:
                    self._native_body_units -= reserved
            active_streams.dec()

    def _native_finished(self, worker: asyncio.Task[bytes | None], *, units: int) -> None:
        if not worker.cancelled():
            worker.exception()
        self._native_body_units -= units

    def _reserve_body(self, request: ext_proc_pb2.ProcessingRequest) -> int | None:
        size = len(request.request_body.body) if request.HasField("request_body") else 0
        # Bound retained input before JSON/base64 decoding; Docling separately
        # admits one native conversion per Pod.
        if self._buffered_bytes + size > 4 * self._settings.max_request_bytes:
            return None
        self._buffered_bytes += size
        return size

    async def _process(
        self,
        request_iterator: AsyncIterator[ext_proc_pb2.ProcessingRequest],
        context: object,
        correlation_id: str | None,
    ) -> AsyncGenerator[ext_proc_pb2.ProcessingResponse, None]:
        active_streams.inc()
        handler = StreamHandler(
            self._client,
            self._settings,
            self._docling,
            self._preferences_client,
            correlation_id=correlation_id,
        )
        phase = StreamPhase()
        buffered_bytes = 0
        try:
            async for request in request_iterator:
                kind = request.WhichOneof("request") or "unknown"
                phase.received_response |= kind.startswith("response_")
                size = self._reserve_body(request)
                if size is None:
                    phase.rejection = "capacity_unavailable"
                    yield _overloaded(handler.correlation_id, debug=handler.debug_errors)
                    return
                buffered_bytes += size
                try:
                    outputs = await _handle_message(handler, request, kind)
                    if handler.request_processed:
                        self._buffered_bytes -= buffered_bytes
                        buffered_bytes = 0
                    for output in outputs:
                        self._annotate_rejection(handler, output)
                        phase.observe(output)
                        yield output
                except asyncio.CancelledError:
                    # The peer can no longer receive an immediate response.
                    # Teardown still clears the stream-local reversal state.
                    raise
                except Exception as exc:
                    phase.rejection = failure_reason(exc)
                    _record_dispatch_failure(handler, exc)
                    _log_committed_limit(handler, phase, exc)
                    # Current header values are available only for this failure, never retained.
                    input_data = (
                        {
                            item.key: [value, *re.split(r"[\s;=]+", value)]
                            for item in request.request_headers.headers.headers
                            if re.search(
                                r"authorization|api.?key|token|password|secret|cookie",
                                item.key,
                                re.I,
                            )
                            for value in [
                                item.raw_value.decode("utf-8", errors="replace") or item.value
                            ]
                        }
                        if request.HasField("request_headers")
                        else None
                    )
                    output = await _failure_for_phase(
                        context, phase, kind, exc, handler, input_data=input_data
                    )
                    self._annotate_rejection(handler, output, exc, input_data=input_data)
                    yield output
                    return
                if outputs and outputs[-1].HasField("immediate_response"):
                    return
            try:
                outputs = await _finish_stream(handler)
                for output in outputs:
                    self._annotate_rejection(handler, output)
                    phase.observe(output)
                    yield output
            except Exception as exc:
                phase.rejection = failure_reason(exc)
                _record_dispatch_failure(handler, exc)
                _log_committed_limit(handler, phase, exc)
                output = await _failure_for_phase(context, phase, "response_eof", exc, handler)
                self._annotate_rejection(handler, output, exc)
                yield output
        finally:
            http_decision(handler, response=phase.received_response, rejection=phase.rejection)
            handler.clear_sensitive_state()
            self._buffered_bytes -= buffered_bytes
            active_streams.dec()

    def _annotate_rejection(
        self,
        handler: StreamHandler,
        response: ext_proc_pb2.ProcessingResponse,
        error: Exception | None = None,
        *,
        input_data: object = None,
    ) -> None:
        if not response.HasField("immediate_response"):
            return
        limit = (
            error.limit
            if isinstance(error, (EnginePolicyError, InvalidEngineReplyError, GatewayPolicyError))
            else None
        )
        code = annotate_rejection(
            response,
            handler.correlation_id,
            limit=limit,
            model=handler.destination_policy is not None
            and handler.destination_policy.destination_kind == "model",
        )
        status = response.immediate_response.status.code
        parsed = json.loads(response.immediate_response.body)
        parsed["error"]["message"] = json.loads(
            safe_diagnostic(parsed["error"]["message"], handler, error, input_data=input_data)
        )
        if handler.debug_errors:
            detail = (
                exception_diagnostic(error, handler, input_data=input_data)
                if error is not None
                else f"rejection code={code}; http.status={status}"
            )
            parsed["error"]["message"] += (
                f". Diagnostics: {detail}; request_id={handler.correlation_id}"
            )
        response.immediate_response.body = json.dumps(parsed, ensure_ascii=True)
        _logger.error(
            "gateway rejection request_id=%s http.status=%d reason=%s",
            handler.correlation_id,
            status,
            code,
        )
        if handler.admission is not None:
            error_body = json.loads(response.immediate_response.body).get("error", {})
            admission = handler.admission.request_context
            context = handler.request_context
            model = "unresolved"
            if context is not None:
                # Subscription wire models are caller input, potentially not yet inspected.
                model = (
                    COPILOT_SUBSCRIPTION
                    if context.destination_id == COPILOT_SUBSCRIPTION
                    else context.resolved_model
                )
            _logger.warning(
                "gateway rejection request_id=%s binding_id=%s provider_id=%s profile=%s "
                "model=%s phase=%s http.status=%d reason=%s param=%s",
                handler.correlation_id,
                admission.binding_id,
                admission.provider_id or "none",
                admission.protocol_profile,
                model,
                "provider_response" if handler.response_started else "request_admission",
                status,
                code,
                error_body.get("param", "none")
                if code in {"provider_unsupported_parameter", "provider_stream_required"}
                else "none",
            )


async def _request_messages(
    first: ext_proc_pb2.ProcessingRequest | None,
    remaining: AsyncIterator[ext_proc_pb2.ProcessingRequest],
) -> AsyncIterator[ext_proc_pb2.ProcessingRequest]:
    if first is not None:
        yield first
        del first
    async for request in remaining:
        yield request


async def _native_body(
    admission: bytes,
    remaining: AsyncIterator[ext_proc_pb2.ProcessingRequest],
    maximum: int,
) -> bytes:
    pending = bytearray()
    async for message in remaining:
        metadata = message.metadata_context.filter_metadata
        if not message.HasField("request_body") or message.observability_mode:
            raise NativeRequestError(403)
        content = message.request_body.body
        terminal = message.request_body.end_of_stream
        # AgentGateway can omit all metadata on an empty marker after a buffered
        # body with skipped HTTP trailers. Every content-bearing callback stays bound.
        empty_terminal = terminal and not content and pending and not metadata
        if not empty_terminal and (
            NATIVE_ADMISSION not in metadata
            or metadata[NATIVE_ADMISSION].SerializeToString(deterministic=True) != admission
        ):
            raise NativeRequestError(403)
        if len(pending) + len(content) > maximum:
            raise NativeRequestError(413)
        if terminal:
            return b"".join((pending, content)) if pending else content
        pending.extend(content)
    raise NativeRequestError()


def _native_body_response(
    native: NativeRequest, replacement: bytes | None
) -> ext_proc_pb2.ProcessingResponse:
    response = ext_proc_pb2.ProcessingResponse(request_body=ext_proc_pb2.BodyResponse())
    if replacement is not None:
        if len(replacement) > native.admission.max_request_bytes:
            raise NativeRequestError(413)
        mutation = response.request_body.response
        mutation.body_mutation.body = replacement
        mutation.header_mutation.set_headers.add(
            header={"key": "content-length", "value": str(len(replacement))}, append_action=2
        )
    response.dynamic_metadata.update({NATIVE_PROOF: native.admission.proof()})
    return response


def _initial_request_id(context: object) -> str | None:
    """Read only a single bounded gateway correlation value from gRPC stream metadata."""
    metadata = getattr(context, "invocation_metadata", None)
    if not callable(metadata):
        return None
    values = [value for key, value in metadata() if key == "x-request-id"]
    if (
        len(values) == 1
        and isinstance(values[0], str)
        and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", values[0])
    ):
        return values[0]
    return None


def _log_committed_limit(handler: StreamHandler, phase: StreamPhase, exc: Exception) -> None:
    if (
        phase.response_headers_committed
        and isinstance(exc, (EnginePolicyError, InvalidEngineReplyError))
        and exc.limit is not None
    ):
        log_limit_rejection(handler.correlation_id, exc.limit)


def _overloaded(
    correlation_id: str | None = None, *, debug: bool = False, native_not_forwarded: bool = False
) -> ext_proc_pb2.ProcessingResponse:
    """Reject before forwarding any request or unprocessed response content."""
    errors_total.labels(type="overloaded").inc()
    response = immediate_response(
        503,
        '{"error":{"message":"processor busy","code":"capacity_unavailable","retryable":true}}',
    )
    correlation_id = correlation_id or uuid4().hex
    annotate_rejection(response, correlation_id)
    if debug:
        parsed = json.loads(response.immediate_response.body)
        parsed["error"]["message"] += (
            f": capacity_unavailable; concurrency or buffer capacity exhausted; "
            f"retry after 1 second; request_id={correlation_id}"
        )
        response.immediate_response.body = json.dumps(parsed)
    _logger.error(
        "gateway rejection request_id=%s http.status=503 reason=capacity_unavailable",
        correlation_id,
    )
    response.immediate_response.headers.set_headers.add(
        header={"key": "retry-after", "value": "1"}, append_action=2
    )
    if native_not_forwarded:
        response.immediate_response.headers.set_headers.add(
            header={"key": NATIVE_ADMISSION_HEADER, "value": NATIVE_NOT_FORWARDED}, append_action=2
        )
    return response


def _ordered_response(
    handler: StreamHandler, response: ext_proc_pb2.ProcessingResponse
) -> tuple[ext_proc_pb2.ProcessingResponse, ...]:
    """Emit a deferred JSON header acknowledgement before its validated body."""
    if response.HasField("response_body"):
        headers = handler.pop_pending_response_headers()
        if headers is not None:
            return headers, response
    return (response,)


async def _finish_stream(handler: StreamHandler) -> tuple[ext_proc_pb2.ProcessingResponse, ...]:
    """Finalize an incomplete request or flush a normal response iterator EOF."""
    incomplete_request = handler.finish_request()
    if incomplete_request is not None:
        return (incomplete_request,)
    final_body = await handler.finish_response()
    if final_body is None:
        return ()
    return _ordered_response(handler, final_body)


async def _handle_message(
    handler: StreamHandler,
    request: ext_proc_pb2.ProcessingRequest,
    kind: str,
) -> tuple[ext_proc_pb2.ProcessingResponse, ...]:
    """Handle one input while preserving full-duplex headers-body-trailers order."""
    expected_response = {
        "request_headers": "request_headers",
        "request_body": "request_body",
        "request_trailers": "request_trailers",
    }.get(kind)
    if expected_response is not None:
        response = await handler.handle(request)
        if response is None or response.WhichOneof("response") not in {
            expected_response,
            "immediate_response",
        }:
            raise ValueError("request phase produced a mismatched response")  # noqa: TRY003
        return (response,)

    outputs: list[ext_proc_pb2.ProcessingResponse] = []
    # handle() validates admission before any trailer-triggered output is flushed.
    response = await handler.handle(request)
    if kind == "response_trailers":
        final_body = await handler.finish_response()
        if final_body is not None:
            outputs.extend(_ordered_response(handler, final_body))
            if final_body.HasField("immediate_response"):
                return tuple(outputs)
    if response is not None:
        outputs.extend(_ordered_response(handler, response))
    return tuple(outputs)


def _failure_response(
    phase: str, exc: Exception, handler: StreamHandler, *, input_data: object = None
) -> ext_proc_pb2.ProcessingResponse:
    """Record only bounded response failure context and fail the stream closed."""
    _record_failure(phase, exc, handler, input_data=input_data)
    if isinstance(exc, GatewayPolicyError):
        return immediate_response(
            exc.status_code,
            json.dumps(
                {"error": {"code": exc.code, "message": exc.message, "retryable": exc.retryable}},
                separators=(",", ":"),
            ),
        )
    if isinstance(exc, ContextForgeAccountRequiredError):
        return immediate_response(
            403,
            '{"error":{"code":"contextforge_account_required",'
            '"message":"A verified account email is required. '
            'Connect your ContextForge account."}}',
        )
    if isinstance(exc, McpUnsupportedFeatureError):
        return immediate_response(400, exc.body)
    if isinstance(exc, McpHttpError):
        response = immediate_response(exc.status_code, '{"error":"MCP HTTP request failed"}')
        for key, value in exc.headers.items():
            response.immediate_response.headers.set_headers.add(
                header={"key": key, "value": value}, append_action=2
            )
        return response
    if isinstance(exc, EnginePolicyError):
        body = json.dumps(
            {
                "error": {
                    "message": exc.message,
                    "type": "pii_engine_error",
                    "param": None,
                    "code": exc.code,
                    "retryable": exc.retryable,
                }
            },
            ensure_ascii=True,
            separators=(",", ":"),
        )
        return immediate_response(exc.status_code, body)
    if handler.admission is not None and is_copilot(handler.admission):
        return immediate_response(503, '{"error":"Copilot inspection failed"}')
    return immediate_response(
        503,
        json.dumps(
            {
                "error": f"Processing failed: {failure_reason(exc)} ({exception_summary(exc)}); "
                f"request_id={handler.correlation_id}"
            }
        ),
    )


async def _failure_for_phase(
    context: object,
    state: StreamPhase,
    phase: str,
    exc: Exception,
    handler: StreamHandler,
    *,
    input_data: object = None,
) -> ext_proc_pb2.ProcessingResponse:
    """Return a precommit local reply or abort a response already committed downstream."""
    if state.response_headers_committed:
        await _abort_stream(context, phase, exc, handler, input_data=input_data)
    return _failure_response(phase, exc, handler, input_data=input_data)


async def _abort_stream(
    context: object,
    phase: str,
    exc: Exception,
    handler: StreamHandler,
    *,
    input_data: object = None,
) -> NoReturn:
    """Abort a response whose headers have already been committed downstream."""
    _record_failure(phase, exc, handler, input_data=input_data)
    grpc_context = cast(AbortContext, context)
    detail = f"response processing failed closed; request_id={handler.correlation_id}"
    if handler.debug_errors:
        detail += "; " + exception_diagnostic(exc, handler, input_data=input_data)
    await grpc_context.abort(grpc.StatusCode.INTERNAL, detail)


def _record_failure(
    phase: str, exc: Exception, handler: StreamHandler, *, input_data: object = None
) -> None:
    """Keep normal logs concise; DEBUG adds full request and failure context."""
    reason = failure_reason(exc)
    errors_total.labels(type="processing").inc()
    if phase in {"response_headers", "response_body", "response_trailers", "response_eof"}:
        response_failures_total.labels(phase=phase, reason=reason).inc()
    _logger.error(
        "ext_proc processing failed closed request_id=%s binding_id=%s phase=%s reason=%s "
        "error=%s diagnostics=%s",
        handler.correlation_id,
        handler.admission.request_context.binding_id if handler.admission else "unresolved",
        phase,
        reason,
        type(exc).__name__,
        exception_diagnostic(exc, handler, stack=True, input_data=input_data),
    )
    if handler.debug_logging and _logger.isEnabledFor(logging.DEBUG):
        _logger.debug(
            "ext_proc failure diagnostics request_id=%s phase=%s details=%s request=%s",
            handler.correlation_id,
            phase,
            diagnostic_json(
                {
                    "validation": validation_details(exc),
                    "response": handler.failed_response,
                    "headers": handler.request_headers,
                },
            ),
            handler.request_diagnostic,
        )


def _record_dispatch_failure(handler: StreamHandler, exc: Exception) -> None:
    """Classify failures without request-derived metric labels."""
    if isinstance(exc, McpHttpError):
        return
    if isinstance(exc, McpProtocolError):
        handler.record_dispatch("protocol_failure")
    elif (
        isinstance(exc, (EngineUnavailableError, InvalidEngineReplyError))
        or handler.response_api_kind == "mcp"
    ):
        handler.record_dispatch("transport_failure")
