"""Private HTTP/1.1 listener for inspected, sequential Responses operations."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from contextlib import suppress
from functools import partial
from typing import cast, override

import aiohttp
from aiohttp import web

from agentgateway_extproc.config.settings import MAX_REQUEST_BYTES, Settings
from agentgateway_extproc.lib.docling import DoclingClient
from agentgateway_extproc.lib.engine.client import EngineClient
from agentgateway_extproc.lib.http import create_mtls_context, create_session
from agentgateway_extproc.lib.json_limits import strict_json_loads
from agentgateway_extproc.lib.notice.preferences import NoticePreferencesClient
from agentgateway_extproc.lib.operation_events import SocketAttempt, grant_denial
from agentgateway_extproc.lib.pipeline.conversation import (
    ConversationState,
    ResponseOperation,
    encode_frame,
)
from agentgateway_extproc.lib.pipeline.stream_handler import StreamHandler
from agentgateway_extproc.lib.request_capture import capture_input
from agentgateway_extproc.lib.websocket_admission import WebSocketAdmission
from agentgateway_extproc.metrics import active_websocket_operations, active_websockets
from agentgateway_extproc.models.admission import MissingGrantError
from agentgateway_extproc.models.exceptions import GatewayPolicyError

_ERROR = {
    "type": "error",
    "error": {
        "type": "gateway_error",
        "code": "operation_rejected",
        "message": "Request rejected.",
    },
}


def _decode(text: str) -> dict[str, object]:
    value = strict_json_loads(text)
    if not isinstance(value, dict):
        raise GatewayPolicyError("invalid_request")
    return cast(dict[str, object], value)


def _encode(value: dict[str, object], limit: int) -> str:
    text = encode_frame(value)
    if len(text.encode()) > limit:
        raise GatewayPolicyError("invalid_request")
    return text


class _UpgradeProtocol(web.RequestHandler):
    @override
    def handle_error(
        self,
        request: web.BaseRequest,
        status: int = 500,
        exc: BaseException | None = None,
        message: str | None = None,
    ) -> web.StreamResponse:
        # Parser errors bypass application handlers and may quote credential bytes.
        response = web.json_response(_ERROR, status=status)
        response.force_close()
        return response


class _UpgradeServer(web.Server):
    @override
    def __call__(self) -> web.RequestHandler:
        silent = logging.Logger(__name__)
        silent.disabled = True
        return _UpgradeProtocol(
            self,
            loop=asyncio.get_running_loop(),
            logger=silent,
            access_log=silent,
            max_headers=32,
            max_field_size=64 * 1024 + len("x-neurwerk-ws-context: "),
        )


class WebSocketListener:
    """Own admission, capacity and the dedicated upstream pool for one process."""

    def __init__(
        self,
        settings: Settings,
        client: EngineClient,
        docling: DoclingClient,
        preferences: NoticePreferencesClient,
    ) -> None:
        """Share processing clients and content-free progress with gRPC."""
        self.settings = settings.model_copy(
            update={
                "error_log_level": "info",
                "max_request_bytes": min(MAX_REQUEST_BYTES, settings.max_request_bytes),
            }
        )
        self.client = client
        self.docling = docling
        self.preferences = preferences
        tls = (
            create_mtls_context(settings.engine)
            if settings.websocket.gateway_url.startswith("wss://")
            else True
        )
        self.admission = WebSocketAdmission(
            settings.websocket, tls=tls, profiles=settings.client_profiles
        )
        self.pool = create_session(10, tls=tls, limit=settings.websocket.max_connections)
        self.operations = asyncio.Semaphore(settings.websocket.max_concurrent_operations)
        self.ready = False
        self._connections: set[_Session] = set()
        server = _UpgradeServer(
            self._accept, request_factory=partial(web.Request, loop=asyncio.get_running_loop())
        )
        self._runner = web.ServerRunner(server, shutdown_timeout=2)

    async def start(self) -> None:
        """Expose the listener only after the admission service is initialized."""
        await self.admission.check_projection()
        await self._runner.setup()
        await web.TCPSite(self._runner, "0.0.0.0", self.settings.websocket.port).start()
        self.ready = True

    async def drain(self) -> None:
        """Stop upgrades and new operations, then bound outstanding work."""
        self.ready = False
        for session in self._connections:
            if session.handler is None:
                session.task.cancel()
        if self._connections:
            _, pending = await asyncio.wait(
                [session.task for session in self._connections],
                timeout=self.settings.shutdown_grace_seconds,
            )
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

    async def close(self) -> None:
        """Close sockets before disposing of their clients, including on startup failure."""
        try:
            if self.ready:
                await self.drain()
            await self._runner.cleanup()
        finally:
            await self.pool.close()
            await self.admission.close()

    async def _accept(self, request: web.BaseRequest) -> web.StreamResponse:
        if not isinstance(request, web.Request) or request.method != "GET":
            return web.json_response(_ERROR, status=400)
        if not self.ready or len(self._connections) >= self.settings.websocket.max_connections:
            return web.json_response(_ERROR, status=503)
        session = _Session(self, request)
        self._connections.add(session)
        try:
            return await session.run(request)
        finally:
            self._connections.remove(session)


class _Session:
    """Tie both readers and all verified history to a single upgrade."""

    def __init__(self, listener: WebSocketListener, request: web.Request) -> None:
        self.listener = listener
        self.task = request.task
        self.settings = listener.settings
        # aiohttp's frame reader rejects >= max_msg_size. Check inclusive byte
        # limits again on the reassembled messages in both directions.
        self.client = web.WebSocketResponse(
            max_msg_size=self.settings.max_request_bytes + 1, compress=False, timeout=1
        )
        self.provider: aiohttp.ClientWebSocketResponse | None = None
        self.state = ConversationState()
        self.handler: StreamHandler | None = None
        self.operation: ResponseOperation | None = None
        self._sending = asyncio.Lock()
        self.idle = asyncio.timeout(self.settings.websocket.idle_seconds)

    async def run(self, request: web.Request) -> web.StreamResponse:
        """Authenticate before 101 and never reflect remote errors or close reasons."""
        if (
            request.version != aiohttp.HttpVersion11
            or "Sec-WebSocket-Protocol" in request.headers
            or not self.client.can_prepare(request)
        ):
            return web.json_response(_ERROR, status=400)
        try:
            async with asyncio.timeout(10):
                self.connection = await self.listener.admission.accept(request)
                revision = self.connection.envelope.request_context.policy_revision
                if not re.fullmatch(r"[a-f0-9]{64}", revision):
                    return web.json_response(_ERROR, status=403)
                await self.client.prepare(request)
        except GatewayPolicyError as exc:
            return web.json_response(_ERROR, status=exc.status_code)
        except Exception:  # noqa: BLE001 - prevent handshake details reaching server logs
            return web.json_response(_ERROR, status=503)

        active_websockets.inc()
        try:
            async with asyncio.timeout(self.settings.websocket.max_lifetime_seconds), self.idle:
                await self._read_client()
        except Exception as exc:  # noqa: BLE001 - task group failures can include sensitive data
            if self.handler is not None:
                cause = exc.exceptions[0] if isinstance(exc, ExceptionGroup) else exc
                reason = (
                    cause.code if isinstance(cause, GatewayPolicyError) else type(cause).__name__
                )
                self.handler.progress("websocket_interrupted", reason)
            if not self.client.closed:
                with suppress(TimeoutError, OSError, aiohttp.ClientError):
                    await asyncio.wait_for(self.client.send_json(_ERROR), 1)
                    if self.handler is not None and self.handler.capture is not None:
                        self.handler.capture.add("client", json.dumps(_ERROR).encode())
        finally:
            active_websockets.dec()
            self._finish()
            self.state.clear()
            with suppress(TimeoutError, OSError, aiohttp.ClientError):
                await asyncio.wait_for(
                    self.client.close(code=1008 if self.listener.ready else 1001), 2
                )
            if self.provider is not None:
                with suppress(TimeoutError, OSError, aiohttp.ClientError):
                    await asyncio.wait_for(self.provider.close(), 2)
        return self.client

    async def _read_client(self) -> None:
        # Keep reading during inspection and streaming. No pending creates are queued.
        async with asyncio.TaskGroup() as tasks:
            dispatch: asyncio.Task[None] | None = None
            async for message in self.client:
                if (
                    not self.listener.ready
                    or message.type != aiohttp.WSMsgType.TEXT
                    or len(message.data.encode()) > self.settings.max_request_bytes
                    or self.handler is not None
                    or (dispatch is not None and not dispatch.done())
                    or self.listener.operations.locked()
                ):
                    raise GatewayPolicyError("invalid_request")
                await self.listener.operations.acquire()
                active_websocket_operations.inc()
                self.attempt = SocketAttempt()
                self.handler = StreamHandler(
                    self.listener.client,
                    self.settings,
                    self.listener.docling,
                    correlation_id=self.attempt.id,
                )
                self.idle.reschedule(None)
                dispatch = tasks.create_task(self._dispatch(message.data, self.handler, tasks))
                del message
            # Interrupt any scan, provider read or blocked write on disconnect.
            raise ConnectionError

    async def _dispatch(self, text: str, handler: StreamHandler, tasks: asyncio.TaskGroup) -> None:
        connection = self.connection
        await self.listener.admission.revalidate(connection)
        handler.admission = connection.envelope
        handler.destination_policy = connection.envelope.destination_policy
        handler.request_headers[":path"] = connection.path
        context = connection.envelope.request_context
        handler.progress("client_create", "reused" if self.provider is not None else "new")
        if handler.capture_id:
            handler.capture = capture_input(
                handler.capture_id, handler.admission, text.encode(), complete=True, websocket=True
            )
        handler.notice_preferences = await self.listener.preferences.get(context)
        try:
            operation = await self.state.prepare(handler, _decode(text))
        except MissingGrantError as exc:
            grant_denial(handler, exc, "websocket")
            raise
        approved = _encode(operation.payload, self.settings.max_transformed_request_bytes)
        if handler.capture is not None:
            handler.capture.add("transformed", approved.encode())
        if self.provider is None:
            origin = self.settings.websocket.gateway_url.rstrip("/")
            path = (
                f"/ws/{context.policy_revision}/{context.binding_id}"
                f"/{context.provider_credential_source}"
            )
            if context.upstream_authority is not None:
                path += f"/{context.upstream_authority}"
            # The upgrade itself discloses provider credentials, even without a create.
            await self.listener.admission.check_key(connection)
            await self.listener.admission.revalidate(connection)
            async with asyncio.timeout(10):
                self.provider = await self.listener.pool.ws_connect(
                    origin + path,
                    headers=connection.headers,
                    compress=0,
                    max_msg_size=self.settings.max_response_bytes + 1,
                )
            tasks.create_task(self._read_provider(self.provider))
        # A key may have been revoked during the handshake or between creates.
        await self.listener.admission.check_key(connection)
        await self.listener.admission.revalidate(connection)
        self._refresh_idle()
        async with asyncio.timeout(self.settings.websocket.idle_seconds), self._sending:
            handler.progress("provider_create", "attempted")
            try:
                await self.provider.send_str(approved)
            except asyncio.CancelledError:
                # With compression off, aiohttp first yields at drain, after writing.
                # Preserve the dispatch, but infer neither provider success nor usage.
                self.operation = operation
                raise
            self.operation = operation
            handler.progress("provider_create", "written")

    async def _read_provider(self, provider: aiohttp.ClientWebSocketResponse) -> None:
        async for message in provider:
            # Even a malformed reply can arrive while send_str is draining.
            # Wait for the write result before finalizing this operation.
            async with self._sending:
                if message.type != aiohttp.WSMsgType.TEXT:
                    self.attempt.validation = "rejected"
                    raise GatewayPolicyError("invalid_request")
                await self._process_event(message.data)
            del message
            if self.handler is None and not self.listener.ready:
                await self.client.close(code=1001)
                return
        raise ConnectionError

    async def _process_event(self, data: str) -> None:
        operation = self.operation
        handler = self.handler
        if operation is None or handler is None:
            raise GatewayPolicyError("invalid_request")
        self._refresh_idle()
        handler.response_encoded_bytes += len(data.encode())
        handler.progress("provider_event")
        if handler.response_encoded_bytes > self.settings.max_response_bytes:
            self.attempt.validation = "rejected"
            raise GatewayPolicyError("invalid_request")
        if handler.capture is not None:
            handler.capture.add("provider", data.encode())
        try:
            payload = _decode(data)
            events = await operation.feed(payload)
        except Exception:
            self.attempt.validation = "rejected"
            raise
        if operation.processor.outcome is not None:
            self.attempt.accept(operation.processor.outcome, payload.get("response"))
            handler.progress(
                "provider_terminal", operation.processor.outcome, usage=dict(self.attempt.counters)
            )
        for event in events:
            remaining = self.settings.max_response_bytes - handler.response_emitted_bytes
            text = _encode(event, remaining)
            await self.client.send_str(text)
            if handler.capture is not None:
                handler.capture.add("client", text.encode())
            handler.response_emitted_bytes += len(text.encode())
            handler.progress("client_event", "written")
        if operation.processor.terminal:
            handler.response_processed = True
            self._finish()

    def _refresh_idle(self) -> None:
        deadline = asyncio.get_running_loop().time() + self.settings.websocket.idle_seconds
        self.idle.reschedule(deadline)

    def _finish(self) -> None:
        if self.handler is not None:
            # Claim the operation before logging or capture cleanup can fail.
            handler, self.handler = self.handler, None
            operation, self.operation = self.operation, None
            self.listener.operations.release()
            active_websocket_operations.dec()
            try:
                self.attempt.finish(self.connection.app_id, handler, operation)
            finally:
                handler.clear_sensitive_state()
