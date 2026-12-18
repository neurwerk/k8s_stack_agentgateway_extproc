"""Start the gRPC and WebSocket transports and HTTP health sidecar."""

from __future__ import annotations

import asyncio
import logging
import signal
from contextlib import AsyncExitStack
from typing import cast

import grpc
import grpc.aio
import uvicorn

from agentgateway_extproc.config.settings import Settings, get_settings
from agentgateway_extproc.controllers.grpc_servicer import ExtProcServicer
from agentgateway_extproc.controllers.health import create_http_app
from agentgateway_extproc.controllers.websocket import WebSocketListener
from agentgateway_extproc.gen import ext_proc_pb2_grpc
from agentgateway_extproc.lib.docling import DoclingClient
from agentgateway_extproc.lib.engine.client import EngineClient
from agentgateway_extproc.lib.gateway_tls import GATEWAY, grpc_credentials
from agentgateway_extproc.lib.image_inspection import ImageInspectionClient
from agentgateway_extproc.lib.notice.preferences import NoticePreferencesClient
from agentgateway_extproc.lib.operation_events import configure_events


def main() -> None:
    """Run the adapter until interrupted."""
    settings = get_settings()
    logging.basicConfig(
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        level=settings.log_level,
    )
    configure_events()
    if logging.getLogger("agentgateway_extproc.lib.extraction_diagnostics").isEnabledFor(
        logging.DEBUG
    ):
        logging.getLogger(__name__).warning(
            "DEBUG logging is enabled: upstream diagnostic errors may contain sensitive "
            "document data, including filenames and document snippets. "
            "Disable DEBUG after troubleshooting."
        )
    try:
        asyncio.run(_run(settings))
    except KeyboardInterrupt:
        logging.getLogger(__name__).info("Shutting down")


async def _run(settings: Settings) -> None:
    """Create clients and serve gRPC plus HTTP endpoints."""
    async with AsyncExitStack() as clients:
        client = EngineClient(settings.engine)
        clients.push_async_callback(client.close)
        image_inspection = ImageInspectionClient(settings.image_inspection)
        clients.push_async_callback(image_inspection.close)
        docling = DoclingClient(settings.docling, image_inspection=image_inspection)
        clients.push_async_callback(docling.close)
        preferences = NoticePreferencesClient(settings.notice_preferences)
        clients.push_async_callback(preferences.close)
        server = create_grpc_server(settings, client, docling, preferences)
        listener = None
        if settings.websocket.enabled:
            listener = WebSocketListener(settings, client, docling, preferences)
            clients.push_async_callback(listener.close)
            await listener.start()
        await _serve(settings, server, client, listener)


async def _serve(
    settings: Settings,
    server: grpc.aio.Server,
    client: EngineClient,
    listener: WebSocketListener | None,
) -> None:
    server.add_secure_port("[::]:9000", grpc_credentials())
    await server.start()
    http_server = uvicorn.Server(
        uvicorn.Config(
            create_http_app(client, listener),
            host="0.0.0.0",
            port=8000,
            log_config=None,
            log_level=settings.log_level.lower(),
            access_log=False,
        )
    )
    # Uvicorn re-raises captured signals after its HTTP shutdown. Keep those
    # signals graceful until the gRPC drain and client cleanup have completed.
    handlers = {
        sig: signal.signal(sig, lambda *_: setattr(http_server, "should_exit", True))
        for sig in (signal.SIGTERM, signal.SIGINT)
    }
    try:
        await http_server.serve()
    finally:
        try:
            async with asyncio.TaskGroup() as drain:
                if listener is not None:
                    drain.create_task(listener.drain())
                await server.stop(grace=settings.shutdown_grace_seconds)
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)


def create_grpc_server(
    settings: Settings,
    client: EngineClient,
    docling: DoclingClient | None = None,
    preferences: NoticePreferencesClient | None = None,
) -> grpc.aio.Server:
    """Create the extProc server with an explicit finite receive-message limit."""
    options = [("grpc.max_receive_message_length", settings.grpc_max_receive_message_bytes)]
    if settings.native.enabled:
        options.append(
            (
                "grpc.max_send_message_length",
                max(
                    settings.grpc_max_receive_message_bytes,
                    settings.max_response_bytes + 65_536,
                    settings.max_transformed_request_bytes + 65_536,
                ),
            )
        )
    server = cast(
        grpc.aio.Server,
        grpc.aio.server(
            options=options,
            # Reserve transport headroom so application admission can return a
            # retryable HTTP response rather than a bare gRPC RESOURCE_EXHAUSTED.
            maximum_concurrent_rpcs=2 * settings.grpc_maximum_concurrent_rpcs,
        ),
    )
    ext_proc_pb2_grpc.add_ExternalProcessorServicer_to_server(
        ExtProcServicer(client, settings, docling, preferences, gateway=GATEWAY), server
    )
    return server


if __name__ == "__main__":
    main()
