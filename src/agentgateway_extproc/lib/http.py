"""Shared policy for independent HTTP client connection pools."""

from __future__ import annotations

import ssl
from collections.abc import Mapping

import aiohttp


async def _single_attempt(
    request: aiohttp.ClientRequest, handler: aiohttp.ClientHandlerType
) -> aiohttp.ClientResponse:
    try:
        response = await handler(request)
    except (aiohttp.ClientOSError, aiohttp.ServerDisconnectedError):
        # aiohttp would replay these errors for methods such as GET, PUT and DELETE.
        # Some reads here consume results and deletion acknowledgements can be lost.
        raise aiohttp.ClientConnectionError from None
    # ws_connect does not expose allow_redirects. Stop before aiohttp follows
    # Location with any part of the private provider handshake.
    if request.url.scheme in {"ws", "wss"} and response.status != 101:
        response.close()
        raise aiohttp.ClientConnectionError
    return response


def create_session(
    timeout: float,
    *,
    tls: ssl.SSLContext | bool = True,
    limit: int = 100,
    auto_decompress: bool = True,
    base_url: str | None = None,
    headers: Mapping[str, str] | None = None,
) -> aiohttp.ClientSession:
    """Create an independent pool on the running event loop."""
    return aiohttp.ClientSession(
        base_url=base_url,
        connector=aiohttp.TCPConnector(ssl=tls, limit=limit, keepalive_timeout=5),
        cookie_jar=aiohttp.DummyCookieJar(),
        timeout=aiohttp.ClientTimeout(
            total=None,
            connect=timeout,
            sock_connect=timeout,
            sock_read=timeout,
            ceil_threshold=float("inf"),
        ),
        trust_env=False,
        middlewares=(_single_attempt,),
        auto_decompress=auto_decompress,
        headers=headers,
    )
