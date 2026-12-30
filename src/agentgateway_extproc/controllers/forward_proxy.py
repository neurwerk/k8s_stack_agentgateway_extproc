"""Authenticate HTTP/1.1 CONNECT before handing the stream to the local gateway."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import signal
import time
from contextlib import closing, suppress
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import Annotated, Literal, Self
from uuid import uuid4

import aiohttp
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from agentgateway_extproc.lib.http import create_session
from agentgateway_extproc.lib.json_limits import strict_json_loads
from agentgateway_extproc.models.admission import AdmissionModel, Permission
from agentgateway_extproc.models.destination import _validated_principal

_LOG = logging.getLogger(__name__)
_LOOPBACK = "127.0.0.1"
_TUNNEL_PORT = 3129
_BRIDGE = (
    "http://auth-keycloak-api-key-bridge-service.auth-keycloak-api-key-bridge.svc.cluster.local"
    ":3010/validate/proxy"
)
_LIMIT = 16_384
_DNS = r"^([a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]([a-z0-9-]{0,61}[a-z0-9])?$"
_NON_PUBLIC = (".localhost", ".local", ".internal", ".svc", ".arpa", ".onion", ".invalid", ".test")
type _Host = Annotated[str, Field(pattern=_DNS, max_length=253)]
type _Identity = Annotated[str, AfterValidator(_validated_principal)]


class TunnelPolicy(BaseModel):
    """Only an explicit public policy permits fallback outside inspected destinations."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    revision: str = Field(pattern=r"^[a-f0-9]{64}$")
    inspect: tuple[_Host, ...] = Field(min_length=1, max_length=64)
    # Older projections permit only their exact passthrough hosts.
    passthrough: tuple[_Host, ...] = Field(default=(), max_length=256)
    public_except: frozenset[str] | None = Field(default=None, alias="publicExcept")
    idle_seconds: int = Field(alias="idleSeconds", strict=True, ge=660, le=7200)

    @model_validator(mode="after")
    def unique_hosts(self) -> Self:
        """Require one owner for every authority, including sign-in destinations."""
        hosts = self.inspect + self.passthrough
        if len(set(hosts)) != len(hosts):
            raise ValueError("ambiguous tunnel destination")  # noqa: TRY003
        if self.public_except is not None and (
            self.passthrough or not self.public_except.issuperset(self.inspect)
        ):
            raise ValueError("inconsistent public tunnel policy")  # noqa: TRY003
        return self

    def permits_passthrough(self, host: str) -> bool:
        """The gateway also checks SNI and the resolved address when it connects."""
        if self.public_except is None:
            return host in self.passthrough
        return host not in self.public_except and not host.endswith(_NON_PUBLIC)


class _Decision(AdmissionModel):
    contract_version: int = Field(ge=1, le=1)
    principal_id: _Identity
    credential_id: _Identity
    credential_kind: Literal["personal", "managed"]
    permissions: list[Permission] = Field(max_length=256)
    account_email: str | None
    groups: list[str]


@dataclass(frozen=True)
class _Connect:
    host: str
    credential: str | None = field(repr=False)


class _ConnectError(Exception):
    def __init__(self, status: int) -> None:
        self.status = status


def _parse(data: bytes) -> _Connect:
    lines = data[:-4].decode("ascii").split("\r\n")
    match = re.fullmatch(r"CONNECT ([a-zA-Z0-9.-]{1,253}):443 HTTP/1\.1", lines[0])
    if not match or len(lines) > 33:
        raise _ConnectError(400)
    host = match[1].lower()
    headers: dict[str, str] = {}
    for line in lines[1:]:
        header = re.fullmatch(r"([a-zA-Z0-9-]+):[ \t]*([\x20-\x7e]*)", line)
        if not header or header[1].lower() in headers:
            raise _ConnectError(400)
        headers[header[1].lower()] = header[2].rstrip()
    if (
        not re.fullmatch(_DNS, host)
        or headers.get("host", "").lower() not in {host, f"{host}:443"}
        or headers.get("content-length", "0") != "0"
        or headers.keys()
        - {
            "host",
            "proxy-authorization",
            "user-agent",
            "accept",
            "accept-encoding",
            "connection",
            "proxy-connection",
            "content-length",
        }
    ):
        raise _ConnectError(400)
    return _Connect(host, headers.get("proxy-authorization"))


async def _validate(pool: aiohttp.ClientSession, credential: str | None) -> _Decision:
    if (
        not credential
        or len(credential) > 8192
        or not re.fullmatch(r"(?i:Basic) +[A-Za-z0-9+/]+={0,2}", credential)
    ):
        raise _ConnectError(407)
    request_id = uuid4().hex
    try:
        async with (
            asyncio.timeout(5),
            pool.post(
                _BRIDGE,
                headers={"Proxy-Authorization": credential, "X-Request-ID": request_id},
                allow_redirects=False,
                max_field_size=65_536 + 64,
            ) as response,
        ):
            if response.status in (401, 403):
                raise _ConnectError(407 if response.status == 401 else 403)
            contexts = response.headers.getall("x-agentgateway-auth-context", [])
            if (
                response.status != 200
                or response.headers.getall("x-request-id", []) != [request_id]
                or len(contexts) != 1
                or len(contexts[0]) > 65_536
                or not contexts[0].isascii()
            ):
                raise _ConnectError(503)
            decision = _Decision.model_validate(strict_json_loads(contexts[0]))
    except (ValueError, OSError, aiohttp.ClientError) as exc:
        raise _ConnectError(503) from exc
    grants = decision.permissions
    if len(set(grants)) != len(grants) or any(len(grant) > 256 for grant in grants):
        raise _ConnectError(503)
    if decision.credential_kind != "personal" or "llm:invoke" not in grants:
        raise _ConnectError(403)
    return decision


async def _handoff(request: _Connect, policy: TunnelPolicy, pool: aiohttp.ClientSession) -> bytes:
    authority = f"{request.host}:443"
    fields = [f"CONNECT {authority} HTTP/1.1", f"Host: {authority}"]
    record = {"host": request.host, "revision": policy.revision}
    if request.host in policy.inspect:
        decision = await _validate(pool, request.credential)
        record.update(
            mode="inspect",
            principal_id=decision.principal_id,
            credential_id=decision.credential_id,
            credential_kind=decision.credential_kind,
        )
        fields.append(f"Proxy-Authorization: {request.credential}")
    elif policy.permits_passthrough(request.host):
        record["mode"] = "passthrough"
    else:
        raise _ConnectError(403)
    fields.append("X-Neurwerk-Tunnel: " + json.dumps(record, separators=(",", ":")))
    return ("\r\n".join(fields) + "\r\n\r\n").encode("ascii")


@dataclass
class _Replies:
    """Correlate CONNECT attempts on one socket without identifying its caller."""

    writer: asyncio.StreamWriter = field(repr=False)
    connection: str = field(default_factory=lambda: uuid4().hex)
    started: float = field(default_factory=time.monotonic)
    sequence: int = 0

    async def send(self, status: int, *, retry: bool = False) -> None:
        """A successful drain confirms only the local write, not receipt by the client."""
        response = f"HTTP/1.1 {status} {HTTPStatus(status).phrase}\r\n"
        if status == 407:
            response += 'Proxy-Authenticate: Basic realm="Neurwerk", charset="UTF-8"\r\n'
        if status != 200:
            connection = "keep-alive" if retry else "close"
            response += f"Content-Length: 0\r\nConnection: {connection}\r\n"
        self.sequence += 1
        outcome = "unconfirmed"
        try:
            self.writer.write((response + "\r\n").encode("ascii"))
            async with asyncio.timeout(5):
                await self.writer.drain()
            outcome = "written"
        finally:
            _LOG.debug(
                "stage=connect status=%d retry_allowed=%s connection=%s seq=%d elapsed_ms=%d "
                "outcome=%s",
                status,
                retry,
                self.connection,
                self.sequence,
                (time.monotonic() - self.started) * 1000,
                outcome,
            )


async def _negotiate(
    reader: asyncio.StreamReader,
    replies: _Replies,
    policy: TunnelPolicy,
    pool: aiohttp.ClientSession,
) -> bytes:
    host = None
    for attempt in range(3):
        try:
            async with asyncio.timeout(30):
                request = _parse(await reader.readuntil(b"\r\n\r\n"))
        except (ValueError, asyncio.LimitOverrunError) as exc:
            raise _ConnectError(400) from exc
        except TimeoutError as exc:
            raise _ConnectError(503) from exc
        if host is not None and host != request.host:
            raise _ConnectError(400)
        host = request.host
        try:
            return await _handoff(request, policy, pool)
        except _ConnectError as exc:
            if exc.status != 407 or attempt == 2:
                raise
            await replies.send(407, retry=True)
    raise _ConnectError(407)


async def _copy(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter, idle: asyncio.Timeout, seconds: int
) -> None:
    while chunk := await reader.read(65_536):
        writer.write(chunk)
        await writer.drain()
        idle.reschedule(asyncio.get_running_loop().time() + seconds)


async def _relay(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    upstream: asyncio.StreamReader,
    tunnel: asyncio.StreamWriter,
    seconds: int,
) -> None:
    async with asyncio.timeout(seconds) as idle:
        sending = asyncio.create_task(_copy(reader, tunnel, idle, seconds))
        receiving = asyncio.create_task(_copy(upstream, writer, idle, seconds))
        try:
            done, _ = await asyncio.wait((sending, receiving), return_when=asyncio.FIRST_COMPLETED)
            if receiving not in done:
                # A client may finish sending before the last upstream bytes arrive.
                await sending
                tunnel.write_eof()
                await receiving
        finally:
            sending.cancel()
            receiving.cancel()
            await asyncio.gather(sending, receiving, return_exceptions=True)


class ForwardProxy:
    """Own bounded loopback connections for the gateway's source-checked TCP routes."""

    def __init__(self, policy: TunnelPolicy, pool: aiohttp.ClientSession) -> None:
        """Keep authorization and credentials local to each stream."""
        self.policy = policy
        self.pool = pool
        self._active: set[asyncio.Task[None]] = set()

    def accept(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        """Bound accepted work before reading or authorizing requests."""
        if len(self._active) >= 128:
            writer.close()
            return
        task = asyncio.create_task(self._serve(reader, writer))
        self._active.add(task)
        task.add_done_callback(self._active.discard)

    async def close(self) -> None:
        """Bound shutdown even for idle or interrupted tunnels."""
        if self._active:
            _, pending = await asyncio.wait(self._active, timeout=5)
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        with closing(writer), suppress(OSError, asyncio.IncompleteReadError):
            replies = _Replies(writer)
            try:
                request = await _negotiate(reader, replies, self.policy, self.pool)
            except _ConnectError as exc:
                await replies.send(exc.status)
                return
            try:
                async with asyncio.timeout(5):
                    upstream, tunnel = await asyncio.open_connection(
                        _LOOPBACK, _TUNNEL_PORT, limit=_LIMIT
                    )
            except OSError:
                await replies.send(503)
                return
            with closing(tunnel):
                try:
                    async with asyncio.timeout(5):
                        tunnel.write(request)
                        await tunnel.drain()
                        del request
                        answer = await upstream.readuntil(b"\r\n\r\n")
                except (OSError, asyncio.LimitOverrunError, asyncio.IncompleteReadError):
                    await replies.send(503)
                    return
                if not answer.startswith(b"HTTP/1.1 200 "):
                    await replies.send(503)
                    return
                await replies.send(200)
                await _relay(reader, writer, upstream, tunnel, self.policy.idle_seconds)


async def _run() -> None:
    policy = TunnelPolicy.model_validate(strict_json_loads(os.environ["EXTPROC_FORWARD_PROXY"]))
    if policy.revision != os.environ["EXTPROC_FORWARD_PROXY_REVISION"]:
        raise ValueError("stale tunnel policy")  # noqa: TRY003
    stopped = asyncio.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        asyncio.get_running_loop().add_signal_handler(sig, stopped.set)
    async with create_session(5, limit=32, auto_decompress=False) as pool:
        proxy = ForwardProxy(policy, pool)
        server = await asyncio.start_server(proxy.accept, _LOOPBACK, 3130, limit=_LIMIT)
        try:
            await stopped.wait()
        finally:
            server.close()
            await proxy.close()
            await server.wait_closed()


if __name__ == "__main__":
    logging.basicConfig(level=os.getenv("EXTPROC_LOG_LEVEL", "WARNING"))
    asyncio.run(_run())
