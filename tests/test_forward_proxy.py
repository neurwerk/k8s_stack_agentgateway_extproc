"""Verify CONNECT at both socket boundaries with a controlled Bridge."""

import asyncio
import json
import logging
from contextlib import asynccontextmanager, closing
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from pydantic import ValidationError

from agentgateway_extproc.controllers import forward_proxy as proxy
from agentgateway_extproc.lib.http import create_session

HOST = "models.example.test"
SIGN_IN = "login.example.test"
POLICY = {"revision": "a" * 64, "inspect": [HOST], "passthrough": [SIGN_IN], "idleSeconds": 660}
ALICE = "Basic YWxpY2U6c3ludGhldGlj"
BOB = "Basic Ym9iOnN5bnRoZXRpYw=="
WRONG = "Basic d3Jvbmc6d3Jvbmc="


def connect_events(caplog):
    events = []
    for record in caplog.records:
        if record.name == proxy.__name__:
            assert record.levelno == logging.DEBUG
            fields = dict(part.split("=", 1) for part in record.getMessage().split())
            assert fields["stage"] == "connect" and fields["connection"]
            events.append(fields)
    for marker in (HOST, SIGN_IN, ALICE, BOB, WRONG, "alice", "bob", "private-"):
        assert marker not in caplog.text
    return events


def connect(host=HOST, credential=ALICE, *, extra="", port=443, authority=None):
    headers = f"Host: {authority or host}:{port}\r\n"
    if credential:
        headers += f"Proxy-Authorization: {credential}\r\n"
    return f"CONNECT {host}:{port} HTTP/1.1\r\n{headers}{extra}\r\n".encode()


@pytest.fixture
async def setup(monkeypatch, request):
    state = SimpleNamespace(
        decisions=[], tunnels=[], mode="", validating=asyncio.Event(), release=asyncio.Event()
    )
    state.release.set()

    async def validate(request):
        auth = request.headers["Proxy-Authorization"]
        state.decisions.append(auth)
        assert not await request.read() and "Authorization" not in request.headers
        state.validating.set()
        await state.release.wait()
        if auth not in {ALICE, BOB}:
            return web.Response(status=401)
        if state.mode == "down":
            return web.Response(status=503)
        employee = "alice" if auth == ALICE else "bob"
        context = {
            "contract_version": 1,
            "principal_id": employee,
            "credential_id": f"key-{employee}",
            "credential_kind": "managed" if state.mode == "managed" else "personal",
            "permissions": [] if state.mode == "denied" else ["llm:invoke"],
            "account_email": "private@example.test",
            "groups": ["private-group"],
        }
        reply = web.Response(
            headers={
                "x-agentgateway-auth-context": "{" if state.mode == "bad" else json.dumps(context),
                "x-request-id": (
                    "different" if state.mode == "mismatch" else request.headers["x-request-id"]
                ),
            },
            text="not a decision",
        )
        if state.mode == "duplicate":
            reply.headers.add("x-agentgateway-auth-context", json.dumps(context))
        return reply

    async def tunnel(reader, writer):
        with closing(writer):
            request = await reader.readuntil(b"\r\n\r\n")
            state.tunnels.append(request.decode())
            if state.mode == "closed":
                return
            writer.write(b"HTTP/1.1 200 OK\r\nInternal: private\r\n\r\n")
            if state.mode == "identify":
                record = json.loads(request.split(b"X-Neurwerk-Tunnel: ")[1])
                writer.write((record.get("principal_id", "anonymous") + "\n").encode())
            while data := await reader.read(1024):
                writer.write(data)
                await writer.drain()
            if state.mode == "half-close":
                writer.write(b"tail")

    app = web.Application()
    app.router.add_post("/validate/proxy", validate)
    async with (
        TestServer(app) as bridge,
        await asyncio.start_server(tunnel, "127.0.0.1", 0) as listener,
        create_session(2) as pool,
    ):
        monkeypatch.setattr(proxy, "_BRIDGE", str(bridge.make_url("/validate/proxy")))
        monkeypatch.setattr(proxy, "_TUNNEL_PORT", listener.sockets[0].getsockname()[1])
        policy = proxy.TunnelPolicy.model_validate(getattr(request, "param", POLICY))
        service = proxy.ForwardProxy(policy, pool)
        async with await asyncio.start_server(service.accept, "127.0.0.1", 0) as edge:
            state.port = edge.sockets[0].getsockname()[1]
            yield state
            await service.close()


@asynccontextmanager
async def session(setup):
    async with asyncio.timeout(3):
        reader, writer = await asyncio.open_connection("127.0.0.1", setup.port)
        with closing(writer):
            yield reader, writer


async def test_authentication_precedes_tunnel_and_200_on_same_connection(setup, caplog):
    caplog.set_level(logging.DEBUG, logger=proxy.__name__)
    async with session(setup) as (reader, writer):
        for credential in (None, WRONG):
            writer.write(connect(credential=credential))
            response = await reader.readuntil(b"\r\n\r\n")
            assert response.startswith(b"HTTP/1.1 407") and b"Proxy-Authenticate: Basic" in response
            assert not setup.tunnels
        setup.validating.clear()
        setup.release.clear()
        writer.write(connect(extra="User-Agent: private-agent\r\n"))
        await setup.validating.wait()
        pending = asyncio.create_task(reader.readuntil(b"\r\n\r\n"))
        done, _ = await asyncio.wait({pending}, timeout=0.05)
        assert not done and not setup.tunnels
        setup.release.set()
        assert await pending == b"HTTP/1.1 200 OK\r\n\r\n"
        writer.write(b"TLS bytes")
        assert await reader.readexactly(9) == b"TLS bytes"
    events = connect_events(caplog)
    assert len({e["connection"] for e in events}) == 1
    assert [(e["seq"], e["status"], e["retry_allowed"]) for e in events] == [
        ("1", "407", "True"),
        ("2", "407", "True"),
        ("3", "200", "False"),
    ]
    assert all(e["outcome"] == "written" for e in events)
    elapsed = [int(e["elapsed_ms"]) for e in events]
    assert 0 <= elapsed[0] <= elapsed[1] <= elapsed[2]
    (tunnel,) = setup.tunnels
    assert all(value not in tunnel + caplog.text for value in ("private-", "private@example"))


async def test_failed_challenge_write_does_not_send_another_response(caplog):
    caplog.set_level(logging.DEBUG, logger=proxy.__name__)
    reader = asyncio.StreamReader()
    reader.feed_data(connect(credential=None))
    reader.feed_eof()
    writer = Mock(drain=AsyncMock(side_effect=ConnectionResetError("private-error")))
    service = proxy.ForwardProxy(proxy.TunnelPolicy.model_validate(POLICY), Mock())
    await service._serve(reader, writer)
    writer.write.assert_called_once()
    (event,) = connect_events(caplog)
    assert (event["status"], event["outcome"]) == ("407", "unconfirmed")


async def test_preemptive_keys_are_bound_per_tunnel_and_sign_in_is_anonymous(setup, caplog):
    caplog.set_level(logging.DEBUG, logger=proxy.__name__)
    setup.mode = "identify"

    async def exchange(host, credential):
        async with session(setup) as (reader, writer):
            writer.write(connect(host, credential))
            assert (await reader.readuntil(b"\r\n\r\n")).startswith(b"HTTP/1.1 200")
            return await reader.readline()

    identities = await asyncio.gather(
        exchange(HOST, ALICE), exchange(HOST, BOB), exchange(SIGN_IN, BOB)
    )
    assert identities == [b"alice\n", b"bob\n", b"anonymous\n"]
    events = connect_events(caplog)
    assert len(events) == len({e["connection"] for e in events}) == 3
    assert all((e["seq"], e["status"], e["outcome"]) == ("1", "200", "written") for e in events)
    assert sorted(setup.decisions) == sorted([ALICE, BOB])
    assert len(setup.tunnels) == 3
    for wire in setup.tunnels:
        record = json.loads(wire.split("X-Neurwerk-Tunnel: ")[1])
        assert wire.startswith(f"CONNECT {record['host']}:443 HTTP/1.1\r\n")
        assert record["revision"] == POLICY["revision"]
        if record["host"] == SIGN_IN:
            assert set(record) == {"host", "mode", "revision"}
            assert record["mode"] == "passthrough" and "Proxy-Authorization" not in wire
        else:
            employee = "alice" if ALICE in wire else "bob"
            assert (ALICE in wire) != (BOB in wire)
            assert record["mode"] == "inspect" and record["credential_kind"] == "personal"
            assert record["principal_id"] == employee
            assert record["credential_id"] == f"key-{employee}"


@pytest.mark.parametrize(
    "setup",
    [POLICY | {"passthrough": [], "publicExcept": [HOST, "api.github.com", "blocked.example.org"]}],
    indirect=True,
)
async def test_public_fallback_never_inherits_credentials_or_failed_inspection(setup, caplog):
    caplog.set_level(logging.DEBUG, logger=proxy.__name__)
    public = "new.example.org"
    for host, status in [
        (public, 200),
        ("BLOCKED.example.org", 403),
        ("api.github.com", 403),
        ("denied.invalid", 403),
        ("private.local", 403),
        ("192.168.1.1", 400),
        (HOST, 407),
    ]:
        async with session(setup) as (reader, writer):
            writer.write(connect(host, WRONG))
            assert (await reader.readuntil(b"\r\n\r\n")).startswith(f"HTTP/1.1 {status}".encode())
    assert setup.decisions == [WRONG]
    (wire,) = setup.tunnels
    assert json.loads(wire.split("X-Neurwerk-Tunnel: ")[1]) == {
        "host": public,
        "mode": "passthrough",
        "revision": POLICY["revision"],
    }
    assert "Proxy-Authorization" not in wire and WRONG not in wire + caplog.text
    assert public not in caplog.text


async def test_client_half_close_preserves_delayed_reply(setup):
    setup.mode = "half-close"
    async with session(setup) as (reader, writer):
        writer.write(connect())
        assert (await reader.readuntil(b"\r\n\r\n")).startswith(b"HTTP/1.1 200")
        writer.write(b"last")
        writer.write_eof()
        assert await reader.read() == b"lasttail"


async def test_tunnel_allows_silent_inspection_and_expires_after_real_inactivity(monkeypatch):
    loop = asyncio.get_running_loop()
    clock = loop.time
    elapsed = 0
    monkeypatch.setattr(loop, "time", lambda: clock() + elapsed)
    client, upstream = asyncio.StreamReader(), asyncio.StreamReader()
    writes = asyncio.Queue()
    sink = Mock(write=writes.put_nowait, drain=AsyncMock())
    policy = proxy.TunnelPolicy.model_validate(POLICY)
    async with asyncio.TaskGroup() as group:

        async def relay():
            with pytest.raises(TimeoutError):
                await proxy._relay(client, sink, upstream, sink, policy.idle_seconds)

        task = group.create_task(relay())
        client.feed_data(b"request")
        assert await asyncio.wait_for(writes.get(), 1) == b"request"
        elapsed += 620
        await asyncio.sleep(0)
        upstream.feed_data(b"reply")
        assert await asyncio.wait_for(writes.get(), 1) == b"reply"
        elapsed += 60
        await asyncio.sleep(0)
        assert not task.done()
        elapsed += 610
        await asyncio.wait_for(task, 1)


@pytest.mark.parametrize("change_host", [True, False])
async def test_retry_cannot_change_destination_or_extend_challenge(setup, change_host, caplog):
    caplog.set_level(logging.DEBUG, logger=proxy.__name__)
    async with session(setup) as (reader, writer):
        for _ in range(2):
            writer.write(connect(credential=None))
            assert (await reader.readuntil(b"\r\n\r\n")).startswith(b"HTTP/1.1 407")
        writer.write(connect(SIGN_IN if change_host else HOST, None))
        status = 400 if change_host else 407
        assert (await reader.read()).startswith(f"HTTP/1.1 {status}".encode())
    assert connect_events(caplog)[-1]["retry_allowed"] == "False"
    assert setup.decisions == setup.tunnels == []


@pytest.mark.parametrize(
    ("request_bytes", "status"),
    [
        (connect("unapproved.example.test"), 403),
        (connect(port=80), 400),
        (connect(authority=SIGN_IN), 400),
        (connect(extra=f"Proxy-Authorization: {BOB}\r\n"), 400),
        (connect(extra=f"host: {HOST}:443\r\n"), 400),
        (connect(extra="X-Neurwerk-Tunnel: {}\r\n"), 400),
        (connect(extra="Transfer-Encoding: chunked\r\n"), 400),
        (connect(extra="Content-Length: 1\r\n"), 400),
    ],
)
async def test_invalid_connect_never_reaches_bridge_or_tunnel(setup, request_bytes, status):
    async with session(setup) as (reader, writer):
        writer.write(request_bytes)
        assert (await reader.read()).startswith(f"HTTP/1.1 {status}".encode())
    assert setup.decisions == setup.tunnels == []


@pytest.mark.parametrize(
    ("mode", "status"),
    [
        ("managed", 403),
        ("denied", 403),
        ("down", 503),
        ("bad", 503),
        ("duplicate", 503),
        ("mismatch", 503),
        ("closed", 503),
    ],
)
async def test_denial_or_unavailability_never_acknowledges_connect(setup, mode, status):
    setup.mode = mode
    async with session(setup) as (reader, writer):
        writer.write(connect())
        assert (await reader.read()).startswith(f"HTTP/1.1 {status}".encode())
    assert setup.decisions == [ALICE]
    assert len(setup.tunnels) == int(mode == "closed")


def test_ambiguous_destinations_cannot_start():
    with pytest.raises(ValidationError):
        proxy.TunnelPolicy.model_validate(POLICY | {"passthrough": [HOST]})
    with pytest.raises(ValidationError):
        proxy.TunnelPolicy.model_validate(POLICY | {"publicExcept": [HOST]})
    with pytest.raises(ValidationError):
        proxy.TunnelPolicy.model_validate(POLICY | {"passthrough": [], "publicExcept": []})


async def test_stale_tunnel_policy_cannot_become_ready(monkeypatch):
    monkeypatch.setenv("EXTPROC_FORWARD_PROXY", json.dumps(POLICY))
    monkeypatch.setenv("EXTPROC_FORWARD_PROXY_REVISION", "b" * 64)
    with pytest.raises(ValueError, match="stale tunnel policy"):
        await asyncio.wait_for(proxy._run(), timeout=1)
