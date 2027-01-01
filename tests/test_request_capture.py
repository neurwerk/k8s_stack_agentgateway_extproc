import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock, patch

import pytest
from aiohttp import WSMsgType
from aiohttp._websocket.writer import WebSocketWriter

from agentgateway_extproc.config.settings import Settings
from agentgateway_extproc.controllers.websocket import _Session
from agentgateway_extproc.lib import operation_events
from agentgateway_extproc.lib.request_capture import _LIMIT, _body, capture_input
from agentgateway_extproc.models.admission import metadata_from_request
from agentgateway_extproc.models.exceptions import GatewayPolicyError

from .conftest import REVERSIBLE_TOKEN, header_request
from .openai_fixtures import stream_events
from .test_native_profiles import business_events, copilot_route, copilot_socket
from .test_native_profiles import lookup_tool as lookup_tool
from .test_reasoning import reasoning_engine as reasoning_engine


@pytest.mark.parametrize(
    "text",
    [
        "Cookie: sessionid=opaque-session-sentinel",
        "Set-Cookie: sessionid=opaque-session-sentinel; Secure",
        "See https://reader:private-value@files.example.test/report",
        "https://files.example.test/report?sv=1&sig=private-value",
        "recovery_phrase: private-value",
        "-----BEGIN OPENSSH PRIVATE KEY-----\n"
        "synthetic-sentinel\n-----END OPENSSH PRIVATE KEY-----",
    ],
)
def test_embedded_credentials_masked_in_message_and_serialized_arguments(text):
    arguments = {"note": text, "operation": "preview"}
    body = {"messages": [{"content": text}], "arguments": json.dumps(arguments)}
    record = _body(json.dumps(body).encode(), True, bytes(32))
    assert record["body_state"] == "masked"
    assert "body_base64" not in record
    masked = record["body"]
    assert isinstance(masked, dict)
    assert masked["messages"] == [{"content": "[masked]"}]
    assert json.loads(masked["arguments"]) == {"note": "[masked]", "operation": "preview"}


@pytest.fixture
def admission():
    policy, headers = copilot_route("responses")
    return metadata_from_request(header_request(headers, policy=policy))


@pytest.mark.parametrize(
    "header", ["Authorization: token ", "Proxy-Authorization: ", "Authorization-Neurwerk="]
)
async def test_capture_masks_authorization_without_a_known_prefix(header, admission, capture_sink):
    session, records = capture_sink("copilot-responses")
    secret = "0123456789abcdefabcd" * 2
    data = json.dumps({"input": "example " + header + secret, "model": "safe"}).encode()
    job = capture_input(session.scope.session, admission, data, complete=True)
    assert job is not None
    job.finish(completed=False)
    await asyncio.gather(*session.tasks)
    (row,) = records
    assert row["body"] == {"input": "[masked]", "model": "safe"}
    assert secret not in json.dumps(row)


async def test_capture_drops_both_halves_of_split_authorization(admission, capture_sink):
    session, records = capture_sink("copilot-responses")
    job = capture_input(session.scope.session, admission, b"{}", complete=True)
    assert job is not None
    first, second = "0123456789abcdefabcd", "fedcba9876543210fedc"
    for text in ("Authorization: token " + first, second):
        job.add("provider", b"data: " + json.dumps({"delta": text}).encode() + b"\n\n", sse=True)
    job.finish(completed=True)
    await asyncio.gather(*session.tasks)
    (row,) = records
    assert row["body_state"] == "gap"
    assert first not in json.dumps(row) and second not in json.dumps(row)


@pytest.mark.parametrize(
    "extra",
    [b": keepalive\n\n", b"event: private\n", b"data:\n\n", b"event: private\n\n", b"id: x\n"],
)
async def test_capture_distinguishes_invalid_sse_framing(extra, admission, capture_sink):
    session, records = capture_sink("copilot-responses")
    job = capture_input(session.scope.session, admission, b"{}", complete=True)
    assert job is not None
    job.add("provider", extra + b'event: message_stop\ndata: {"type":"message_stop"}\n\n', sse=True)
    job.finish(completed=False)
    await asyncio.gather(*session.tasks)
    (row,) = records
    if extra.startswith(b":"):
        (event,) = row["events"]
        assert event["event"] == "message_stop" and event["data"] == {"type": "message_stop"}
    else:
        assert row["body_state"] == "gap" and "events" not in row
    assert "private" not in str(row) and "keepalive" not in str(row)


async def test_two_turn_references_and_withheld_provider_event(admission, capture_sink):
    session, records = capture_sink("copilot-responses")
    first = {"input": "fixture", "safety_identifier": "opaque-user"}
    second = {"input": "follow up", "previous_response_id": "opaque-parent"}
    for turn, response_id in [(first, "opaque-parent"), (second, "opaque-child")]:
        data = json.dumps(turn).encode()
        job = capture_input(session.scope.session, admission, data, complete=True, websocket=True)
        assert job is not None
        job.add("transformed", data)
        event = json.dumps({"id": response_id, "reasoning_signature": "private-signature"}).encode()
        job.add("provider", event)
        if turn is first:
            job.add("client", event)
        job.finish(completed=turn is first)
    await asyncio.gather(*session.tasks)
    before, after = sorted(records, key=lambda row: row["sequence"])
    parent = before["events"][-1]["data"]["id"]
    assert parent.startswith("<ref:") and parent == after["body"]["previous_response_id"]
    assert after["events"][-1]["data"]["id"] != parent
    assert after["events"][-1]["stage"] == "provider"
    assert after["outcome"] == "withheld-or-interrupted"
    assert "opaque-" not in str(records) and "private-signature" not in str(records)
    other = _body(json.dumps(second).encode(), True, bytes(32))
    assert parent not in str(other)


async def test_cancelled_socket_drain_counts_one_unconfirmed_dispatch(reasoning_engine, caplog):
    caplog.set_level(logging.INFO, logger=operation_events.__name__)
    operation = await copilot_socket(reasoning_engine[0], business=True)()
    handler = operation._handler
    listener = Mock(settings=Settings(), admission=AsyncMock(), preferences=AsyncMock())
    socket = _Session(listener, Mock())
    socket.handler = handler
    socket.connection = Mock(app_id=None, envelope=handler.admission, path="/responses")
    socket.attempt = operation_events.SocketAttempt()
    socket.state = Mock(prepare=AsyncMock(return_value=operation))
    draining = asyncio.Event()
    transport = Mock()
    transport.is_closing.return_value = False

    async def drain():
        draining.set()
        await asyncio.Future()

    writer = WebSocketWriter(Mock(_paused=True, _drain_helper=drain), transport, limit=1)

    async def send(text):
        await writer.send_frame(text.encode(), WSMsgType.TEXT)

    socket.provider = Mock(send_str=send)
    async with socket.idle, asyncio.TaskGroup() as tasks:
        dispatch = tasks.create_task(socket._dispatch("{}", handler, tasks))
        await asyncio.wait_for(draining.wait(), 2)
        transport.write.assert_called_once()
        dispatch.cancel()
    with patch("agentgateway_extproc.controllers.websocket.active_websocket_operations"):
        socket._finish()
        socket._finish()
    (event,) = [
        json.loads(r.message) for r in caplog.records if r.name == operation_events.__name__
    ]
    usage = event["studio_websocket"]
    assert usage["provider_outcome"] == usage["validation"] == usage["delivery"] == "unknown"
    assert usage["usage_evidence"] == "unavailable"
    assert not any(key.endswith("_tokens") for key in usage)


async def test_restored_terminal_must_fit_before_any_tool_is_released(
    reasoning_engine, lookup_tool
):
    client, state = reasoning_engine
    prepare = copilot_socket(client, business=True, notices=False)
    operation = await prepare(tools=[lookup_tool])
    handler = operation._handler
    # Restoration expands both the early text and the held function arguments.
    handler.reversal_map[REVERSIBLE_TOKEN] = "é" * 512
    frames = [json.dumps(e) for e in stream_events("responses", reasoning=True, tools=True)]
    handler.max_response_bytes = sum(len(frame.encode()) for frame in frames) + 4096
    settings = Settings(max_response_bytes=handler.max_response_bytes)
    socket = _Session(Mock(settings=settings), Mock())
    socket.handler, socket.operation = handler, operation
    socket.attempt = operation_events.SocketAttempt()
    socket.client = Mock(send_str=AsyncMock())
    async with socket.idle:
        for frame in frames[:-1]:
            await socket._process_event(frame)
        written = socket.client.send_str.await_count
        assert written and handler.max_response_bytes - handler.response_emitted_bytes > 1024
        with pytest.raises(GatewayPolicyError):
            await socket._process_event(frames[-1])
    assert socket.client.send_str.await_count == written
    assert not state["receipts"] and not state["values"]
    result = {"type": "function_call_output", "call_id": "call-example", "output": "ok"}
    with pytest.raises(GatewayPolicyError) as error:
        await prepare(operation.processor.response_id, input=[result])
    assert error.value.code == "invalid_request"


@pytest.mark.parametrize("failure", ["receipt", "write"])
async def test_failed_websocket_terminal_is_not_captured_as_written(
    failure, capture_sink, reasoning_engine, caplog
):
    caplog.set_level(logging.INFO, logger=operation_events.__name__)
    client, state = reasoning_engine
    operation = await copilot_socket(client, business=True, notices=False)()
    session, records = capture_sink("copilot-responses")
    handler = operation._handler
    handler.capture = capture_input(
        session.scope.session,
        handler.admission,
        b'{"input":"fixture"}',
        complete=True,
        websocket=True,
    )
    socket = _Session(Mock(settings=Settings()), Mock())
    socket.handler, socket.operation = handler, operation
    socket.connection = Mock(app_id=None)
    socket.attempt = operation_events.SocketAttempt()
    written = []

    async def write(text):
        kind = json.loads(text)["type"]
        if kind == "response.completed":
            raise ConnectionError
        written.append(kind)

    socket.client = Mock(send_str=write)
    state["unavailable"] = failure == "receipt"
    *events, terminal = business_events("root", reasoning=True)
    async with socket.idle:
        for event in events:
            await socket._process_event(json.dumps(event))
        with pytest.raises(GatewayPolicyError if failure == "receipt" else ConnectionError):
            await socket._process_event(json.dumps(terminal))
    with patch("agentgateway_extproc.controllers.websocket.active_websocket_operations"):
        socket._finish()
    (usage,) = [
        json.loads(r.message)["studio_websocket"]
        for r in caplog.records
        if r.name == operation_events.__name__
    ]
    assert usage["provider_outcome"] == "completed" and usage["delivery"] == "partial"
    assert "private-" not in str(usage) and "opaque-responses-state" not in str(usage)
    if failure == "write":
        assert usage["validation"] == "accepted" and usage["usage_evidence"] == "validated"
        assert usage["total_tokens"] == 30
    else:
        assert usage["validation"] == "rejected" and usage["usage_evidence"] == "unavailable"
        assert not any(key.endswith("_tokens") for key in usage)
    await asyncio.gather(*session.tasks)
    (row,) = records
    assert row["outcome"] == "withheld-or-interrupted"
    assert "response.output_text.delta" in written and "response.completed" not in written
    assert [e["data"]["type"] for e in row["events"] if e["stage"] == "client"] == written
    assert [e["data"]["type"] for e in row["events"] if e["stage"] == "provider"][
        -1
    ] == "response.completed"
    assert "opaque-responses-state" not in str(row) and "msg_synthetic" not in str(row)


def argument_delta(protocol, index, fragment):
    if protocol == "messages":
        return {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "input_json_delta", "partial_json": fragment},
        }
    if protocol == "responses":
        return {
            "type": "response.function_call_arguments.delta",
            "output_index": index,
            "item_id": f"item-{index}",
            "delta": fragment,
        }
    call = {"index": index, "function": {"arguments": fragment}}
    return {"choices": [{"index": 0, "delta": {"tool_calls": [call]}}]}


@pytest.mark.parametrize("protocol", ["chat", "messages", "responses"])
@pytest.mark.parametrize("case", ["safe", "credential", "recovery", "duplicate", "unfinished"])
async def test_interleaved_serialized_arguments(protocol, case, admission, capture_sink):
    session, records = capture_sink("copilot-responses")
    job = capture_input(
        session.scope.session, admission, b"{}", complete=True, websocket=protocol == "responses"
    )
    assert job is not None
    left, right = {
        "safe": (r'{"na\u0', r'06de" : "safe"}'),
        "credential": (r'{"pass\u0', r'077ord":"private-value"}'),
        "recovery": (r'{"recovery_\u00', r'70hrase":"private-value"}'),
        "duplicate": (r'{"name":1,"na\u0', r'06de":"private-value"}'),
        "unfinished": ('{"name":', '"private-value"'),
    }[case]
    parts = [(1, left), (2, '{"count":'), (1, right), (2, " 42}")]
    for index, text in parts:
        event = json.dumps(argument_delta(protocol, index, text)).encode()
        if protocol == "responses":
            job.add("provider", event)
        else:
            job.add("provider", b"data: " + event + b"\r", sse=True)
            job.add("provider", b"\r", sse=True)
    job.finish(completed=True)
    await asyncio.gather(*session.tasks)
    (row,) = records
    if case == "safe":
        assert row["body_state"] == "masked" and len(row["events"]) == len(parts)
        for frame, (index, fragment) in zip(row["events"], parts, strict=True):
            data = frame["data"]
            if protocol == "responses":
                assert data.pop("item_id").startswith("<ref:")
            expected = argument_delta(protocol, index, fragment)
            expected.pop("item_id", None)
            assert data == expected
    else:
        assert (
            row["body_state"] == "gap" and "events" not in row and "private-value" not in str(row)
        )


async def test_opaque_event_names_and_reasoning_never_reach_the_archive(admission, capture_sink):
    session, records = capture_sink("copilot-responses")
    for name in (b"message", b"resp_private"):
        job = capture_input(session.scope.session, admission, b"{}", complete=True)
        assert job is not None
        job.add(
            "provider", b"event: " + name + b'\ndata: {"reasoning_opaque":"private"}\n\n', sse=True
        )
        job.finish(completed=True)
    await asyncio.gather(*session.tasks)
    assert sorted(row["body_state"] for row in records) == ["gap", "masked"]
    assert "private" not in str(records)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("data", "cHJpdmF0ZQ=="),
        ("url", "https://reader:private-value@files.example.test/report"),
        ("url", "https://files.example.test/report?sig=private-value"),
    ],
)
async def test_rejected_input_omits_sensitive_media(field, value, admission, capture_sink):
    session, records = capture_sink("copilot-responses")
    media = {"type": "base64" if field == "data" else "url", field: value}
    data = json.dumps({"content": [{"type": "image", "source": media}]}).encode()
    job = capture_input(session.scope.session, admission, data, complete=True)
    assert job is not None
    job.finish(completed=False)
    await asyncio.gather(*session.tasks)
    (row,) = records
    assert row["body"]["content"][0]["source"][field] == "[masked]"
    assert value not in str(row) and "private-value" not in str(row)


@pytest.mark.parametrize(
    "case",
    [
        "input",
        "sse",
        "websocket",
        "reasoning",
        "reasoning_content",
        "reasoning_text",
        "signed_url",
        "userinfo",
        "summary",
        "unterminated",
        "oversize",
    ],
)
async def test_unsafe_exchange_is_a_metadata_only_gap(case, capture_sink, admission):
    session, records = capture_sink("copilot-responses")
    data = b'{"input":"synthetic"}'
    if case == "input":
        messages = [{"content": part} for part in ("ordinary", "Bea", "rer hidden-sentinel")]
        data = json.dumps({"messages": messages}).encode()
    job = capture_input(
        session.scope.session, admission, data, complete=True, websocket=case == "websocket"
    )
    assert job is not None
    if case == "oversize":
        job.add("provider", bytes(_LIMIT))
    elif case == "unterminated":
        job.add("provider", b'data: {"text":"hidden-sentinel"}\n', sse=True)
    elif case != "input":
        left, right = {
            "signed_url": ("https://files.example.test/?si", "g=hidden-sentinel"),
            "userinfo": ("https://reader:hid", "den-sentinel@files.example.test"),
        }.get(case, ("Bea", "rer hidden-sentinel"))
        for index, text in [(1, "ordinary"), (1, left), (2, "safe"), (1, right)]:
            delta = text if case in {"sse", "websocket", "signed_url", "userinfo"} else {case: text}
            event = json.dumps({"index": index, "delta": delta}).encode()
            if case != "websocket":
                job.add("provider", b"data: " + event + b"\n\n", sse=True)
            else:
                job.add("provider", event)
    job.finish(completed=False)
    await asyncio.gather(*session.tasks)
    (row,) = records
    assert row["body_state"] == ("size-limit" if case == "oversize" else "gap")
    assert not {"body", "events"} & row.keys()
    assert "hidden-sentinel" not in str(row)


async def test_short_heartbeat_outages_count_once_and_resume_only_fresh_input(
    admission, capture_sink, monkeypatch
):
    session, records = capture_sink("copilot-responses", exchange=False)
    session.revoke()
    attempts = []
    lease = {"X-Capture-Replica": "0", "X-Capture-Lease": "a" * 32}

    @asynccontextmanager
    async def heartbeat(url, *, headers, allow_redirects):
        attempts.append(headers["X-Capture-Interruptions"])
        if len(attempts) in {2, 3, 6}:
            raise TimeoutError
        yield Mock(status=204, headers=lease)

    async def between_heartbeats(delay):
        if len(attempts) in {2, 3, 6}:
            issued = session.issued
            capture_input(session.scope.session, admission, b'{"input":"missed"}', complete=True)
            assert session.issued == issued and not session.tasks and not session.collecting
        elif len(attempts) in {1, 4}:
            capture_input(session.scope.session, admission, b'{"input":"fresh"}', complete=True)
            await asyncio.gather(*session.tasks)
        elif len(attempts) == 7:
            raise asyncio.CancelledError

    session.client.head = heartbeat
    monkeypatch.setattr(asyncio, "sleep", between_heartbeats)
    with pytest.raises(asyncio.CancelledError):
        await session.verify()
    assert attempts == ["0", "0", "1", "1", "1", "1", "2"]
    assert [row["sequence"] for row in records] == [1, 2]
    assert all(row["body"] == {"input": "fresh"} for row in records)


async def test_stalled_failed_and_expired_capture_never_blocks_or_replays(admission, capture_sink):
    session, records = capture_sink("copilot-responses", exchange=False)
    gate = asyncio.Event()
    attempts = []
    post = session.client.post

    @asynccontextmanager
    async def unavailable(*args, **kwargs):
        attempts.append(1)
        if await gate.wait():
            raise TimeoutError
        yield

    def submit():
        return capture_input(
            session.scope.session, admission, b'{"input":"synthetic"}', complete=True
        )

    session.client.post = unavailable
    for _ in range(3):
        assert submit() is None
    assert session.issued == 3 and len(session.tasks) == 2
    gate.set()
    await asyncio.gather(*session.tasks)
    assert len(attempts) == 2 and not records
    session.client.post = post
    submit()
    await asyncio.gather(*session.tasks)
    (record,) = records
    assert record["sequence"] == 4 and "events" not in record
    session.lease = 0
    submit()
    assert session.issued == 4


async def test_wrong_binding_and_lost_lease_cannot_reopen_in_flight_data(admission, capture_sink):
    session, records = capture_sink("other")
    assert capture_input(session.scope.session, admission, b"{}", complete=True) is None
    assert session.issued == 0
    session, records = capture_sink("copilot-responses")
    job = capture_input(session.scope.session, admission, b'{"input":"retained"}', complete=True)
    assert job is not None
    job.add("provider", b'{"id":"retained"}')
    session.revoke()
    assert not job.data and not job.parts
    session.lease_id = "e" * 32
    session.lease = time.monotonic() + 10
    job.finish(completed=True)
    assert not session.tasks and not records


async def test_lease_loss_aborts_a_stalled_export_before_renewal(admission, capture_sink):
    session, records = capture_sink("copilot-responses", exchange=False)
    entered, release = asyncio.Event(), asyncio.Event()
    receive = session.client.post

    @asynccontextmanager
    async def stalled(*args, **kwargs):
        entered.set()
        await release.wait()
        async with receive(*args, **kwargs) as result:
            yield result

    session.client.post = stalled
    capture_input(session.scope.session, admission, b'{"input":"stale"}', complete=True)
    await asyncio.wait_for(entered.wait(), 2)
    tasks = list(session.tasks)
    session.revoke()
    session.lease_id = "e" * 32
    session.lease = time.monotonic() + 10
    release.set()
    await asyncio.gather(*tasks, return_exceptions=True)
    assert not session.tasks and not records
    capture_input(session.scope.session, admission, b'{"input":"fresh"}', complete=True)
    await asyncio.gather(*session.tasks)
    (fresh,) = records
    assert fresh["sequence"] == 2 and fresh["body"] == {"input": "fresh"}
