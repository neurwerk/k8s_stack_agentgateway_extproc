"""Fail-closed Engine errors at the gRPC boundary."""

from __future__ import annotations

import json
from unittest.mock import Mock

import grpc
import httpx
import pytest

from agentgateway_extproc.config.client_profiles import ClientProfiles
from agentgateway_extproc.config.settings import EngineSettings, NativeSettings, Settings
from agentgateway_extproc.controllers.grpc_servicer import ExtProcServicer
from agentgateway_extproc.lib.engine.client import EngineClient
from agentgateway_extproc.lib.native_admission import NATIVE_ADMISSION, NATIVE_PROOF
from agentgateway_extproc.lib.pipeline.profiles import DISCOVERY
from agentgateway_extproc.models.exceptions import ENGINE_ERROR_CONTRACT

from .conftest import body_request, header_request, mock_http_session, request_json, segment_reply

ERROR_CASES = tuple((code, *contract) for code, contract in ENGINE_ERROR_CONTRACT.items())


class StreamAbortedError(Exception):
    pass


class FakeAioContext:
    def __init__(self) -> None:
        """Capture one safe abort status for assertions."""
        self.code: grpc.StatusCode | None = None
        self.details = ""

    async def abort(self, code: grpc.StatusCode, details: str = "") -> None:
        self.code = code
        self.details = details
        raise StreamAbortedError


@pytest.mark.parametrize("failure", ["transport", "analysis"])
async def test_grpc_servicer_returns_503_on_engine_failure(engine_reply, failure) -> None:
    """Unavailable or invalid analysis cannot emit claimed inspection facts."""

    async def handler(request: httpx.Request) -> httpx.Response:
        if failure == "analysis":
            engine_reply["analysis"]["scan_performed"] = False
            return httpx.Response(200, json=segment_reply(engine_reply), request=request)
        raise httpx.ConnectError("offline", request=request)

    client = EngineClient(
        EngineSettings(base_url="https://pii-engine.test"),
        mock_http_session(
            transport=httpx.MockTransport(handler), base_url="https://pii-engine.test"
        ),
    )
    servicer = ExtProcServicer(client)

    async def requests():
        yield header_request()
        yield body_request(request_json())

    responses = [response async for response in servicer.Process(requests(), object())]
    assert responses[-1].immediate_response.status.code == 503
    assert all(not response.dynamic_metadata.fields for response in responses)


@pytest.mark.parametrize(("code", "status", "message", "retryable"), ERROR_CASES)
async def test_grpc_servicer_propagates_valid_typed_engine_errors(
    code: str, status: int, message: str, retryable: bool, caplog
) -> None:
    """Validated rejections retain fixed statuses and OpenAI-compatible safe fields."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status,
            json={
                "api_version": "v1",
                "error": {"code": code, "message": message, "retryable": retryable},
            },
            request=request,
        )

    client = EngineClient(
        EngineSettings(base_url="https://pii-engine.test"),
        mock_http_session(
            transport=httpx.MockTransport(handler), base_url="https://pii-engine.test"
        ),
    )
    servicer = ExtProcServicer(client)

    async def requests():
        yield header_request()
        yield body_request(request_json())

    responses = [response async for response in servicer.Process(requests(), object())]
    immediate = responses[-1].immediate_response
    assert immediate.status.code == status
    payload = json.loads(immediate.body)
    request_id = payload["error"].pop("request_id")
    assert len(request_id) == 32
    assert any(
        item.header.key == "x-request-id" and item.header.value == request_id
        for item in immediate.headers.set_headers
    )
    assert payload == {
        "error": {
            "message": message,
            "type": "pii_engine_error",
            "param": None,
            "code": code,
            "retryable": retryable,
        }
    }
    assert immediate.headers.set_headers[0].header.value == "application/json"
    assert message in caplog.text  # The validated fixed message is safe diagnostic context.


async def test_grpc_servicer_does_not_forward_invalid_engine_error_body(caplog) -> None:
    """Malformed upstream failures become a generic 503 without payload or log leakage."""
    upstream_text = "private upstream error body"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"detail": upstream_text}, request=request)

    client = EngineClient(
        EngineSettings(base_url="https://pii-engine.test"),
        mock_http_session(
            transport=httpx.MockTransport(handler), base_url="https://pii-engine.test"
        ),
    )
    servicer = ExtProcServicer(client)

    async def requests():
        yield header_request()
        yield body_request(request_json())

    responses = [response async for response in servicer.Process(requests(), object())]
    immediate = responses[-1].immediate_response
    assert immediate.status.code == 503
    assert json.loads(immediate.body)["error"]["code"] == "processing_failed"
    assert (
        "invalid_engine_reply (InvalidEngineReplyError"
        in json.loads(immediate.body)["error"]["message"]
    )
    assert upstream_text not in caplog.text


async def test_only_authorized_bodyless_discovery_can_skip_inspection(client_profiles) -> None:
    client = Mock(spec=EngineClient)
    revision = client_profiles["policyRevision"]
    settings = Settings(
        client_profiles=ClientProfiles.model_validate(client_profiles),
        client_policy_revision=revision,
    )
    policy = {"provider_id": "github-copilot", "policy_revision": revision, "path": "/models"}
    headers = {
        ":method": "GET",
        ":path": "/models",
        "authorization": "Bearer synthetic",
        "editor-version": "copilot/1.0.104-3",
        "x-private-client": "discard",
    }

    async def process(fields, rules=policy, *, terminal=True, mixed=False, config=settings):
        async def requests():
            request = header_request(fields, end_of_stream=terminal, policy=None)
            metadata = request.metadata_context.filter_metadata
            metadata[DISCOVERY].update(rules)
            if mixed:
                metadata["neurwerk.destination_policy"].update({"contract_version": 6})
            yield request

        service = ExtProcServicer(client, config)
        (reply,) = [item async for item in service.Process(requests(), object())]
        return reply

    ok = await process(headers)
    assert list(ok.request_headers.response.header_mutation.remove_headers) == ["x-private-client"]
    for denied in (
        await process(headers, config=Settings()),
        await process(headers, mixed=True),
        await process(headers, terminal=False),
        await process(headers, policy | {"provider_id": "other"}),
        await process(headers, policy | {"policy_revision": "f" * 64}),
        await process(headers | {":method": "POST"}),
        await process(headers | {":path": "/responses"}),
        await process({":method": "GET", "authorization": "Bearer test"}, policy | {"path": None}),
        await process(headers | {"content-length": "1"}),
        await process(headers | {"transfer-encoding": "chunked"}),
        await process(headers | {"upgrade": "websocket"}),
        await process(headers | {"editor-version": "client/1 private"}),
    ):
        assert denied.immediate_response.status.code == 403
    client.analyze_request.assert_not_called()


async def test_header_only_request_fails_closed(engine_client) -> None:
    """A header-only LLM request cannot bypass engine analysis."""
    servicer = ExtProcServicer(engine_client)

    async def requests():
        yield header_request(end_of_stream=True)

    responses = [response async for response in servicer.Process(requests(), object())]
    assert responses[-1].immediate_response.status.code == 400


async def test_incomplete_request_stream_fails_closed(engine_client) -> None:
    """Closing the gRPC stream before the request body produces a denial."""
    servicer = ExtProcServicer(engine_client)

    async def requests():
        yield header_request()

    responses = [response async for response in servicer.Process(requests(), object())]
    assert responses[-1].immediate_response.status.code == 400

    servicer = ExtProcServicer(
        engine_client,
        Settings(
            native=NativeSettings(
                enabled=True,
                max_request_bytes=1024,
                whisper_max_request_bytes=1024,
                whisper_max_file_bytes=512,
            )
        ),
    )
    context = Mock()
    context.invocation_metadata.return_value = (("x-request-id", "native-incomplete"),)
    admission = {
        "contract_version": 1,
        "request_id": "native-incomplete",
        "principal_id": "app-principal",
        "binding_id": "self-hosted",
        "destination_id": "self-hosted/stt-general",
        "operation_id": "audio-transcriptions",
        "policy_revision": "example-revision",
        "permissions": ["llm:invoke", "model:self-hosted/stt-general:invoke"],
        "upstream_model": "different/native-stt",
        "max_request_bytes": 1024,
        "max_file_bytes": 512,
        "max_total_file_bytes": 512,
    }

    async def native_requests(*chunks):
        first = header_request(
            {
                ":method": "POST",
                ":path": "/v1/audio/transcriptions",
                "content-type": "multipart/form-data; boundary=example",
            },
            policy=None,
        )
        first.metadata_context.filter_metadata[NATIVE_ADMISSION].update(admission)
        yield first
        for content, final in chunks:
            message = body_request(content, end_of_stream=final, policy=None)
            if content or not final:
                message.metadata_context.filter_metadata[NATIVE_ADMISSION].update(admission)
            yield message

    payload = (
        b'--example\r\nContent-Disposition: form-data; name="file"; filename="example.wav"'
        b'\r\n\r\nfile\r\n--example\r\nContent-Disposition: form-data; name="model"\r\n\r\n'
        b"self-hosted/stt-general\r\n"
    )
    for chunks, status in (
        (((b"x" * 512, False), (b"x" * 513, True)), 413),
        (((payload, False),), 400),
        (((payload, True),), 400),
    ):
        responses = [reply async for reply in servicer.Process(native_requests(*chunks), context)]
        assert responses[0].HasField("request_headers")
        assert responses[-1].immediate_response.status.code == status
        assert all(NATIVE_PROOF not in reply.dynamic_metadata.fields for reply in responses)

    active = servicer.Process(native_requests(), context)
    try:
        assert (await anext(active)).HasField("request_headers")
        busy = [reply async for reply in servicer.Process(native_requests(), context)]
        assert busy[0].immediate_response.status.code == 503
    finally:
        await active.aclose()
    recovered = [
        reply
        async for reply in servicer.Process(
            native_requests((payload + b"--example--\r\n", False), (b"", True)), context
        )
    ]
    assert NATIVE_PROOF in recovered[-1].dynamic_metadata.fields
