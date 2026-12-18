"""Test the concrete aio gRPC server transport limits."""

from __future__ import annotations

import asyncio
import base64
import json
import ssl
import subprocess
from threading import Event

import aiohttp
import grpc
import grpc.aio
import pytest

from agentgateway_extproc.config.settings import (
    MEBIBYTE,
    EngineSettings,
    NativeSettings,
    Settings,
    WebSocketSettings,
)
from agentgateway_extproc.controllers.websocket import WebSocketListener
from agentgateway_extproc.gen import ext_proc_pb2_grpc
from agentgateway_extproc.lib import gateway_tls
from agentgateway_extproc.lib.docling import DoclingClient
from agentgateway_extproc.lib.native_admission import NATIVE_ADMISSION, NATIVE_PROOF, NativeRequest
from agentgateway_extproc.lib.notice.preferences import NoticePreferencesClient
from agentgateway_extproc.main import create_grpc_server

from .conftest import body_request, header_request


@pytest.fixture(scope="module")
def certificates(tmp_path_factory):
    root = tmp_path_factory.mktemp("gateway")

    def openssl(*args):
        subprocess.run(["openssl", *args], cwd=root, capture_output=True, check=True)

    new = ("req", "-new", "-nodes", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1")
    openssl(
        *new, "-x509", "-days", "1", "-subj", "/CN=test-ca", "-keyout", "ca.key", "-out", "ca.crt"
    )
    for name in ("tls", "infra-agentgateway-extproc-client", "other-workload"):
        purpose = "serverAuth\nsubjectAltName=IP:127.0.0.1" if name == "tls" else "clientAuth"
        (root / "ext").write_text(f"basicConstraints=CA:FALSE\nextendedKeyUsage={purpose}\n")
        openssl(*new, "-subj", f"/CN={name}", "-keyout", f"{name}.key", "-out", "req.csr")
        openssl(
            "x509",
            "-req",
            "-in",
            "req.csr",
            "-CA",
            "ca.crt",
            "-CAkey",
            "ca.key",
            "-CAcreateserial",
            "-days",
            "1",
            "-extfile",
            "ext",
            "-out",
            f"{name}.crt",
        )
    return root


@pytest.fixture
def ingress(certificates, monkeypatch):
    monkeypatch.setattr(gateway_tls, "_TLS", certificates)
    return certificates


def _client_credentials(root, name="infra-agentgateway-extproc-client"):
    return grpc.ssl_channel_credentials(
        (root / "ca.crt").read_bytes(),
        (root / f"{name}.key").read_bytes() if name else None,
        (root / f"{name}.crt").read_bytes() if name else None,
    )


async def test_ingress_rejects_missing_and_unrelated_peer(ingress, engine_client, unused_tcp_port):
    settings = Settings(
        engine=EngineSettings(
            ca_cert=str(ingress / "ca.crt"),
            client_cert=str(ingress / "other-workload.crt"),
            client_key=str(ingress / "other-workload.key"),
        ),
        websocket=WebSocketSettings(enabled=True, port=unused_tcp_port),
    )
    server = create_grpc_server(settings, engine_client)
    port = server.add_secure_port("127.0.0.1:0", gateway_tls.grpc_credentials())
    listener = WebSocketListener(
        settings,
        engine_client,
        DoclingClient(settings.docling),
        NoticePreferencesClient(settings.notice_preferences),
    )
    await server.start()
    try:
        await listener.start()
        for name, status in (
            (None, grpc.StatusCode.UNAVAILABLE),
            ("other-workload", grpc.StatusCode.PERMISSION_DENIED),
        ):
            async with grpc.aio.secure_channel(
                f"127.0.0.1:{port}", _client_credentials(ingress, name)
            ) as channel:
                # The rejection must not require sending a ProcessingRequest.
                call = ext_proc_pb2_grpc.ExternalProcessorStub(channel).Process(timeout=3)
                assert await call.code() == status
        url = f"https://127.0.0.1:{unused_tcp_port}/"
        async with aiohttp.ClientSession() as client:
            tls = ssl.create_default_context(cafile=str(ingress / "ca.crt"))
            with pytest.raises(aiohttp.ClientConnectionError):
                await client.get(url, ssl=tls)
            for name, expected in (
                ("other-workload", 403),
                ("infra-agentgateway-extproc-client", 400),
            ):
                tls = ssl.create_default_context(cafile=str(ingress / "ca.crt"))
                tls.load_cert_chain(ingress / f"{name}.crt", ingress / f"{name}.key")
                async with client.get(url, ssl=tls) as response:
                    # Only the gateway reaches application-level upgrade validation.
                    assert response.status == expected
    finally:
        await listener.close()
        await server.stop(grace=None)


async def test_aio_server_receives_processing_message_above_four_mibibytes(
    engine_client, caplog, monkeypatch, ingress
) -> None:
    settings = Settings(
        grpc_maximum_concurrent_rpcs=4,
        grpc_max_receive_message_bytes=56 * MEBIBYTE + 65_536,
        native=NativeSettings(enabled=True),
    )
    server = create_grpc_server(settings, engine_client)
    port = server.add_secure_port("127.0.0.1:0", gateway_tls.grpc_credentials())
    await server.start()
    channel = grpc.aio.secure_channel(
        f"127.0.0.1:{port}",
        _client_credentials(ingress),
        options=[
            ("grpc.max_send_message_length", settings.grpc_max_receive_message_bytes),
            ("grpc.max_receive_message_length", settings.grpc_max_receive_message_bytes),
        ],
    )

    async def requests(large=True):
        yield header_request()
        if large:
            yield body_request(b"x" * (4 * 1_048_576 + 1), end_of_stream=False)

    async def native_requests(
        path, payload=None, *, operation="document-source", request_id="large-native-upload"
    ):
        whisper = operation == "audio-transcriptions"
        destination = "self-hosted/stt-general" if whisper else "self-hosted/docling-standard"
        metadata = {
            "contract_version": 1,
            "request_id": request_id,
            "principal_id": "app-principal",
            "binding_id": "self-hosted",
            "destination_id": destination,
            "operation_id": operation,
            "policy_revision": "example-revision",
            "permissions": ["llm:invoke", f"model:{destination}:invoke"],
            "upstream_model": "different/native-stt" if whisper else None,
            "max_request_bytes": (26 if whisper else 56) * MEBIBYTE,
            "max_file_bytes": (25 if whisper else 20) * MEBIBYTE,
            "max_total_file_bytes": (25 if whisper else 40) * MEBIBYTE,
        }
        content_type = "multipart/form-data; boundary=example" if whisper else "application/json"
        method = "GET" if payload is None else "POST"
        header = header_request(
            {":method": method, ":path": path, "content-type": content_type},
            end_of_stream=payload is None,
            policy=None,
        )
        header.metadata_context.filter_metadata[NATIVE_ADMISSION].update(metadata)
        yield header
        if payload is not None:
            body = body_request(payload, policy=None)
            body.metadata_context.filter_metadata[NATIVE_ADMISSION].update(metadata)
            yield body

    try:
        stub = ext_proc_pb2_grpc.ExternalProcessorStub(channel)
        responses = [response async for response in stub.Process(requests())]
        mismatched = stub.Process(metadata=(("x-request-id", "stream-open-id"),))
        await mismatched.write(header_request())
        rejected = await asyncio.wait_for(mismatched.read(), timeout=5)
        assert rejected.immediate_response.status.code == 503
        assert json.loads(rejected.immediate_response.body)["error"] == {
            "message": "Processing failed: invalid_metadata (TrustedMetadataError); "
            "request_id=stream-open-id",
            "code": "processing_failed",
            "request_id": "stream-open-id",
        }
        assert any(
            item.header.key == "x-request-id" and item.header.value == "stream-open-id"
            for item in rejected.immediate_response.headers.set_headers
        )
        assert "request_id=stream-open-id" in caplog.text
        assert await mismatched.read() is grpc.aio.EOF
        await mismatched.done_writing()
        active = [stub.Process() for _ in range(settings.grpc_maximum_concurrent_rpcs)]
        await asyncio.gather(*(call.write(header_request()) for call in active))
        assert all(
            reply.HasField("request_headers")
            for reply in await asyncio.gather(*(call.read() for call in active))
        )
        busy = stub.Process(metadata=(("x-request-id", "overload-request"),))
        # No ProcessingRequest is sent: stream-open metadata must suffice for app admission.
        overload = await asyncio.wait_for(busy.read(), timeout=5)
        assert overload.immediate_response.status.code == 503
        assert all(
            item.header.key != "x-neurwerk-native-admission"
            for item in overload.immediate_response.headers.set_headers
        )
        error = json.loads(overload.immediate_response.body)["error"]
        assert error["request_id"] == "overload-request"
        assert error["code"] == "capacity_unavailable"
        assert any(
            item.header.key == "x-request-id" and item.header.value == error["request_id"]
            for item in overload.immediate_response.headers.set_headers
        )
        assert (
            "request_id=overload-request http.status=503 reason=capacity_unavailable" in caplog.text
        )
        assert any(
            item.header.key == "retry-after"
            for item in overload.immediate_response.headers.set_headers
        )
        assert await busy.read() is grpc.aio.EOF
        await busy.done_writing()
        metadata = (("x-request-id", "large-native-upload"),)
        soft_limit = stub.Process(metadata=metadata, timeout=5)
        native_headers = native_requests("/v1/convert/source", b"")
        await soft_limit.write(await anext(native_headers))
        await native_headers.aclose()
        soft_denial = await soft_limit.read()
        assert soft_denial.immediate_response.status.code == 503
        assert NATIVE_PROOF not in soft_denial.dynamic_metadata.fields
        assert [
            item.header.value
            for item in soft_denial.immediate_response.headers.set_headers
            if item.header.key == "x-neurwerk-native-admission"
        ] == ["not-forwarded"]
        assert await soft_limit.read() is grpc.aio.EOF
        await soft_limit.done_writing()
        invalid = stub.Process(metadata=metadata, timeout=5)
        invalid_headers = native_requests("/v1/convert/source", b"")
        unauthorized = await anext(invalid_headers)
        unauthorized.metadata_context.filter_metadata[NATIVE_ADMISSION].fields[
            "permissions"
        ].list_value.values[1].string_value = "model:wrong:invoke"
        await invalid.write(unauthorized)
        await invalid_headers.aclose()
        invalid_denial = await invalid.read()
        assert invalid_denial.immediate_response.status.code == 503
        assert not [
            item
            for item in invalid_denial.immediate_response.headers.set_headers
            if item.header.key == "x-neurwerk-native-admission"
        ]
        assert await invalid.read() is grpc.aio.EOF
        await invalid.done_writing()
        for call in active:
            call.cancel()
        await asyncio.gather(*(call.code() for call in active))
        # Cancellation must release admission without restarting the process.
        admitted = False
        for _ in range(50):
            await asyncio.sleep(0.01)
            try:
                recovered = [response async for response in stub.Process(requests(large=False))]
            except grpc.aio.AioRpcError as error:
                assert error.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
                continue
            if recovered[0].HasField("request_headers"):
                admitted = True
                break
        assert admitted
        token = base64.b64encode(b"x" * (20 * MEBIBYTE)).decode()
        source = {"kind": "file", "filename": "example.txt", "base64_string": token}
        payload = json.dumps({"sources": [source, source]}).encode()
        document = [
            reply
            async for reply in stub.Process(
                native_requests("/v1/convert/source", payload), metadata=metadata
            )
        ]
        assert len(document) == 2
        assert document[-1].HasField("request_body")
        assert NATIVE_PROOF in document[-1].dynamic_metadata.fields
        assert not document[-1].request_body.response.HasField("body_mutation")
        del token, source, payload
        await _exercise_whisper_overlap(stub, native_requests, monkeypatch)

        upload = stub.Process(metadata=metadata, timeout=5)
        upload_messages = native_requests("/v1/convert/source", b"")
        await upload.write(await anext(upload_messages))
        await upload_messages.aclose()
        assert (await upload.read()).HasField("request_headers")
        for operation, path in (
            ("document-status", "/self-hosted/api/v1/document/status/safe-job?wait=1"),
            ("document-result", "/self-hosted/api/v1/document/result/safe-job"),
        ):
            poll = [
                reply
                async for reply in stub.Process(
                    native_requests(path, operation=operation), metadata=metadata, timeout=5
                )
            ]
            assert len(poll) == 1
            assert poll[0].HasField("request_headers")
            proof = poll[0].dynamic_metadata.fields[NATIVE_PROOF].struct_value
            assert proof.fields["operation_id"].string_value == operation
        competing = [
            reply
            async for reply in stub.Process(
                native_requests("/v1/convert/source", b"{}"), metadata=metadata, timeout=5
            )
        ]
        assert len(competing) == 1
        assert competing[0].immediate_response.status.code == 503
        assert NATIVE_PROOF not in competing[0].dynamic_metadata.fields
        assert [
            item.header.value
            for item in competing[0].immediate_response.headers.set_headers
            if item.header.key == "x-neurwerk-native-admission"
        ] == ["not-forwarded"]
        upload.cancel()
        await upload.code()
    finally:
        await channel.close()
        await server.stop(grace=None)

    assert responses[0].HasField("request_headers")
    assert responses[-1].immediate_response.status.code == 400


_WHISPER_PATH = "/v1/audio/transcriptions"
_WHISPER_OPERATION = "audio-transcriptions"


async def _expect_native_busy(stub, native_requests, path, operation, request_id):
    replies = [
        reply
        async for reply in stub.Process(
            native_requests(path, b"", operation=operation, request_id=request_id),
            metadata=(("x-request-id", request_id),),
            timeout=5,
        )
    ]
    assert len(replies) == 1
    response = replies[0]
    assert response.immediate_response.status.code == 503
    assert NATIVE_PROOF not in response.dynamic_metadata.fields
    assert any(
        header.header.key == "x-neurwerk-native-admission"
        and header.header.value == "not-forwarded"
        for header in response.immediate_response.headers.set_headers
    )


async def _check_released_whisper_unit(stub, native_requests):
    for _ in range(50):
        recovered = stub.Process(metadata=(("x-request-id", "recovered"),), timeout=5)
        messages = native_requests(
            _WHISPER_PATH, b"", operation=_WHISPER_OPERATION, request_id="recovered"
        )
        await recovered.write(await anext(messages))
        await messages.aclose()
        ack = await recovered.read()
        try:
            if ack.HasField("request_headers"):
                # The new request took just the cancelled request's unit.
                await _expect_native_busy(
                    stub, native_requests, _WHISPER_PATH, _WHISPER_OPERATION, "still-busy"
                )
                return
            assert ack.immediate_response.status.code == 503
        finally:
            recovered.cancel()
            await recovered.code()
        await asyncio.sleep(0.01)
    raise AssertionError("cancelled validator did not release its unit")


async def _start_whisper_uploads(calls, messages):
    for call, stream in zip(calls, messages, strict=True):
        await call.write(await anext(stream))
    for ack in await asyncio.gather(*(call.read() for call in calls)):
        assert ack.HasField("request_headers")
        assert NATIVE_PROOF not in ack.dynamic_metadata.fields
    for call, stream in zip(calls, messages, strict=True):
        await call.write(await anext(stream))
        await call.done_writing()


async def _exercise_whisper_overlap(stub, native_requests, monkeypatch):
    prefix = (
        b'--example\r\nContent-Disposition: form-data; name="file"; filename="example.wav"\r\n\r\n'
        + b"x" * (25 * MEBIBYTE)
        + b'\r\n--example\r\nContent-Disposition: form-data; name="model"\r\n\r\n'
        + b'self-hosted/stt-general\r\n--example\r\nContent-Disposition: form-data; name="prompt"'
        + b"\r\n\r\n"
    )
    ending = b"\r\n--example--\r\n"
    audio = prefix + b"p" * (26 * MEBIBYTE - len(prefix) - len(ending)) + ending
    del prefix
    validate_body = NativeRequest.validate_body
    gates = {}

    def finish_validation(native, body):
        replacement = validate_body(native, body)
        if native.admission.request_id in gates:
            validated, finish = gates[native.admission.request_id]
            validated.set()
            assert finish.wait(10)
        return replacement

    monkeypatch.setattr(NativeRequest, "validate_body", finish_validation)
    for cancel_first in (False, True):
        ids = [f"overlap-{int(cancel_first)}-{slot}" for slot in (1, 2)]
        gates.update({request_id: (Event(), Event()) for request_id in ids})
        calls = [
            stub.Process(metadata=(("x-request-id", request_id),), timeout=10) for request_id in ids
        ]
        messages = [
            native_requests(
                _WHISPER_PATH, audio, operation=_WHISPER_OPERATION, request_id=request_id
            )
            for request_id in ids
        ]
        try:
            await _start_whisper_uploads(calls, messages)
            assert all(
                await asyncio.gather(
                    *(asyncio.to_thread(gates[request_id][0].wait, 5) for request_id in ids)
                )
            )
            if cancel_first:
                calls[0].cancel()
                assert await calls[0].code() == grpc.StatusCode.CANCELLED
            await _expect_native_busy(
                stub, native_requests, _WHISPER_PATH, _WHISPER_OPERATION, "third-whisper"
            )
            await _expect_native_busy(
                stub, native_requests, "/v1/convert/source", "document-source", "blocked-docling"
            )
            if cancel_first:
                gates[ids[0]][1].set()
                await _check_released_whisper_unit(stub, native_requests)
            for request_id in ids:
                gates[request_id][1].set()
            for call, request_id in zip(
                calls[int(cancel_first) :], ids[int(cancel_first) :], strict=True
            ):
                reply = await call.read()
                proof = reply.dynamic_metadata.fields[NATIVE_PROOF].struct_value
                assert proof.fields["request_id"].string_value == request_id
                assert reply.request_body.response.body_mutation.body == audio.replace(
                    b"self-hosted/stt-general", b"different/native-stt", 1
                )
                assert await call.read() is grpc.aio.EOF
        finally:
            for request_id in ids:
                gates[request_id][1].set()
            for stream in messages:
                await stream.aclose()
