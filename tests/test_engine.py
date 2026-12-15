"""Test strict engine transport and response validation."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import cast, override
from unittest.mock import MagicMock, patch

import httpx
import pytest
from neurwerk_request_segments import parse_request
from pydantic import ValidationError

from agentgateway_extproc.config.settings import EngineSettings
from agentgateway_extproc.lib.engine.client import EngineClient
from agentgateway_extproc.models.engine import EngineChatRequest, VisualFindings
from agentgateway_extproc.models.exceptions import (
    ENGINE_ERROR_CONTRACT,
    MAX_ENGINE_ERROR_MESSAGE_LENGTH,
    EnginePolicyError,
    EngineUnavailableError,
    InvalidEngineReplyError,
)
from tests.conftest import segment_reply

from .conftest import mock_http_session

ERROR_CASES = tuple((code, *contract) for code, contract in ENGINE_ERROR_CONTRACT.items())
MAX_ENGINE_RESPONSE_BYTES = 10_485_760


def _chat(text: str = "hello") -> EngineChatRequest:
    return EngineChatRequest.model_validate(
        {"model": "test", "messages": [{"role": "user", "content": text}]}
    )


@pytest.mark.parametrize(
    "case",
    [
        "pass",
        "block",
        "reroute",
        "face",
        "fake-pii",
        "transform",
        "count",
        "scan",
        "mutate",
        "omitted",
    ],
)
async def test_source_only_reply_keeps_policy_separate_from_text_scans(engine_reply, case):
    source = "MCP_TOOL_SALESFORCE"
    original = _chat("business text")
    row = {
        "entity_type": source,
        "action": "pass",
        "detected_count": 2 if case == "count" else 1,
        "transformed_count": 0,
        "unique_transformed_count": 0,
    }
    engine_reply.update(
        decision="pass",
        entities=[] if case == "omitted" else [source],
        entity_counts={} if case == "omitted" else {source: row["detected_count"]},
        applied_actions=["pass"],
        request=original.model_dump(exclude_unset=True),
        reversal={},
        notices={"request": [], "response": []},
        report={"rows": [] if case == "omitted" else [row]},
    )
    engine_reply["analysis"].update(scan_performed=False, duration_ms=None)
    findings = None
    if case in {"block", "reroute"}:
        row["action"] = case
        engine_reply.update(decision=case, applied_actions=[case], remote_allowed=False)
        if case == "block":
            engine_reply["request"] = None
        else:
            engine_reply["route_class"] = "local"
    elif case == "face":
        findings = VisualFindings.model_validate({"faces": {"scan_status": "complete", "count": 1}})
        engine_reply.update(
            decision="apply_actions",
            applied_actions=["text-only"],
            entities=["FACE", source],
            entity_counts={"FACE": 1, source: 1},
            visual_findings=findings.model_dump(),
        )
        engine_reply["report"]["rows"].insert(
            0, {**row, "entity_type": "FACE", "action": "text-only"}
        )
    elif case == "fake-pii":
        row["entity_type"] = "PERSON"
        engine_reply.update(entities=["PERSON"], entity_counts={"PERSON": 1})
    elif case == "transform":
        row.update(action="mask", transformed_count=1, unique_transformed_count=1)
        engine_reply.update(decision="apply_actions", applied_actions=["mask"])
    elif case == "scan":
        engine_reply["analysis"].update(scan_performed=True, duration_ms=1)
    elif case == "mutate":
        engine_reply["request"]["messages"][0]["content"] = "changed"

    def analyze(request):
        wire = json.loads(request.content)
        assert wire["text_pii_enabled"] is False and wire["mcp_sources"] == [source]
        return httpx.Response(200, json=segment_reply(engine_reply))

    async with mock_http_session(transport=httpx.MockTransport(analyze)) as http:
        client = EngineClient(EngineSettings(base_url="https://engine.example.test"), http)
        if case in {"pass", "block", "reroute", "face"}:
            reply = await client.analyze_request(
                original,
                "a" * 64,
                text_pii_enabled=False,
                mcp_sources=[source, source],
                document=findings is not None,
                visual_findings=findings,
            )
            assert reply.decision == ("apply_actions" if case == "face" else case)
        else:
            with pytest.raises(InvalidEngineReplyError):
                await client.analyze_request(
                    original, "a" * 64, text_pii_enabled=False, mcp_sources=[source]
                )


@pytest.mark.parametrize(
    "case", ["cached", "conflict-block", "current-text-row", "mutated", "reversal", "scan"]
)
async def test_source_only_cached_reroute_preserves_historical_text_evidence(engine_reply, case):
    source = "MCP_TOOL_SALESFORCE"
    original = _chat("current business text")
    row = {
        "entity_type": source,
        "action": "pass",
        "detected_count": 1,
        "transformed_count": 0,
        "unique_transformed_count": 0,
    }
    # The combined reply keeps historical IBAN entities, but reports only current sources.
    engine_reply.update(
        decision="reroute",
        remote_allowed=False,
        route_class="local",
        entities=["IBAN_CODE", source],
        entity_counts={"IBAN_CODE": 1, source: 1},
        applied_actions=["pass", "reroute"],
        request=original.model_dump(exclude_unset=True),
        reversal={},
        report={"rows": [row]},
    )
    engine_reply["analysis"].update(
        source="current_request",
        scan_performed=False,
        duration_ms=None,
        cached_decision_applied=True,
    )
    if case == "conflict-block":
        engine_reply.update(
            decision="block",
            route_class=None,
            applied_actions=["block"],
            request=None,
            report={
                "rows": [
                    {**row, "entity_type": "IBAN_CODE", "action": "block"},
                    {**row, "action": "block"},
                ]
            },
        )
    elif case == "current-text-row":
        engine_reply["report"]["rows"].insert(
            0, {**row, "entity_type": "IBAN_CODE", "action": "reroute"}
        )
    elif case == "mutated":
        engine_reply["request"]["messages"][0]["content"] = "changed"
    elif case == "reversal":
        engine_reply["reversal"] = {"<REV_PERSON_0123456789abcdef_fedcba9876543210>": "Jane Doe"}
    elif case == "scan":
        engine_reply["analysis"].update(scan_performed=True, duration_ms=1)
    client = _client_returning(200, json.dumps(segment_reply(engine_reply)).encode())
    try:
        if case in {"cached", "conflict-block"}:
            reply = await client.analyze_request(
                original, "a" * 64, text_pii_enabled=False, mcp_sources=[source]
            )
            assert reply.decision == ("block" if case == "conflict-block" else "reroute")
            assert reply.route_class == (None if case == "conflict-block" else "local")
            assert reply.request == (None if case == "conflict-block" else original)
            assert reply.entities == ["IBAN_CODE", source]
        else:
            with pytest.raises(InvalidEngineReplyError):
                await client.analyze_request(
                    original, "a" * 64, text_pii_enabled=False, mcp_sources=[source]
                )
    finally:
        await client._client.close()


class ChunkedResponseStream(httpx.AsyncByteStream):
    """Yield controlled decoded HTTP response chunks without Content-Length."""

    def __init__(self, content: bytes, chunk_size: int = 1_048_576, delay: float = 0) -> None:
        """Store response bytes and the deterministic transport chunk size."""
        self.content = content
        self.chunk_size = chunk_size
        self.delay = delay
        self.emitted_chunks = 0

    @override
    async def __aiter__(self) -> AsyncIterator[bytes]:
        """Yield each configured response chunk."""
        for offset in range(0, len(self.content), self.chunk_size):
            self.emitted_chunks += 1
            yield self.content[offset : offset + self.chunk_size]
            if self.delay:
                await asyncio.sleep(self.delay)


def _client_returning(status: int, content: bytes) -> EngineClient:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, content=content, request=request)

    return EngineClient(
        EngineSettings(base_url="https://pii-engine.test"),
        mock_http_session(
            transport=httpx.MockTransport(handler), base_url="https://pii-engine.test"
        ),
    )


def _client_streaming(status: int, content: bytes) -> EngineClient:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status,
            stream=ChunkedResponseStream(content),
            request=request,
        )

    return EngineClient(
        EngineSettings(base_url="https://pii-engine.test"),
        mock_http_session(
            transport=httpx.MockTransport(handler), base_url="https://pii-engine.test"
        ),
    )


def _padded_json(payload: dict[str, object], size: int) -> bytes:
    if "request" in payload:
        payload = segment_reply(payload)
    content = json.dumps(payload, separators=(",", ":")).encode()
    assert len(content) <= size
    return content + b" " * (size - len(content))


def test_engine_readiness_deadline_is_bounded_below_probe_timeout() -> None:
    """Reject readiness deadlines that can outlast the Kubernetes HTTP probe."""
    with pytest.raises(ValidationError):
        EngineSettings(readiness_timeout=1.01)


def test_engine_client_loads_mtls_identity_into_verification_context() -> None:
    """Use one SSL context so HTTPX presents the client certificate reliably."""
    context = MagicMock()
    settings = EngineSettings(
        base_url="https://pii-engine.test",
        ca_cert="ca.crt",
        client_cert="tls.crt",
        client_key="tls.key",
    )

    with (
        patch("agentgateway_extproc.lib.engine.client.ssl.create_default_context") as create,
        patch("agentgateway_extproc.lib.engine.client.create_session") as async_client,
    ):
        create.return_value = context
        EngineClient(settings)

    create.assert_called_once_with(cafile="ca.crt")
    context.load_cert_chain.assert_called_once_with(certfile="tls.crt", keyfile="tls.key")
    assert async_client.call_args.kwargs["tls"] is context
    assert "cert" not in async_client.call_args.kwargs


async def test_engine_client_posts_typed_request(engine_client: EngineClient) -> None:
    """A valid engine response is parsed into the typed reply model."""
    result = await engine_client.analyze_request(
        _chat(),
        "a" * 64,
    )
    assert next(iter(result.reversal.values())) == "Jane Doe"


@pytest.mark.parametrize("document", [False, True])
async def test_segment_wire_excludes_provider_controls_and_preserves_them_locally(
    engine_reply, document
):
    payload = {
        "model": "test",
        "messages": [{"role": "user", "content": "Jane Doe"}],
        "store": False,
        "max_tokens": None,
        "metadata": {"opaque": "local-only"},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v2/adapter/analyze-segments"
        assert json.loads(request.content) == {
            "api_version": "v2",
            "request_kind": "chat",
            "scope": "request" if document else "session",
            "segments": [{"id": "s0", "text": "Jane Doe"}],
            "text_pii_enabled": True,
            "attachments_present": False,
        }
        return httpx.Response(200, json=segment_reply(engine_reply))

    async with mock_http_session(transport=httpx.MockTransport(handler)) as http:
        client = EngineClient(EngineSettings(base_url="https://pii-engine.test"), http)
        reply = await client.analyze_request(parse_request(payload), "a" * 64, document=document)
    assert reply.request is not None
    wire = reply.request.model_dump(exclude_unset=True)
    assert wire["store"] is False and wire["max_tokens"] is None
    assert wire["metadata"] == payload["metadata"]
    assert "stream" not in wire


@pytest.mark.parametrize(
    "segments",
    [
        None,
        [],
        [{"id": "s1", "text": "MASK"}],
        [{"id": "s0", "text": "MASK"}, {"id": "s0", "text": "MASK"}],
    ],
)
async def test_segment_reply_requires_exact_identity_sequence(engine_reply, segments):
    wire = {**segment_reply(engine_reply), "segments": segments}
    with pytest.raises(InvalidEngineReplyError):
        await _client_returning(200, json.dumps(wire).encode()).analyze_request(
            parse_request({"model": "test", "input": "Jane Doe"}), "a" * 64
        )


@pytest.mark.parametrize("ids", [[], ["i0"], ["i1", "i0"], ["i0", "i0"]])
async def test_inspection_only_segments_require_a_complete_ordered_echo(engine_reply, ids):
    wire = segment_reply(engine_reply)
    assert isinstance(wire["segments"], list)
    wire["segments"].extend({"id": key, "text": "fixed"} for key in ids)
    with pytest.raises(InvalidEngineReplyError):
        await _client_returning(200, json.dumps(wire).encode()).analyze_request(
            parse_request({"model": "test", "input": "Jane Doe"}),
            "a" * 64,
            inspection_only=("fixed", "fixed"),
        )


@pytest.mark.parametrize(
    "case",
    [
        "valid",
        "missing-echo",
        "wrong-count",
        "fake-clean",
        "row-count",
        "face-mask",
        "text-scan",
        "text-mutation",
        "unscanned-success",
        "empty-text-scan",
        "cached",
        "legacy-echo",
    ],
)
async def test_document_findings_require_exact_fresh_echo_and_honest_text_scan(engine_reply, case):
    request = _chat("image text")
    findings = VisualFindings.model_validate({"faces": {"scan_status": "complete", "count": 3}})
    engine_reply.update(
        request=request.model_dump(exclude_none=True),
        decision="apply_actions",
        entities=["FACE"],
        entity_counts={"FACE": 3},
        applied_actions=["text-only"],
        reversal={},
        notices={"request": [], "response": []},
        visual_findings=findings.model_dump(),
        report={
            "rows": [
                {
                    "entity_type": "FACE",
                    "action": "text-only",
                    "detected_count": 3,
                    "transformed_count": 0,
                    "unique_transformed_count": 0,
                }
            ]
        },
    )
    engine_reply["analysis"].update(scan_performed=False, duration_ms=None)
    if case == "missing-echo":
        del engine_reply["visual_findings"]
    elif case == "wrong-count":
        engine_reply["visual_findings"]["faces"]["count"] = 2
    elif case == "fake-clean":
        engine_reply.update(
            decision="pass", entities=[], entity_counts={}, applied_actions=[], report={"rows": []}
        )
    elif case == "row-count":
        engine_reply["report"]["rows"][0]["detected_count"] = 2
    elif case == "face-mask":
        engine_reply["report"]["rows"][0].update(
            action="mask", transformed_count=1, unique_transformed_count=1
        )
    elif case in {"text-scan", "empty-text-scan"}:
        engine_reply["analysis"].update(
            scan_performed=True,
            duration_ms=1,
            text_leaf_count=0 if case == "empty-text-scan" else 1,
        )
    elif case == "text-mutation":
        engine_reply["request"]["messages"][0]["content"] = "silently changed"
    elif case == "cached":
        engine_reply["analysis"]["cached_decision_applied"] = True
    client = _client_returning(200, json.dumps(segment_reply(engine_reply)).encode())
    if case == "valid":
        reply = await client.analyze_request(
            request, "a" * 64, document=True, text_pii_enabled=False, visual_findings=findings
        )
        assert reply.report.rows[0].action == "text-only"
        return
    with pytest.raises(InvalidEngineReplyError):
        await client.analyze_request(
            request,
            "a" * 64,
            document=True,
            text_pii_enabled=case in {"unscanned-success", "empty-text-scan", "legacy-echo"},
            visual_findings=None if case == "legacy-echo" else findings,
        )


@pytest.mark.parametrize(("code", "status", "message", "retryable"), ERROR_CASES)
async def test_engine_client_maps_valid_typed_errors(
    code: str, status: int, message: str, retryable: bool
) -> None:
    """Every contract code produces only its fixed status-bound domain error."""
    content = json.dumps(
        {
            "api_version": "v1",
            "error": {"code": code, "message": message, "retryable": retryable},
        }
    ).encode()

    with pytest.raises(EnginePolicyError) as raised:
        await _client_returning(status, content).analyze_request(
            _chat(),
            "a" * 64,
        )

    assert raised.value.status_code == status
    assert raised.value.code == code
    assert raised.value.message == message
    assert raised.value.retryable is retryable
    assert raised.value.args == ()


async def test_engine_client_rejects_obsolete_overlap_error() -> None:
    content = json.dumps(
        {
            "api_version": "v1",
            "error": {
                "code": "ambiguous_entity_spans",
                "message": "The analysis produced ambiguous entity spans.",
                "retryable": False,
            },
        }
    ).encode()

    with pytest.raises(InvalidEngineReplyError):
        await _client_returning(422, content).analyze_request(
            _chat(),
            "a" * 64,
        )


@pytest.mark.parametrize(
    "payload",
    [
        {
            "api_version": "v2",
            "error": {
                "code": "invalid_request",
                "message": "Invalid request.",
                "retryable": False,
            },
        },
        {
            "api_version": "v1",
            "error": {
                "code": "invalid_request",
                "message": "The analysis request is invalid.",
                "retryable": False,
            },
            "unexpected": True,
        },
        {
            "api_version": "v1",
            "error": {
                "code": "invalid_request",
                "message": "Invalid request.",
                "retryable": False,
                "unexpected": True,
            },
        },
        {
            "api_version": "v1",
            "error": {
                "code": "undocumented_error",
                "message": "Invalid request.",
                "retryable": False,
            },
        },
        {
            "api_version": "v1",
            "error": {
                "code": "invalid_request",
                "message": "Invalid request.",
                "retryable": 0,
            },
        },
    ],
    ids=["wrong-version", "outer-field", "error-field", "unknown-code", "non-strict-boolean"],
)
async def test_engine_client_rejects_unrecognized_error_contracts(
    payload: dict[str, object],
) -> None:
    """Unknown fields, codes, and coerced values cannot become client errors."""
    client = _client_returning(400, json.dumps(payload).encode())

    with pytest.raises(InvalidEngineReplyError):
        await client.analyze_request(
            _chat(),
            "a" * 64,
        )


@pytest.mark.parametrize(
    "message",
    [
        "x" * (MAX_ENGINE_ERROR_MESSAGE_LENGTH + 1),
        "Unsafe\nmessage",
        " padded message ",
        "unsafe\u202eformat",
    ],
    ids=["oversized", "control", "surrounding-space", "format-character"],
)
async def test_engine_client_rejects_unsafe_error_messages(message: str) -> None:
    """Only a bounded printable single-line engine message may cross the boundary."""
    content = json.dumps(
        {
            "api_version": "v1",
            "error": {
                "code": "invalid_request",
                "message": message,
                "retryable": False,
            },
        }
    ).encode()

    with pytest.raises(InvalidEngineReplyError):
        await _client_returning(400, content).analyze_request(
            _chat(),
            "a" * 64,
        )


async def test_engine_client_rejects_malformed_error_json() -> None:
    """A non-JSON engine failure remains an invalid engine reply."""
    with pytest.raises(InvalidEngineReplyError):
        await _client_returning(400, b'{"api_version":').analyze_request(
            _chat(),
            "a" * 64,
        )


async def test_engine_client_rejects_duplicate_error_keys() -> None:
    """Duplicate error fields cannot select a more favorable interpretation."""
    content = (
        b'{"api_version":"v1","error":{"code":"invalid_request",'
        b'"code":"internal_error","message":"Invalid request.","retryable":false}}'
    )

    with pytest.raises(InvalidEngineReplyError):
        await _client_returning(400, content).analyze_request(
            _chat(),
            "a" * 64,
        )


async def test_engine_client_rejects_error_status_mismatch() -> None:
    """An engine error code cannot override its contract-defined HTTP status."""
    content = json.dumps(
        {
            "api_version": "v1",
            "error": {
                "code": "invalid_request",
                "message": "Invalid request.",
                "retryable": False,
            },
        }
    ).encode()

    with pytest.raises(InvalidEngineReplyError):
        await _client_returning(503, content).analyze_request(
            _chat(),
            "a" * 64,
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [("message", "A different but printable message."), ("retryable", True)],
)
async def test_engine_client_rejects_error_contract_field_mismatch(
    field: str, value: object
) -> None:
    """Client-visible fields must match the fixed contract for the selected code."""
    error: dict[str, object] = {
        "code": "invalid_request",
        "message": "The analysis request is invalid.",
        "retryable": False,
    }
    error[field] = value
    content = json.dumps({"api_version": "v1", "error": error}).encode()

    with pytest.raises(InvalidEngineReplyError):
        await _client_returning(400, content).analyze_request(
            _chat(),
            "a" * 64,
        )


@pytest.mark.parametrize(
    "operation", ["ready", "analysis-headers", "analysis-body", "document-body"]
)
async def test_engine_readiness_has_a_separate_overall_deadline(engine_reply, operation) -> None:
    """Readiness stays independent; analysis deadlines also stop slow-drip bodies."""
    stream = ChunkedResponseStream(json.dumps(engine_reply).encode(), chunk_size=8, delay=0.01)
    response = httpx.Response(200, stream=stream)

    async def handler(request: httpx.Request) -> httpx.Response:
        if not operation.endswith("body"):
            await asyncio.sleep(1)
        return response

    async with mock_http_session(
        transport=httpx.MockTransport(handler), base_url="https://pii-engine.test", timeout=0.04
    ) as http:
        client = EngineClient(
            EngineSettings(
                base_url="https://pii-engine.test",
                timeout=45 if operation == "ready" else 0.04,
                readiness_timeout=0.01,
            ),
            http,
        )
        with pytest.raises(EngineUnavailableError) as raised:
            if operation == "ready":
                await client.check_ready()
            else:
                await client.analyze_request(
                    _chat(),
                    "a" * 64,
                    document=operation == "document-body",
                )
        assert isinstance(raised.value.__cause__, TimeoutError)
        assert raised.value.args == ()
        if operation.endswith("body"):
            assert 0 < stream.emitted_chunks < len(stream.content) // stream.chunk_size
            assert response.is_closed


async def test_engine_client_sends_only_opaque_session_key(engine_reply: dict[str, object]) -> None:
    """Session state is selected through the trusted adapter-only header."""
    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["session"] = request.headers["x-pii-session-key"]
        return httpx.Response(200, json=segment_reply(engine_reply), request=request)

    client = EngineClient(
        EngineSettings(base_url="https://pii-engine.test"),
        mock_http_session(
            transport=httpx.MockTransport(handler), base_url="https://pii-engine.test"
        ),
    )
    await client.analyze_request(
        _chat(),
        "f" * 64,
    )
    assert captured == {"session": "f" * 64}


async def test_engine_client_rejects_unknown_reply_fields(engine_reply: dict[str, object]) -> None:
    """Undocumented engine response fields fail closed."""
    engine_reply["unexpected"] = True

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=segment_reply(engine_reply), request=request)

    client = EngineClient(
        EngineSettings(base_url="https://pii-engine.test"),
        mock_http_session(
            transport=httpx.MockTransport(handler), base_url="https://pii-engine.test"
        ),
    )
    with pytest.raises(InvalidEngineReplyError):
        await client.analyze_request(
            EngineChatRequest.model_construct(model="test", messages=[]), "a" * 64
        )


async def test_engine_client_rejects_duplicate_reversal_keys(
    engine_reply: dict[str, object],
) -> None:
    """Duplicate wire keys cannot collapse conflicting plaintext mappings."""
    reversal = cast(dict[str, str], engine_reply["reversal"])
    token = next(iter(reversal))
    encoded = json.dumps(segment_reply(engine_reply))
    original = json.dumps(engine_reply["reversal"])
    duplicate = f'{{{json.dumps(token)}:"Jane Doe",{json.dumps(token)}:"John Doe"}}'

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=encoded.replace(original, duplicate), request=request)

    client = EngineClient(
        EngineSettings(base_url="https://pii-engine.test"),
        mock_http_session(
            transport=httpx.MockTransport(handler), base_url="https://pii-engine.test"
        ),
    )
    with pytest.raises(InvalidEngineReplyError):
        await client.analyze_request(
            _chat(),
            "a" * 64,
        )


@pytest.mark.parametrize("chunked", [False, True])
async def test_engine_response_accepts_exact_ten_mibibytes(
    engine_reply: dict[str, object], chunked: bool
) -> None:
    content = _padded_json(engine_reply, MAX_ENGINE_RESPONSE_BYTES)
    client = _client_streaming(200, content) if chunked else _client_returning(200, content)

    reply = await client.analyze_request(
        _chat(),
        "a" * 64,
    )

    assert reply.api_version == "v1"


@pytest.mark.parametrize("chunked", [False, True])
async def test_engine_response_rejects_ten_mibibytes_plus_one_before_parsing(
    engine_reply: dict[str, object], chunked: bool
) -> None:
    content = _padded_json(engine_reply, MAX_ENGINE_RESPONSE_BYTES + 1)
    client = _client_streaming(200, content) if chunked else _client_returning(200, content)

    with (
        patch("agentgateway_extproc.lib.engine.client.strict_json_loads") as loads,
        pytest.raises(InvalidEngineReplyError),
    ):
        await client.analyze_request(
            _chat(),
            "a" * 64,
        )

    loads.assert_not_called()


@pytest.mark.parametrize("chunked", [False, True])
async def test_engine_error_body_accepts_exact_ten_mibibytes(chunked: bool) -> None:
    status, message, retryable = ENGINE_ERROR_CONTRACT["invalid_request"]
    content = _padded_json(
        {
            "api_version": "v1",
            "error": {
                "code": "invalid_request",
                "message": message,
                "retryable": retryable,
            },
        },
        MAX_ENGINE_RESPONSE_BYTES,
    )
    client = _client_streaming(status, content) if chunked else _client_returning(status, content)

    with pytest.raises(EnginePolicyError) as raised:
        await client.analyze_request(
            _chat(),
            "a" * 64,
        )

    assert raised.value.code == "invalid_request"


@pytest.mark.parametrize("chunked", [False, True])
async def test_engine_error_body_rejects_ten_mibibytes_plus_one(chunked: bool) -> None:
    status, message, retryable = ENGINE_ERROR_CONTRACT["invalid_request"]
    content = _padded_json(
        {
            "api_version": "v1",
            "error": {
                "code": "invalid_request",
                "message": message,
                "retryable": retryable,
            },
        },
        MAX_ENGINE_RESPONSE_BYTES + 1,
    )
    client = _client_streaming(status, content) if chunked else _client_returning(status, content)

    with pytest.raises(InvalidEngineReplyError):
        await client.analyze_request(
            _chat(),
            "a" * 64,
        )
