"""Request-only admission for fixed Whisper and Docling routes."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from email.message import Message
from typing import Annotated, Literal

from google.protobuf.json_format import MessageToDict
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from python_multipart import MultipartParser
from python_multipart.exceptions import MultipartParseError
from python_multipart.multipart import parse_options_header

from agentgateway_extproc.config.settings import (
    DOCLING_FILE_BYTES,
    DOCLING_TOTAL_FILE_BYTES,
    NativeSettings,
)
from agentgateway_extproc.gen import ext_proc_pb2
from agentgateway_extproc.lib.json_limits import strict_json_loads

NATIVE_ADMISSION = "neurwerk.native_admission"
NATIVE_PROOF = "neurwerk.native_proof"
NATIVE_ADMISSION_HEADER = "x-neurwerk-native-admission"
NATIVE_NOT_FORWARDED = "not-forwarded"
WHISPER_DESTINATION = "self-hosted/stt-general"
DOCLING_DESTINATION = "self-hosted/docling-standard"
SELF_HOSTED_API_PREFIX = "/self-hosted/api/v1"
_TASK_ID = r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}"
_OPERATIONS = {
    "audio-transcriptions": (
        "POST",
        "/audio/transcriptions",
        "/v1/audio/transcriptions",
        b"multipart/form-data",
    ),
    "document-file": ("POST", "/document/file", "/v1/convert/file", b"multipart/form-data"),
    "document-source": ("POST", "/document/source", "/v1/convert/source", b"application/json"),
    "document-file-async": (
        "POST",
        "/document/file/async",
        "/v1/convert/file/async",
        b"multipart/form-data",
    ),
    "document-source-async": (
        "POST",
        "/document/source/async",
        "/v1/convert/source/async",
        b"application/json",
    ),
    "document-status": ("GET", "/document/status/", "/v1/status/poll/", b""),
    "document-result": ("GET", "/document/result/", "/v1/result/", b""),
}
_REQUIRED_HEADERS = {":method", ":path", "content-type", "content-length", "content-encoding"}
_BOUNDARY = re.compile(rb"[0-9A-Za-z'()+_,./:=? -]{1,70}")
_BASE64 = re.compile(r"[A-Za-z0-9+/]++={0,2}")
_MULTIPART_LOG = logging.Logger(__name__ + ".multipart")
_MULTIPART_LOG.disabled = True
_Identifier = Annotated[str, Field(pattern=r"^[A-Za-z0-9_:@./-]{1,256}$")]
_ByteCount = Annotated[int, Field(ge=0)]


class NativeRequestError(ValueError):
    """Report a native denial using a fixed status and no request content."""

    def __init__(self, status: int = 400) -> None:
        """Retain the HTTP status independently of request values."""
        self.status = status
        super().__init__()


class NativeAdmission(BaseModel):
    """Represent the gateway-verified native contract, with no credential fields."""

    model_config = ConfigDict(extra="forbid", strict=True)

    contract_version: Literal[1]
    request_id: _Identifier
    principal_id: _Identifier
    binding_id: Literal["self-hosted"]
    destination_id: Literal["self-hosted/stt-general", "self-hosted/docling-standard"]
    operation_id: _Identifier
    permissions: list[str] = Field(min_length=2, max_length=2)
    policy_revision: _Identifier
    upstream_model: _Identifier | None
    max_request_bytes: _ByteCount
    max_file_bytes: _ByteCount
    max_total_file_bytes: _ByteCount

    @classmethod
    def from_metadata(cls, request: ext_proc_pb2.ProcessingRequest) -> NativeAdmission:
        """Parse the versioned protobuf Struct without coercing strings or booleans."""
        context = MessageToDict(request.metadata_context.filter_metadata[NATIVE_ADMISSION])
        for key in (
            "contract_version",
            "max_request_bytes",
            "max_file_bytes",
            "max_total_file_bytes",
        ):
            number = context.get(key)
            if type(number) is not float or not number.is_integer():
                raise NativeRequestError(403)
            context[key] = int(number)
        try:
            return cls.model_validate(context)
        except ValidationError:
            raise NativeRequestError(403) from None

    def proof(self) -> dict[str, object]:
        """Return the exact admission fields the backend compares before forwarding."""
        return {
            "contract_version": self.contract_version,
            "request_id": self.request_id,
            "principal_id": self.principal_id,
            "binding_id": self.binding_id,
            "destination_id": self.destination_id,
            "operation_id": self.operation_id,
            "policy_revision": self.policy_revision,
        }

    def validate_route(self, request_id: str | None, settings: NativeSettings) -> None:
        """Check the exact route grant and refuse limits outside the local budget."""
        if self.request_id != request_id or set(self.permissions) != {
            "llm:invoke",
            f"model:{self.destination_id}:invoke",
        }:
            raise NativeRequestError(403)
        whisper = self.operation_id == "audio-transcriptions"
        if not settings.enabled or self.operation_id not in _OPERATIONS:
            raise NativeRequestError(403)
        if whisper:
            if (
                self.destination_id != WHISPER_DESTINATION
                or self.upstream_model is None
                or not 0
                < self.max_file_bytes
                <= self.max_total_file_bytes
                <= settings.whisper_max_file_bytes
                or not self.max_total_file_bytes
                <= self.max_request_bytes
                <= min(settings.max_request_bytes, settings.whisper_max_request_bytes)
            ):
                raise NativeRequestError(403)
        elif (
            self.destination_id != DOCLING_DESTINATION
            or self.upstream_model is not None
            or not 0 < self.max_file_bytes <= min(DOCLING_FILE_BYTES, self.max_total_file_bytes)
            or not 0 < self.max_total_file_bytes <= DOCLING_TOTAL_FILE_BYTES
            or not 0 < self.max_request_bytes <= settings.max_request_bytes
        ):
            raise NativeRequestError(403)


@dataclass(frozen=True)
class NativeRequest:
    """Hold only validated headers needed to complete request admission."""

    admission: NativeAdmission
    content_length: int | None
    media_type: bytes
    boundary: bytes = b""

    @classmethod
    def from_headers(
        cls,
        request: ext_proc_pb2.ProcessingRequest,
        request_id: str | None,
        settings: NativeSettings,
    ) -> NativeRequest:
        """Validate gateway metadata and the request line before allowing any body."""
        if not request.HasField("request_headers") or request.observability_mode:
            raise NativeRequestError(403)
        admission = NativeAdmission.from_metadata(request)
        admission.validate_route(request_id, settings)
        headers = _request_headers(request)
        method, public_path, native_path, media_type = _OPERATIONS[admission.operation_id]
        path_pattern = (
            rf"(?:{re.escape(SELF_HOSTED_API_PREFIX + public_path)}|{re.escape(native_path)})"
        )
        if method == "GET":
            path_pattern += _TASK_ID
        if headers.get(":method") != method or not re.fullmatch(
            path_pattern, headers.get(":path", "").partition("?")[0]
        ):
            raise NativeRequestError(403)
        content_length = _content_length(headers, admission.max_request_bytes)
        if request.request_headers.end_of_stream != (method == "GET"):
            raise NativeRequestError()
        if headers.get("content-encoding", "identity").lower() != "identity":
            raise NativeRequestError(415)
        if not media_type:
            if content_length:
                raise NativeRequestError()
            return cls(admission, content_length, media_type)
        content_type, options = _options(headers.get("content-type", ""), "content-type")
        if content_type != media_type:
            raise NativeRequestError(415)
        boundary = options.get(b"boundary", b"")
        if media_type == b"multipart/form-data" and (
            _BOUNDARY.fullmatch(boundary) is None or boundary.endswith(b" ")
        ):
            raise NativeRequestError()
        return cls(admission, content_length, media_type, boundary)

    def validate_body(self, body: bytes) -> bytes | None:
        """Validate the complete payload, rewriting only the Whisper model span."""
        if self.content_length is not None and len(body) != self.content_length:
            raise NativeRequestError()
        if self.media_type == b"application/json":
            _validate_sources(body, self.admission)
            return None
        return _MultipartUpload(self.admission).validate(body, self.boundary)


def _request_headers(request: ext_proc_pb2.ProcessingRequest) -> dict[str, str]:
    headers: dict[str, str] = {}
    for header in request.request_headers.headers.headers:
        name = header.key.lower()
        if name not in _REQUIRED_HEADERS:
            continue
        if name in headers:
            raise NativeRequestError()
        headers[name] = header.raw_value.decode("latin-1") if header.raw_value else header.value
    return headers


def _content_length(headers: dict[str, str], limit: int) -> int | None:
    value = headers.get("content-length")
    if value is None:
        return None
    if re.fullmatch(r"[0-9]{1,16}", value) is None:
        raise NativeRequestError()
    size = int(value)
    if size > limit:
        raise NativeRequestError(413)
    return size


def _options(value: str, header: str) -> tuple[bytes, dict[bytes, bytes]]:
    # Check parameter names independently before the multipart parser collapses duplicates.
    message = Message()
    message[header] = value
    params = message.get_params(header=header, unquote=False) or []
    names = [name for name, _ in params[1:]]
    if len(set(names)) != len(names) or any(
        "*" in name or not isinstance(item, str) for name, item in params[1:]
    ):
        raise NativeRequestError()
    return parse_options_header(value)


def _validate_sources(body: bytes, admission: NativeAdmission) -> None:
    try:
        envelope = strict_json_loads(body)
    except ValueError:
        raise NativeRequestError() from None
    sources = envelope.get("sources") if isinstance(envelope, dict) else None
    if not isinstance(sources, list) or not sources:
        raise NativeRequestError()
    total = 0
    for source in sources:
        if not isinstance(source, dict) or source.get("kind") != "file":
            raise NativeRequestError()
        value = source.get("base64_string")
        if not isinstance(value, str) or len(value) % 4 or _BASE64.fullmatch(value) is None:
            raise NativeRequestError()
        # A full match and integral quartets allow counting without allocating decoded copies.
        padding = 2 if value.endswith("==") else int(value.endswith("="))
        size = len(value) // 4 * 3 - padding
        total += size
        if size > admission.max_file_bytes or total > admission.max_total_file_bytes:
            raise NativeRequestError(413)


class _MultipartUpload:
    """Count file bytes and record the precise model value offset in the original body."""

    def __init__(self, admission: NativeAdmission) -> None:
        self.admission = admission
        self.whisper = admission.destination_id == WHISPER_DESTINATION
        self.complete = False
        self.files = 0
        self.total_bytes = 0
        self.model: tuple[int, int] | None = None
        self.model_seen = False
        self.part_headers: dict[bytes, bytes] = {}
        self.header_name = b""
        self.header_value = b""
        self.part_size = 0
        self.is_file = False
        self.is_model = False

    def validate(self, body: bytes, boundary: bytes) -> bytes | None:
        parser = MultipartParser(
            boundary,
            {
                "on_part_begin": self._part_begin,
                "on_header_field": self._header_field,
                "on_header_value": self._header_value,
                "on_header_end": self._header_end,
                "on_headers_finished": self._headers_finished,
                "on_part_data": self._part_data,
                "on_end": self._end,
            },
        )
        # Parser diagnostics can include raw octets from malformed framing.
        parser.logger = _MULTIPART_LOG
        try:
            consumed = parser.write(body)
            parser.finalize()
        except MultipartParseError:
            raise NativeRequestError() from None
        if not self.complete or consumed != len(body) or not self.files:
            raise NativeRequestError()
        if not self.whisper:
            return None
        upstream_model = self.admission.upstream_model
        if self.model is None or upstream_model is None:
            raise NativeRequestError()
        start, end = self.model
        view = memoryview(body)
        return b"".join((view[:start], upstream_model.encode("ascii"), view[end:]))

    def _part_begin(self) -> None:
        self.part_headers.clear()
        self.part_size = 0

    def _header_field(self, data: bytes, start: int, end: int) -> None:
        self.header_name += data[start:end]

    def _header_value(self, data: bytes, start: int, end: int) -> None:
        self.header_value += data[start:end]

    def _header_end(self) -> None:
        name = self.header_name.lower()
        if name in self.part_headers:
            raise NativeRequestError()
        self.part_headers[name] = self.header_value
        self.header_name = self.header_value = b""

    def _headers_finished(self) -> None:
        disposition, options = _options(
            self.part_headers.get(b"content-disposition", b"").decode("latin-1"),
            "content-disposition",
        )
        name = options.get(b"name")
        if disposition != b"form-data" or not name:
            raise NativeRequestError()
        self.is_file = b"filename" in options
        self.is_model = self.whisper and name == b"model"
        if self.is_file:
            self.files += 1
        if self.is_model:
            content_type, _ = _options(
                self.part_headers.get(b"content-type", b"").decode("latin-1"), "content-type"
            )
            if (
                self.model_seen
                or self.is_file
                or content_type not in {b"", b"text/plain"}
                or b"content-transfer-encoding" in self.part_headers
            ):
                raise NativeRequestError()
            self.model_seen = True

    def _part_data(self, data: bytes, start: int, end: int) -> None:
        if self.is_file:
            size = end - start
            self.part_size += size
            self.total_bytes += size
            if (
                self.part_size > self.admission.max_file_bytes
                or self.total_bytes > self.admission.max_total_file_bytes
            ):
                raise NativeRequestError(413)
        if self.is_model:
            if self.model is not None or (
                end - start != len(WHISPER_DESTINATION)
                or data[start:end] != WHISPER_DESTINATION.encode("ascii")
            ):
                raise NativeRequestError()
            self.model = (start, end)

    def _end(self) -> None:
        self.complete = True
