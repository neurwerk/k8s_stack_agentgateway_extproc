"""Environment-backed settings for the ext_proc adapter."""

from __future__ import annotations

import re
from typing import Literal
from urllib.parse import urlsplit

from neurwerk_request_segments import CompatibilitySettings
from pydantic import AliasChoices, BaseModel, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from agentgateway_extproc.config.client_profiles import ClientProfiles

MEBIBYTE = 1_048_576
MAX_REQUEST_BYTES = 5 * MEBIBYTE
MAX_RESPONSE_BYTES = 10 * MEBIBYTE
DEFAULT_GRPC_MAX_RECEIVE_MESSAGE_BYTES = 6 * MEBIBYTE + 65_536
MAX_UPLOAD_REQUEST_BYTES = 64 * MEBIBYTE
MAX_GRPC_RECEIVE_MESSAGE_BYTES = 65 * MEBIBYTE + 65_536
MAX_ENGINE_TIMEOUT_SECONDS = 615.0
NATIVE_WIRE_BYTES = 56 * MEBIBYTE
NATIVE_AUDIO_WIRE_BYTES = 26 * MEBIBYTE
NATIVE_AUDIO_FILE_BYTES = 25 * MEBIBYTE
DOCLING_FILE_BYTES = 20 * MEBIBYTE
DOCLING_TOTAL_FILE_BYTES = 40 * MEBIBYTE


class EngineSettings(BaseModel):
    """Configure the typed PII engine HTTP client."""

    base_url: str = "http://pii-engine:8000"
    ca_cert: str | None = None
    client_cert: str | None = None
    client_key: str | None = None
    timeout: float = Field(default=5.0, gt=0, le=MAX_ENGINE_TIMEOUT_SECONDS)
    readiness_timeout: float = Field(default=1.0, gt=0, le=1)
    max_response_bytes: int = Field(default=MAX_RESPONSE_BYTES, ge=1_024, le=MAX_RESPONSE_BYTES)

    @model_validator(mode="after")
    def validate_client_certificate(self) -> EngineSettings:
        """Require both client certificate files when mTLS is enabled."""
        if (self.client_cert is None) != (self.client_key is None):
            raise ValueError("client_cert and client_key must be configured together")  # noqa: TRY003
        return self


class DoclingSettings(BaseModel):
    """Bound the private conversion service and one admitted document batch."""

    enabled: bool = False
    base_url: str = "https://docling.docling.svc"
    allow_http: bool = False
    ca_cert: str | None = None
    api_key: SecretStr | None = None
    mode: Literal["direct", "gateway"] = "direct"
    gateway_base_url: str | None = None
    gateway_api_key: SecretStr | None = None
    timeout: float = Field(default=360, gt=0, le=3660)
    document_timeout: float = Field(default=300, gt=0, le=3600)
    file_bytes: int = Field(default=20 * MEBIBYTE, ge=1, le=40 * MEBIBYTE)
    total_bytes: int = Field(default=40 * MEBIBYTE, ge=1, le=40 * MEBIBYTE)
    count: int = Field(default=5, ge=1, le=20)
    pages: int = Field(default=2, ge=1, le=1000)
    max_response_bytes: int = Field(default=16 * MEBIBYTE, ge=1024, le=16 * MEBIBYTE)

    @model_validator(mode="after")
    def validate_service(self) -> DoclingSettings:
        """Require a fixed service origin, explicit HTTP opt-in and a credential."""
        gateway = self.mode == "gateway"
        url = urlsplit((self.gateway_base_url or "") if gateway else self.base_url)
        credential = self.gateway_api_key if gateway else self.api_key
        if self.enabled and (
            url.scheme not in ({"https", "http"} if self.allow_http and not gateway else {"https"})
            or not url.hostname
            or url.username is not None
            or url.password is not None
            or url.query
            or url.fragment
            or url.path not in {"", "/"}
            or not credential
            or not credential.get_secret_value()
            or (gateway and self.api_key is not None)
        ):
            raise ValueError("Docling requires a fixed origin and the selected mode's credential")  # noqa: TRY003
        return self


class NativeSettings(BaseModel):
    """Bound the request-only native validator independently of chat admission."""

    enabled: bool = False
    max_request_bytes: int = Field(default=NATIVE_WIRE_BYTES, ge=1, le=NATIVE_WIRE_BYTES)
    whisper_max_request_bytes: int = Field(
        default=NATIVE_AUDIO_WIRE_BYTES, ge=1, le=NATIVE_AUDIO_WIRE_BYTES
    )
    whisper_max_file_bytes: int = Field(
        default=NATIVE_AUDIO_FILE_BYTES, ge=1, le=NATIVE_AUDIO_FILE_BYTES
    )


class ImageInspectionSettings(BaseModel):
    """Configure the private OpenAI-compatible image inspection endpoint."""

    enabled: bool = False
    base_url: str = "https://image-inspection.invalid"
    allow_http: bool = False
    ca_cert: str | None = None
    api_key: SecretStr | None = None
    model: str = ""
    timeout: float = Field(default=90, gt=0, le=600)

    @model_validator(mode="after")
    def validate_service(self) -> ImageInspectionSettings:
        """Require a fixed private HTTPS destination and credential when enabled."""
        url = urlsplit(self.base_url)
        if self.enabled and (
            url.scheme not in ({"https", "http"} if self.allow_http else {"https"})
            or not url.hostname
            or url.username is not None
            or url.password is not None
            or url.query
            or url.fragment
            or url.path not in {"", "/"}
            or not self.api_key
            or not self.api_key.get_secret_value()
            or not self.model
        ):
            raise ValueError("image inspection requires an HTTPS origin, API key and model")  # noqa: TRY003
        return self


class NoticePreferencesSettings(BaseModel):
    """Optional private Studio preferences lookup."""

    enabled: bool = False
    base_url: str = "https://studio-api.studio.svc"
    ca_cert: str | None = None
    client_cert: str | None = None
    client_key: str | None = None
    timeout: float = Field(default=0.5, gt=0, le=2)

    @model_validator(mode="after")
    def validate_service(self) -> NoticePreferencesSettings:
        """Require a private HTTPS listener and all TLS files when enabled."""
        url = urlsplit(self.base_url)
        if self.enabled and (
            url.scheme != "https"
            or not url.hostname
            or url.username is not None
            or url.password is not None
            or url.query
            or url.fragment
            or url.path not in {"", "/"}
            or not all((self.ca_cert, self.client_cert, self.client_key))
        ):
            raise ValueError("notice preferences require an HTTPS origin and mTLS files")  # noqa: TRY003
        return self


class WebSocketSettings(BaseModel):
    """Bound the private Responses listener and pin the gateway origin."""

    enabled: bool = False
    port: int = Field(default=9001, ge=1, le=65535)
    bindings_file: str = "/etc/neurwerk/websocket/bindings.json"
    gateway_url: str = "wss://infra-agentgateway-gateway.infra-agentgateway.svc.cluster.local:8083"
    max_connections: int = Field(default=32, ge=1)
    max_concurrent_operations: int = Field(default=4, ge=1)
    idle_seconds: int = Field(default=300, ge=1)
    max_lifetime_seconds: int = Field(default=3600, ge=1, le=3600)

    @model_validator(mode="after")
    def validate_origin(self) -> WebSocketSettings:
        """Require WSS except for explicit loopback test servers."""
        url = urlsplit(self.gateway_url)
        loopback = re.fullmatch(r"ws://(?:127\.0\.0\.1|\[::1\])(?::[0-9]+)?/?", self.gateway_url)
        if (
            (url.scheme != "wss" and not loopback)
            or not url.hostname
            or url.username is not None
            or url.port == 0
            or self.gateway_url.rstrip("/") != f"{url.scheme}://{url.netloc}"
        ):
            raise ValueError("WebSocket gateway requires a fixed origin")  # noqa: TRY003
        return self


class Settings(BaseSettings):
    """Load adapter configuration from ``EXTPROC_`` environment variables."""

    model_config = SettingsConfigDict(env_prefix="EXTPROC_", env_nested_delimiter="__")

    engine: EngineSettings = Field(default_factory=EngineSettings)
    websocket: WebSocketSettings = Field(default_factory=WebSocketSettings)
    client_profiles: ClientProfiles | None = None
    client_policy_revision: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    compatibility: CompatibilitySettings = Field(default_factory=CompatibilitySettings)
    docling: DoclingSettings = Field(default_factory=DoclingSettings)
    native: NativeSettings = Field(default_factory=NativeSettings)
    image_inspection: ImageInspectionSettings = Field(default_factory=ImageInspectionSettings)
    notice_preferences: NoticePreferencesSettings = Field(default_factory=NoticePreferencesSettings)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "WARNING"
    request_capture_v2_expires: int = Field(default=0, ge=0)
    request_capture_id: str = ""
    request_capture_pod: str = ""
    error_log_level: Literal["info", "debug"] = Field(
        default="info", validation_alias=AliasChoices("ERROR_LOG_LEVEL", "error_log_level")
    )
    max_request_bytes: int = Field(default=MAX_REQUEST_BYTES, ge=1_024, le=MAX_UPLOAD_REQUEST_BYTES)
    max_reasoning_fingerprints: int = Field(default=4096, ge=1)
    max_tool_calls_per_response: int = Field(default=32, ge=1, le=128)
    max_response_bytes: int = Field(default=MAX_RESPONSE_BYTES, ge=1_024, le=MAX_RESPONSE_BYTES)
    max_transformed_request_bytes: int = Field(
        default=MAX_RESPONSE_BYTES, ge=1_024, le=MAX_RESPONSE_BYTES
    )
    grpc_max_receive_message_bytes: int = Field(
        default=DEFAULT_GRPC_MAX_RECEIVE_MESSAGE_BYTES,
        ge=1_024,
        le=MAX_GRPC_RECEIVE_MESSAGE_BYTES,
    )
    grpc_maximum_concurrent_rpcs: int = Field(default=4, ge=1, le=128)
    shutdown_grace_seconds: int = Field(default=300, ge=1, le=1200)

    @field_validator("error_log_level", mode="before")
    @classmethod
    def normalize_error_log_level(cls, value: object) -> object:
        """Accept case-insensitive error verbosity independently of general logging."""
        return value.lower() if isinstance(value, str) else value

    @model_validator(mode="after")
    def validate_client_policy(self) -> Settings:
        """A new replica must see the selected client rules before becoming ready."""
        revision = self.client_profiles.revision if self.client_profiles is not None else None
        if revision != self.client_policy_revision:
            raise ValueError("missing or stale client profiles")  # noqa: TRY003
        return self

    @model_validator(mode="after")
    def validate_transport_limits(self) -> Settings:
        """Keep the gRPC envelope larger than every accepted request body."""
        if self.grpc_max_receive_message_bytes <= self.max_request_bytes:
            raise ValueError("grpc receive limit must exceed max_request_bytes")  # noqa: TRY003
        if self.native.enabled and (
            self.grpc_max_receive_message_bytes < self.native.max_request_bytes + 65_536
        ):
            raise ValueError("native requests require an additional 64 KiB gRPC envelope")  # noqa: TRY003
        return self


def get_settings() -> Settings:
    """Create the current process settings."""
    return Settings()
