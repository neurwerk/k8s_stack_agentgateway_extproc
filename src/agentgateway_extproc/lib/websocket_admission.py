"""Bind a gateway-authenticated Responses upgrade to a projected policy snapshot."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import ssl
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, override
from urllib.parse import urlsplit

from aiohttp import ClientError, ClientSession, web
from pydantic import Field

from agentgateway_extproc.config.client_profiles import ClientProfiles
from agentgateway_extproc.config.copilot import CLIENT_HEADERS
from agentgateway_extproc.config.settings import MEBIBYTE, WebSocketSettings
from agentgateway_extproc.lib.http import create_session
from agentgateway_extproc.lib.json_limits import strict_json_loads
from agentgateway_extproc.lib.pipeline.profiles import model_profile
from agentgateway_extproc.models.admission import (
    AdmissionContext,
    AdmissionEnvelope,
    AdmissionModel,
    Identifier,
    LocalDispatchTarget,
    ModelBinding,
    RequestContext,
)
from agentgateway_extproc.models.destination import ModelDestinationPolicy, ModelId
from agentgateway_extproc.models.exceptions import GatewayPolicyError
from agentgateway_extproc.models.types import REQUEST_HEADERS

_CONTEXT = "x-neurwerk-ws-context"
_IDENTITY = {"principal_id", "credential_context_version", "credential_id", "credential_kind"}


class _Handoff(AdmissionModel):
    """Only the gateway supplies the verified identity and its expiry evidence."""

    request_context: AdmissionContext
    app_id: str | None = Field(pattern=r"^[a-z][a-z0-9-]{0,62}$")
    expires_at: float | None = Field(allow_inf_nan=False)
    key_proof: str | None = Field(default=None, pattern=r"^[0-9]{10}\.[0-9a-f]{64}$", repr=False)

    def expiry(self) -> float:
        """Require exactly one of JWT claims or a proof for a complete key identity."""
        if self.request_context.credential_id is None:
            if self.key_proof is not None or self.app_id is None or self.expires_at is None:
                raise GatewayPolicyError("permission_denied")
            return self.expires_at
        if self.key_proof is None or self.app_id is not None or self.expires_at is not None:
            raise GatewayPolicyError("permission_denied")
        return int(self.key_proof[:10])


class _Binding(AdmissionModel):
    provider_id: Identifier
    protocol_profile: Literal[
        "openai-responses-v1", "openai-codex-responses-v1", "github-copilot-responses-v1"
    ]
    paths: dict[Literal["api:global", "api:override", "forward_proxy:override"], str]
    destination_policy: dict[str, object]
    model_bindings: dict[ModelId, ModelBinding]
    reroute_targets: dict[ModelId, LocalDispatchTarget]
    credential_sources: dict[ModelId, list[Literal["global", "override"]]]
    subscription: bool
    upstream_authority: str | None


class _Catalog(AdmissionModel):
    policy_revision: Identifier
    bindings: dict[Identifier, _Binding]


class _SocketEnvelope(AdmissionEnvelope):
    """Apply the virtual model's credential restriction after resolving aliases."""

    allowed_models: frozenset[ModelId] = Field(min_length=1, exclude=True)
    subscription: bool = Field(exclude=True)

    @override
    def resolve_model(self, requested_model: str) -> RequestContext:
        context = super().resolve_model(requested_model)
        if context.destination_id not in self.allowed_models:
            raise GatewayPolicyError("permission_denied")
        if self.subscription and context.target_credential_mode == "override":
            return context.model_copy(update={"billing_classification": "subscription"})
        return context


@dataclass(frozen=True, repr=False)
class WebSocketConnection:
    """Keep the upstream credential separate from the immutable inspection policy."""

    envelope: AdmissionEnvelope
    headers: dict[str, str]
    app_id: str | None
    path: str
    expires_at: float
    config_digest: bytes
    key_proof: str | None


def _handoff(request: web.Request) -> _Handoff:
    names = [name.lower() for name in request.headers]
    raw = request.headers.get(_CONTEXT, "")
    connection = request.headers.get("Connection", "").lower().split(",")
    if (
        request.method != "GET"
        or len(names) != len(set(names))
        or set(names) & (REQUEST_HEADERS - {"authorization"})
        or any("proof" in name for name in names)
        or request.headers.get("Upgrade", "").lower() != "websocket"
        or "upgrade" not in {token.strip() for token in connection}
        or request.headers.get("Sec-WebSocket-Version") != "13"
        or not re.fullmatch(r"[a-zA-Z0-9+/]{22}==", request.headers.get("Sec-WebSocket-Key", ""))
        or not 0 < len(raw.encode()) <= 64 * 1024
    ):
        raise GatewayPolicyError("invalid_request")
    handoff = _Handoff.model_validate(strict_json_loads(raw))
    context = handoff.request_context
    proxy = context.entry_mode == "forward_proxy"
    if (
        proxy != (context.api_path_prefix is None)
        or (
            proxy
            and (context.credential_id is None or context.provider_credential_source != "override")
        )
        or context.provider_credential_source not in {"global", "override"}
        or "llm:invoke" not in context.permissions
        or (
            context.provider_credential_source == "global"
            and f"provider:{context.provider_id}:global-use" not in context.permissions
        )
        or handoff.expiry() <= time.time()
    ):
        raise GatewayPolicyError("permission_denied")
    return handoff


def _authorization(request: web.Request, context: AdmissionContext) -> dict[str, str]:
    if context.provider_credential_source != "override":
        if "Authorization" in request.headers:
            raise GatewayPolicyError("invalid_provider_credential")
        return {}
    copilot = context.protocol_profile == "github-copilot-responses-v1"
    bearer = request.headers.get("Authorization", "")
    pattern = r"Bearer [A-Za-z0-9._~+/:;=-]+" if copilot else r"(?i:Bearer) [A-Za-z0-9._~+/-]+=*"
    limit = 8192 if copilot else 16_384 + len("Bearer ")
    if len(bearer) > limit or not re.fullmatch(pattern, bearer):
        raise GatewayPolicyError("invalid_provider_credential")
    return {"Authorization": bearer}


def _provider_headers(
    request: web.Request, context: AdmissionContext, profiles: ClientProfiles | None
) -> dict[str, str]:
    headers = _authorization(request, context)
    if context.protocol_profile == "github-copilot-responses-v1":
        if profiles is not None:
            headers.update(
                profiles.negotiation_headers(
                    request.headers, context.provider_id, context.policy_revision
                )
            )
        for name, pattern in CLIENT_HEADERS.items():
            if name in {"accept", "anthropic-version", "x-request-id"}:
                continue
            value = request.headers.get(name)
            if value is not None and re.fullmatch(pattern, value):
                headers[name] = value
        return headers

    beta = request.headers.get("OpenAI-Beta")
    if beta in {"responses_websockets=2026-02-06", "responses_websockets=2026-02-23"}:
        headers["OpenAI-Beta"] = beta
    if context.protocol_profile == "openai-codex-responses-v1":
        account = request.headers.get("ChatGPT-Account-ID")
        if account is not None:
            if not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", account):
                raise GatewayPolicyError("invalid_request")
            headers["ChatGPT-Account-ID"] = account
    return headers


def _envelope(context: AdmissionContext, binding: _Binding, path: str) -> AdmissionEnvelope:
    source = context.provider_credential_source
    policy = binding.destination_policy
    if (
        binding.provider_id != context.provider_id
        or binding.protocol_profile != context.protocol_profile
        or binding.upstream_authority != context.upstream_authority
        or binding.paths.get(f"{context.entry_mode}:{source}") != path
        or binding.credential_sources.keys() != binding.model_bindings.keys()
        or any(len(modes) != len(set(modes)) for modes in binding.credential_sources.values())
        or policy.get("contract_version") != "4.1"
        or policy.keys() & (_IDENTITY | {"account_email"})
        or (binding.protocol_profile == "openai-codex-responses-v1" and source != "override")
    ):
        raise GatewayPolicyError("permission_denied")
    envelope = _SocketEnvelope.model_validate(
        {
            "contract_version": 6,
            "request_context": context,
            "destination_policy": ModelDestinationPolicy.model_validate(
                policy | context.model_dump(include=_IDENTITY)
            ),
            "model_bindings": binding.model_bindings,
            "reroute_targets": binding.reroute_targets,
            "subscription": binding.subscription,
            "allowed_models": frozenset(
                model for model, modes in binding.credential_sources.items() if source in modes
            ),
        }
    )
    profile = model_profile(envelope)
    expected = (
        (profile.forward_proxy_path or profile.path)
        if context.entry_mode == "forward_proxy"
        else f"{context.api_path_prefix}{profile.path}"
    )
    if path != expected:
        raise GatewayPolicyError("permission_denied")
    return envelope


class WebSocketAdmission:
    """Pin each upgrade and refresh bridge-backed grants immediately before dispatch."""

    def __init__(
        self,
        settings: WebSocketSettings,
        *,
        tls: ssl.SSLContext | Literal[True] = True,
        profiles: ClientProfiles | None = None,
    ) -> None:
        """Retain the projected path, never a descriptor across ConfigMap swaps."""
        self._file = Path(settings.bindings_file)
        self._profiles = profiles
        gateway = urlsplit(settings.gateway_url)
        scheme = {"ws": "http", "wss": "https"}[gateway.scheme]
        self._check_url = f"{scheme}://{gateway.netloc}/validate/websocket"
        self._tls = tls
        self._limit = settings.max_concurrent_operations
        self._pool: ClientSession | None = None

    def _snapshot(self) -> bytes:
        try:
            with self._file.open("rb") as stream:
                data = stream.read(MEBIBYTE + 1)
        except OSError:
            raise GatewayPolicyError("permission_denied") from None
        if len(data) > MEBIBYTE:
            raise GatewayPolicyError("permission_denied")
        return data

    def _catalog(self) -> tuple[_Catalog, bytes]:
        data = self._snapshot()
        try:
            catalog = _Catalog.model_validate(strict_json_loads(data))
        except (TypeError, ValueError):
            raise GatewayPolicyError("permission_denied") from None
        if self._profiles is not None and catalog.policy_revision != self._profiles.revision:
            raise GatewayPolicyError("permission_denied")
        return catalog, hashlib.sha256(data).digest()

    async def check_projection(self) -> None:
        """Validate the mounted bindings and any selected client rules before listening."""
        await asyncio.to_thread(self._catalog)

    async def accept(self, request: web.Request) -> WebSocketConnection:
        """Validate the handoff before the runner acknowledges the upgrade."""
        try:
            handoff = _handoff(request)
            context = handoff.request_context
            headers = _provider_headers(request, context, self._profiles)
            catalog, digest = await asyncio.to_thread(self._catalog)
            if catalog.policy_revision != context.policy_revision:
                raise GatewayPolicyError("permission_denied")
            key = context.binding_id
            if context.protocol_profile == "github-copilot-responses-v1":
                if context.upstream_authority is None:
                    raise GatewayPolicyError("permission_denied")
                key = f"{key}:{context.upstream_authority}"
            binding = catalog.bindings[key]
            envelope = _envelope(context, binding, request.raw_path)
        except (KeyError, TypeError, ValueError):
            raise GatewayPolicyError("permission_denied") from None
        expires_at = handoff.expiry()
        if expires_at <= time.time():
            raise GatewayPolicyError("permission_denied")
        return WebSocketConnection(
            envelope=envelope,
            headers=headers,
            app_id=handoff.app_id,
            path=request.raw_path,
            expires_at=expires_at,
            config_digest=digest,
            key_proof=handoff.key_proof,
        )

    async def revalidate(self, connection: WebSocketConnection) -> None:
        """Check the exact catalog bytes even if a revision was accidentally reused."""
        data = await asyncio.to_thread(self._snapshot)
        if (
            hashlib.sha256(data).digest() != connection.config_digest
            or connection.expires_at <= time.time()
        ):
            raise GatewayPolicyError("permission_denied")

    async def check_key(self, connection: WebSocketConnection) -> None:
        """Refresh only bridge keys, with the original immutable permission snapshot."""
        context = connection.envelope.request_context
        if context.credential_id is None:
            return
        if connection.key_proof is None or connection.expires_at <= time.time():
            raise GatewayPolicyError("permission_denied")
        body = json.dumps(
            {
                "request_id": context.request_id,
                "principal_id": context.principal_id,
                "credential_kind": context.credential_kind,
                "credential_id": context.credential_id,
                "permissions": context.permissions,
                "proof": connection.key_proof,
            },
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode()
        if len(body) > 65_536:
            raise GatewayPolicyError("permission_denied")
        if self._pool is None:
            self._pool = create_session(
                timeout=5, tls=self._tls, limit=self._limit, auto_decompress=False
            )
        try:
            async with (
                asyncio.timeout(5),
                self._pool.post(
                    self._check_url,
                    data=body,
                    headers={"Content-Type": "application/json"},
                    allow_redirects=False,
                ) as response,
            ):
                if (
                    response.status != 204
                    or response.content_length not in {None, 0}
                    or "Transfer-Encoding" in response.headers
                    or not response.content.at_eof()
                ):
                    raise GatewayPolicyError("permission_denied")
        except (ClientError, TimeoutError, OSError, RuntimeError, ValueError):
            raise GatewayPolicyError("permission_denied") from None

    async def close(self) -> None:
        """Release the independent key-validation pool on shutdown."""
        if self._pool is not None:
            await self._pool.close()
