"""Bind a gateway-authenticated Responses upgrade to a projected policy snapshot."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import ssl
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal, override
from urllib.parse import urlsplit

from aiohttp import ClientError, ClientResponse, ClientSession, web
from pydantic import Field

from agentgateway_extproc.config.copilot import CLIENT_HEADERS
from agentgateway_extproc.config.settings import MEBIBYTE, WebSocketSettings
from agentgateway_extproc.lib.http import create_session
from agentgateway_extproc.lib.json_limits import strict_json_loads
from agentgateway_extproc.lib.pipeline.profiles import model_profile
from agentgateway_extproc.models.admission import (
    COPILOT_SUBSCRIPTION,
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
_AUTH_CONTEXT = "x-agentgateway-auth-context"
_MAX_GITHUB_PROOFS = 4096


class _Handoff(AdmissionModel):
    """Only the gateway supplies the verified identity and its expiry evidence."""

    request_context: AdmissionContext
    app_id: str | None = Field(pattern=r"^[a-z][a-z0-9-]{0,62}$")
    expires_at: float | None = Field(allow_inf_nan=False)
    key_proof: str | None = Field(default=None, pattern=r"^[0-9]{10}\.[0-9a-f]{64}$", repr=False)
    github_proof: str | None = Field(
        default=None, pattern=r"^gh2\.[1-9][0-9]{0,10}\.[1-9][0-9]{0,10}\.[0-9a-f]{64}$", repr=False
    )

    def expiry(self) -> float:
        """Only the bridge can authenticate a proof; reject mixed or stale evidence locally."""
        source = self.request_context.identity_source
        if source == "keycloak-jwt":
            if (
                self.key_proof is not None
                or self.github_proof is not None
                or self.app_id is None
                or self.expires_at is None
            ):
                raise GatewayPolicyError("permission_denied")
            return self.expires_at
        if self.app_id is not None or self.expires_at is not None:
            raise GatewayPolicyError("permission_denied")
        if source == "neurwerk-api-key" and self.key_proof and self.github_proof is None:
            return int(self.key_proof[:10])
        if source == "github-account" and self.github_proof and self.key_proof is None:
            issued, expiry = map(int, self.github_proof.split(".")[1:3])
            if issued <= time.time() < expiry == issued + 300:
                return expiry
        raise GatewayPolicyError("permission_denied")


class _GithubScope(AdmissionModel):
    """Only the projected binding may opt into this proof and attribution policy."""

    mode: Literal["linked", "provider"]
    attribution_revision: str = Field(pattern=r"^[0-9a-f]{64}$")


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
    github_socket: _GithubScope | None = None


class _Catalog(AdmissionModel):
    policy_revision: Identifier
    bindings: dict[Identifier, _Binding]


class SocketEnvelope(AdmissionEnvelope):
    """Apply the virtual model's credential restriction after resolving aliases."""

    allowed_models: frozenset[ModelId] = Field(min_length=1, exclude=True)

    @override
    def resolve_model(self, requested_model: str) -> RequestContext:
        context = super().resolve_model(requested_model)
        if context.destination_id not in self.allowed_models:
            raise GatewayPolicyError("permission_denied")
        return context


@dataclass(frozen=True, repr=False)
class WebSocketConnection:
    """Keep the upstream credential separate from the immutable inspection policy."""

    envelope: SocketEnvelope
    headers: Mapping[str, str]
    app_id: str | None
    subscription: bool
    path: str
    expires_at: float
    config_digest: bytes
    key_proof: str | None
    github_proof: str | None
    github_socket: _GithubScope | None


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
            and (
                context.identity_source not in {"neurwerk-api-key", "github-account"}
                or context.provider_credential_source != "override"
            )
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


def _provider_headers(request: web.Request, context: AdmissionContext) -> dict[str, str]:
    headers = _authorization(request, context)
    if context.protocol_profile == "github-copilot-responses-v1":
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


def _allowed_models(context: AdmissionContext, binding: _Binding) -> frozenset[str]:
    """Intersect the credential, profile and grants using canonical IDs, never a guessed alias."""
    allowed = frozenset(
        model
        for model, modes in binding.credential_sources.items()
        if context.provider_credential_source in modes
    )
    scope = binding.github_socket
    if scope is None and context.identity_source != "github-account":
        return allowed
    if (
        scope is None
        or context.identity_source != "github-account"
        or scope.mode != context.identity_mode
        or not binding.subscription
        or not re.fullmatch(r"[0-9a-f]{64}", context.policy_revision)
    ):
        raise GatewayPolicyError("permission_denied")
    grants = set(context.permissions)
    return frozenset(
        model
        for model, spec in binding.model_bindings.items()
        if model in allowed
        and re.fullmatch(r"remote/github/copilot/[A-Za-z0-9_.-]{1,100}", model)
        and grants.issuperset(spec.required_permissions)
        and (not spec.allowed_profiles or context.protocol_profile in spec.allowed_profiles)
        and (
            model != COPILOT_SUBSCRIPTION
            or (
                spec.upstream_model == model
                and context.upstream_authority
                in {"api.githubcopilot.com", "api.business.githubcopilot.com"}
            )
        )
    )


def _envelope(context: AdmissionContext, binding: _Binding, path: str) -> SocketEnvelope:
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
    envelope = SocketEnvelope.model_validate(
        {
            "contract_version": 7,
            "request_context": context,
            "destination_policy": ModelDestinationPolicy.model_validate(
                policy | context.model_dump(include=_IDENTITY)
            ),
            "model_bindings": binding.model_bindings,
            "reroute_targets": binding.reroute_targets,
            "allowed_models": _allowed_models(context, binding),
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


def _check_github_projection(response: ClientResponse, context: AdmissionContext) -> None:
    """Accept only the bridge's empty 200 with the exact original v2 GitHub decision."""
    headers = response.headers
    values = headers.getall(_AUTH_CONTEXT, [])
    if (
        response.status != 200
        or headers.getall("Content-Length", []) != ["0"]
        or "Transfer-Encoding" in headers
        or "Content-Encoding" in headers
        or not response.content.at_eof()
        or any(name.lower().startswith("x-neurwerk-ws-") for name in headers)
        or headers.getall("x-request-id", []) != [context.request_id]
        or len(values) != 1
        or not values[0].isascii()
        or not 0 < len(values[0]) <= 64 * 1024
    ):
        raise GatewayPolicyError("permission_denied")
    decision = strict_json_loads(values[0])
    expected = {
        "contract_version": 2,
        "identity_source": context.identity_source,
        "identity_assurance": context.identity_assurance,
        "identity_mode": context.identity_mode,
        "principal_id": context.principal_id,
        "client_user_id": context.client_user_id,
        "permissions": list(context.permissions),
        "account_email": None,
        "groups": [],
        "credential_id": None,
        "credential_kind": None,
    }
    if decision != expected or type(decision["contract_version"]) is not int:
        raise GatewayPolicyError("permission_denied")


class WebSocketAdmission:
    """Pin each upgrade and refresh bridge-backed grants immediately before dispatch."""

    def __init__(
        self, settings: WebSocketSettings, *, tls: ssl.SSLContext | Literal[True] = True
    ) -> None:
        """Retain the projected path, never a descriptor across ConfigMap swaps."""
        self._file = Path(settings.bindings_file)
        gateway = urlsplit(settings.gateway_url)
        scheme = {"ws": "http", "wss": "https"}[gateway.scheme]
        self._check_url = f"{scheme}://{gateway.netloc}/validate/websocket"
        self._github_url = (
            f"https://{gateway.netloc}/validate/github/websocket" if scheme == "https" else None
        )
        self._github_proofs: dict[bytes, float] = {}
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
        return _Catalog.model_validate(strict_json_loads(data)), hashlib.sha256(data).digest()

    async def accept(self, request: web.Request) -> WebSocketConnection:
        """Validate the handoff before the runner acknowledges the upgrade."""
        try:
            handoff = _handoff(request)
            context = handoff.request_context
            headers = _provider_headers(request, context)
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
        connection = WebSocketConnection(
            envelope=envelope,
            headers=MappingProxyType(headers),
            app_id=handoff.app_id,
            subscription=binding.subscription,
            path=request.raw_path,
            expires_at=expires_at,
            config_digest=digest,
            key_proof=handoff.key_proof,
            github_proof=handoff.github_proof,
            github_socket=binding.github_socket,
        )
        if handoff.github_proof is not None:
            # Reserve before yielding on this listener's event loop. Never evict a live proof.
            proof_id = hashlib.sha256(handoff.github_proof.encode()).digest()
            now = time.time()
            self._github_proofs = {k: v for k, v in self._github_proofs.items() if v > now}
            if proof_id in self._github_proofs or len(self._github_proofs) >= _MAX_GITHUB_PROOFS:
                raise GatewayPolicyError("permission_denied")
            self._github_proofs[proof_id] = expires_at
            try:
                # Prove one usable grant before 101. Each create must prove its own destination.
                await self.revalidate(connection, destination=min(envelope.allowed_models))
            except (GatewayPolicyError, asyncio.CancelledError):
                self._github_proofs.pop(proof_id, None)
                raise
        return connection

    async def revalidate(
        self, connection: WebSocketConnection, *, destination: str | None = None
    ) -> None:
        """Check live grants and the pinned catalog before each protected step."""
        await self._check_policy(connection)
        source = connection.envelope.request_context.identity_source
        if source == "neurwerk-api-key":
            await self.check_key(connection)
        elif source == "github-account":
            await self._check_github(connection, destination)
        elif source == "keycloak-jwt":
            return
        else:
            raise GatewayPolicyError("permission_denied")
        # A catalog swap or expiry during the bridge call invalidates its result.
        await self._check_policy(connection)

    async def _check_policy(self, connection: WebSocketConnection) -> None:
        data = await asyncio.to_thread(self._snapshot)
        if (
            hashlib.sha256(data).digest() != connection.config_digest
            or connection.expires_at <= time.time()
        ):
            raise GatewayPolicyError("permission_denied")

    def _client(self) -> ClientSession:
        if self._pool is None:
            self._pool = create_session(
                timeout=5, tls=self._tls, limit=self._limit, auto_decompress=False
            )
        return self._pool

    async def _check_github(self, connection: WebSocketConnection, destination: str | None) -> None:
        context = connection.envelope.request_context
        scope = connection.github_socket
        if (
            self._github_url is None
            or scope is None
            or connection.github_proof is None
            or context.upstream_authority is None
            or destination is None
            or destination not in connection.envelope.allowed_models
        ):
            raise GatewayPolicyError("permission_denied")
        headers = {
            "Authorization": connection.headers["Authorization"],
            "x-request-id": context.request_id,
            "x-neurwerk-policy-revision": context.policy_revision,
            "x-neurwerk-attribution-revision": scope.attribution_revision,
            "x-neurwerk-operation": "websocket",
            "x-neurwerk-binding": context.binding_id,
            "x-neurwerk-authority": context.upstream_authority,
            "x-neurwerk-ws-proof": connection.github_proof,
            "x-neurwerk-destination": destination,
        }
        try:
            async with (
                asyncio.timeout(5),
                self._client().post(
                    self._github_url,
                    headers=headers,
                    allow_redirects=False,
                    max_headers=32,
                    max_field_size=64 * 1024 + len(_AUTH_CONTEXT) + 2,
                ) as response,
            ):
                _check_github_projection(response, context)
        except (ClientError, TimeoutError, OSError, RuntimeError, ValueError):
            raise GatewayPolicyError("permission_denied") from None

    async def check_key(self, connection: WebSocketConnection) -> None:
        """Refresh only bridge keys, with the original immutable permission snapshot."""
        context = connection.envelope.request_context
        if (
            context.identity_source != "neurwerk-api-key"
            or connection.key_proof is None
            or connection.expires_at <= time.time()
        ):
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
        try:
            async with (
                asyncio.timeout(5),
                self._client().post(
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
        """Release the independent bridge-validation pool on shutdown."""
        if self._pool is not None:
            await self._pool.close()
