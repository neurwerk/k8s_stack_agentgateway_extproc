"""Derive opaque policy-session keys from trusted destination context."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets

from agentgateway_extproc.models.admission import McpRequestContext, RequestContext
from agentgateway_extproc.models.engine import EngineMcpRequest, EngineRequest

_SESSION_KEY_VERSION = "neurwerk-pii-session-v3"
_HTTP_OVERRIDE_KEY = secrets.token_bytes(32)


def http_conversation_id(reference: bytes, *, override: dict[str, bytes]) -> str:
    """Bind the conversation locally without creating a reusable credential identifier."""
    if not override:
        # Shared credentials and verified GitHub accounts are scoped by admission evidence.
        return "http:" + hashlib.sha256(reference).hexdigest()
    encoded = _length_frame((("conversation", reference), *sorted(override.items())))
    return "http:" + hmac.digest(_HTTP_OVERRIDE_KEY, encoded, "sha256").hex()


def inspection_scope(context: RequestContext | McpRequestContext) -> str:
    """Bind reusable state to verified evidence, routing and the selected policy."""
    parts = (
        context.identity_version,
        context.identity_source,
        context.identity_assurance,
        context.identity_mode,
        context.principal_id,
        context.client_user_id,
        context.credential_context_version,
        context.credential_kind,
        context.credential_id,
        context.entry_mode,
        context.binding_id,
        context.api_path_prefix,
        context.provider_id,
        context.provider_credential_source,
        context.upstream_authority,
        context.protocol_profile,
        context.operation_id,
        context.destination_kind,
        context.destination_id,
        context.dispatch_binding_id,
        context.dispatch_destination_id,
        context.resolved_model if isinstance(context, RequestContext) else None,
        context.target_credential_mode if isinstance(context, RequestContext) else None,
        context.policy_revision,
        context.pii_policy.enabled,
        context.pii_policy.observe,
    )
    return hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()


def make_session_key(
    context: RequestContext | McpRequestContext,
    request: EngineRequest,
    *,
    conversation_id: str | None = None,
    mcp_session_id: str | None = None,
    request_nonce: bytes | None = None,
) -> str:
    """Hash length-framed trusted identity, destination, and session components."""
    if isinstance(request, EngineMcpRequest):
        if context.destination_kind != "mcp":
            raise ValueError("MCP request requires MCP destination metadata")  # noqa: TRY003
        session_kind = "session" if mcp_session_id is not None else "request"
        if mcp_session_id is not None:
            reference = mcp_session_id
        elif request_nonce is not None:
            reference = request_nonce.hex()
        else:
            raise ValueError("request-scoped MCP session requires a nonce")  # noqa: TRY003
    else:
        if context.destination_kind != "model":
            raise ValueError("model request requires model destination metadata")  # noqa: TRY003
        if conversation_id is not None:
            session_kind = "conversation"
            reference = conversation_id
        elif request_nonce is not None:
            session_kind = "request"
            reference = request_nonce.hex()
        else:
            raise ValueError("model request requires a conversation or request nonce")  # noqa: TRY003
    encoded = _length_frame(
        (
            ("version", _SESSION_KEY_VERSION.encode()),
            ("scope", inspection_scope(context).encode()),
            ("session_kind", session_kind.encode()),
            ("reference", reference.encode()),
        )
    )
    return hashlib.sha256(encoded).hexdigest()


def _length_frame(parts: tuple[tuple[str, bytes], ...]) -> bytes:
    encoded = bytearray()
    for label, value in parts:
        label_bytes = label.encode("ascii")
        encoded.extend(len(label_bytes).to_bytes(2, "big"))
        encoded.extend(label_bytes)
        encoded.extend(len(value).to_bytes(4, "big"))
        encoded.extend(value)
    return bytes(encoded)
