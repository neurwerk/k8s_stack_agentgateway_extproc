"""Closed native-operation recipes and credential-free header projections."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal, cast

from agentgateway_extproc.config.client_profiles import NEGOTIATION_HEADERS, ClientProfiles
from agentgateway_extproc.config.copilot import CLIENT_HEADERS
from agentgateway_extproc.gen import ext_proc_pb2, shared_envoy_pb2
from agentgateway_extproc.lib.pipeline.copilot_suggestions import NES_MODEL, SUGGESTION_HOSTS
from agentgateway_extproc.models.admission import AdmissionEnvelope
from agentgateway_extproc.models.exceptions import GatewayPolicyError
from agentgateway_extproc.models.types import PROVIDER_CREDENTIAL_HEADERS, REQUEST_HEADERS

logger = logging.getLogger(__name__)

type ModelRequestKind = Literal["chat", "responses", "anthropic", "google", "completion"]


@dataclass(frozen=True)
class ModelProfile:
    """Keep parsing and credential admission in one reviewed operation recipe."""

    request_kind: ModelRequestKind
    path: str
    credential_headers: frozenset[str] = frozenset({"authorization"})
    forward_proxy_path: str | None = None


_PROFILES = {
    "openai-chat-completions-v1": ModelProfile("chat", "/v1/chat/completions"),
    "openai-responses-v1": ModelProfile("responses", "/v1/responses"),
    "openai-codex-responses-v1": ModelProfile(
        "responses", "/v1/responses", forward_proxy_path="/backend-api/codex/responses"
    ),
    "anthropic-messages-v1": ModelProfile("anthropic", "/v1/messages", frozenset({"x-api-key"})),
    "google-generate-content-v1": ModelProfile("google", "", frozenset({"x-goog-api-key"})),
    "github-copilot-chat-v1": ModelProfile("chat", "/chat/completions"),
    "github-copilot-messages-v1": ModelProfile("anthropic", "/v1/messages"),
    "github-copilot-responses-v1": ModelProfile("responses", "/responses"),
    "github-copilot-inline-v1": ModelProfile("completion", ""),
}
_RETAINED_HEADERS = frozenset(
    {
        ":method",
        ":path",
        "content-type",
        "content-encoding",
        "content-length",
        "x-session-id",
        "x-conversation-id",
        "anthropic-version",
        "accept",
        "mcp-protocol-version",
        "mcp-session-id",
        "mcp-method",
        "mcp-name",
        "last-event-id",
    }
)


def model_profile(admission: AdmissionEnvelope) -> ModelProfile:
    """Reject known but unimplemented profiles and operations explicitly."""
    context = admission.request_context
    copilot = is_copilot(admission)
    if copilot != (context.provider_id == "github-copilot") or (
        copilot
        and (
            context.entry_mode != "forward_proxy"
            or context.provider_credential_source != "override"
            or context.credential_kind is None
            or context.upstream_authority is None
            or (
                context.upstream_authority in SUGGESTION_HOSTS
                and context.protocol_profile
                not in {"github-copilot-inline-v1", "github-copilot-chat-v1"}
            )
        )
    ):
        raise GatewayPolicyError("permission_denied")
    profile = _PROFILES.get(context.protocol_profile)
    operations = (
        {"generateContent", "streamGenerateContent"}
        if profile is not None and profile.request_kind == "google"
        else {"create"}
    )
    if (
        profile is None
        or context.destination_kind != "model"
        or context.operation_id not in operations
    ):
        raise GatewayPolicyError("unsupported_feature")
    return profile


def is_copilot(admission: AdmissionEnvelope) -> bool:
    """Select only the closed Copilot profile IDs in gateway admission."""
    return admission.request_context.protocol_profile.startswith("github-copilot-")


def copilot_engine_id(path: str) -> str:
    """Extract one literal native ID without permitting query, escapes or path suffixes."""
    matched = re.fullmatch(r"/v1/engines/([A-Za-z0-9][A-Za-z0-9._-]{0,127})/completions", path)
    if matched is None:
        raise GatewayPolicyError("invalid_request")
    return cast(str, matched.group(1))


def google_model_path(path: str, operation: str) -> str:
    """Admit only the documented REST text operations, with no credential query parameters."""
    suffix = r"\?alt=sse" if operation == "streamGenerateContent" else ""
    matched = re.fullmatch(r"/v1beta/models/([A-Za-z0-9_./:-]+):" + operation + suffix, path)
    if matched is None:
        raise GatewayPolicyError("invalid_request")
    return cast(str, matched.group(1))


def operation_path(path: str, admission: AdmissionEnvelope) -> str:
    """Normalize only the verified API mount for validation, never an upstream mutation."""
    context = admission.request_context
    prefix = context.api_path_prefix or f"/bindings/{context.binding_id}"
    if context.entry_mode == "api":
        if not path.startswith(prefix + "/"):
            raise GatewayPolicyError("invalid_request")
        return path[len(prefix) :]
    return path


def header_value(header: shared_envoy_pb2.HeaderValue) -> str:
    """Read a transient header without retaining its protobuf event."""
    return header.raw_value.decode(errors="replace") if header.raw_value else header.value


DISCOVERY = "neurwerk.discovery"


def discovery_removals(
    request: ext_proc_pb2.ProcessingRequest, profiles: ClientProfiles | None
) -> list[str]:
    """Project a bodyless, gateway-authorized discovery GET onto provider headers."""
    metadata = request.metadata_context.filter_metadata
    fields = request.request_headers
    if profiles is None or set(metadata) != {DISCOVERY} or not fields.end_of_stream:
        raise GatewayPolicyError("permission_denied")
    policy = metadata[DISCOVERY]
    headers: dict[str, str] = {}
    for item in fields.headers.headers:
        name = item.key.lower()
        if name in headers or (item.raw_value and item.value):
            raise GatewayPolicyError("invalid_request")
        headers[name] = header_value(item)
    if (
        set(policy) != {"provider_id", "policy_revision", "path"}
        or headers.get(":method") != "GET"
        or not headers.get(":path", "").startswith("/")
        or headers.get(":path") != policy["path"]
        or headers.get("content-length", "0") != "0"
        or "transfer-encoding" in headers
        or "upgrade" in headers
        or not headers.get("authorization")
    ):
        raise GatewayPolicyError("invalid_request")
    keep = {":method", ":path", ":authority", ":scheme", "host", "authorization"}
    keep.update(
        profiles.negotiation_headers(headers, policy["provider_id"], policy["policy_revision"])
    )
    return sorted(headers.keys() - keep)


def request_headers(  # noqa: C901
    request: ext_proc_pb2.ProcessingRequest,
    admission: AdmissionEnvelope,
    client_profiles: ClientProfiles | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Validate transport while keeping credential values out of retained state."""
    items = request.request_headers.headers.headers
    names = [item.key.lower() for item in items]
    ambiguous = {name for name in names if name in REQUEST_HEADERS and names.count(name) > 1} | {
        item.key.lower()
        for item in items
        if item.key.lower() in REQUEST_HEADERS and item.raw_value and item.value
    }
    if any(
        item.raw_value and item.value and item.key.lower() not in REQUEST_HEADERS for item in items
    ) or (
        admission.request_context.destination_kind == "model"
        and any(names.count(name) > 1 for name in _RETAINED_HEADERS)
    ):
        raise GatewayPolicyError("invalid_request")
    for name in sorted(
        ambiguous
        | (
            set(names)
            & {"authorization-neurwerk", "x-neurwerk-authorization", "x-neurwerk-credential-mode"}
        )
    ):
        logger.warning("Ignoring header %s", name)
    headers: dict[str, str] = {
        item.key.lower(): header_value(item)
        for item in items
        if item.key.lower() in _RETAINED_HEADERS
    }
    if admission.request_context.destination_kind == "mcp":
        admission.resolve_mcp()
        # The MCP validator rejects mirrored parameter headers when inspection is
        # enabled. Retain their presence, never their uninspected values.
        headers.update({name: "" for name in names if name.startswith("mcp-param-")})
        return headers, [name for name in names if name in REQUEST_HEADERS]
    profile = model_profile(admission)
    path = operation_path(headers.get(":path", ""), admission)
    expected_path = (
        profile.forward_proxy_path
        if admission.request_context.entry_mode == "forward_proxy" and profile.forward_proxy_path
        else profile.path
    )
    if (
        headers.get(":method") != "POST"
        or (profile.request_kind not in {"google", "completion"} and path != expected_path)
        or re.fullmatch(
            r'application/json(?:\s*;\s*charset\s*=\s*(?:utf-8|"utf-8"))?',
            headers.get("content-type", "").strip(),
            re.IGNORECASE,
        )
        is None
        or headers.get("content-encoding", "identity").strip().lower() not in {"", "identity"}
        or (
            "content-length" in headers
            and re.fullmatch(r"[0-9]{1,20}", headers["content-length"]) is None
        )
    ):
        raise GatewayPolicyError("invalid_request")
    if profile.request_kind == "google":
        google_model_path(path, admission.request_context.operation_id)
    if profile.request_kind == "completion":
        model = copilot_engine_id(path)
        if admission.request_context.upstream_authority in SUGGESTION_HOSTS and model == NES_MODEL:
            raise GatewayPolicyError("unknown_model")
        if admission.resolve_model(model).resolved_model != model:
            raise GatewayPolicyError("unknown_model")
    if profile.request_kind == "anthropic" and (
        headers.get("anthropic-version", "2023-06-01" if is_copilot(admission) else None)
        != "2023-06-01"
        or (not is_copilot(admission) and "anthropic-beta" in names)
    ):
        raise GatewayPolicyError("unsupported_feature")
    source = admission.request_context.provider_credential_source
    supplied = (set(names) & PROVIDER_CREDENTIAL_HEADERS) - ambiguous
    ignored = supplied - (profile.credential_headers if source == "override" else set())
    for name in sorted(ignored):
        logger.warning("Ignoring header %s", name)
    supplied -= ignored
    preserved: frozenset[str] = frozenset()
    if source == "override":
        if not supplied:
            raise GatewayPolicyError("provider_credential_required")
        if supplied != profile.credential_headers:
            raise GatewayPolicyError("invalid_provider_credential")
        bearer_chars = r"[A-Za-z0-9._~+/=-]{1,16384}"
        if is_copilot(admission):
            # Copilot v2 uses semicolon-separated fields followed by a colon and MAC.
            bearer_chars = r"[A-Za-z0-9._~+/=:;-]{1,16384}"
        for item in items:
            if (
                item.key.lower() in supplied
                and re.fullmatch(
                    rf"(?i:Bearer) {bearer_chars}"
                    if item.key.lower() == "authorization"
                    else r"[A-Za-z0-9._~+/=-]{1,16384}",
                    header_value(item),
                )
                is None
            ):
                logger.warning("Ignoring header %s", item.key.lower())
                raise GatewayPolicyError("invalid_provider_credential")
        preserved = profile.credential_headers
    removed: list[str] = [
        name for name in names if name in REQUEST_HEADERS and name not in preserved
    ]
    if is_copilot(admission):
        authority = admission.request_context.upstream_authority
        if authority is None or len(names) != len(set(names)):
            raise GatewayPolicyError("invalid_request")
        _validate_copilot_origin(items, authority)
        removed.extend(_copilot_removed_headers(items, admission, client_profiles))
        headers = {key: value for key, value in headers.items() if key not in removed}
        removed = sorted(set(removed))
    return headers, removed


def _validate_copilot_origin(items: Iterable[shared_envoy_pb2.HeaderValue], authority: str) -> None:
    """Compare every representation of the inner origin to the fixed, trusted binding."""
    origin = {
        item.key.lower(): header_value(item)
        for item in items
        if item.key.lower() in {"host", ":authority", ":scheme"}
    }
    if origin.pop(":scheme", None) != "https" or not origin:
        raise GatewayPolicyError("invalid_request")
    allowed = {authority, f"{authority}:443"}
    if any(not value.isascii() or value.lower() not in allowed for value in origin.values()):
        raise GatewayPolicyError("invalid_request")


def _copilot_removed_headers(
    items: Iterable[shared_envoy_pb2.HeaderValue],
    admission: AdmissionEnvelope,
    profiles: ClientProfiles | None,
) -> list[str]:
    """Discard unreviewed IDE context headers before native provider dispatch."""
    transport = {
        ":authority",
        ":method",
        ":path",
        ":scheme",
        "host",
        "authorization",
        "content-type",
        "content-encoding",
        "content-length",
    }
    if profiles is not None:
        context = admission.request_context
        hints = NEGOTIATION_HEADERS | profiles.metadata
        versions = {
            item.key.lower(): header_value(item) for item in items if item.key.lower() in hints
        }
        transport.update(
            profiles.negotiation_headers(versions, context.provider_id, context.policy_revision)
        )
    return [
        item.key.lower()
        for item in items
        if item.key.lower() not in transport
        and (
            (pattern := CLIENT_HEADERS.get(item.key.lower())) is None
            or not re.fullmatch(pattern, header_value(item))
        )
    ]
