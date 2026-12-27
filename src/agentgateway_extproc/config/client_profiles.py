"""Provider-scoped negotiation rules projected by the gateway chart."""

import re
from collections.abc import Mapping
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agentgateway_extproc.config.copilot import CLIENT_HEADERS
from agentgateway_extproc.models.exceptions import GatewayPolicyError

type _Pattern = Annotated[str, Field(min_length=3, max_length=256)]
type _Id = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9-]{0,47}$")]
type _Metadata = Annotated[
    str, Field(pattern=r"^(x-[a-z0-9-]+|vscode-[a-z0-9-]+|editor-device-id)$", max_length=64)
]


class ClientProfile(BaseModel):
    """Only client negotiation fields may vary with the IDE."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    integration_ids: tuple[_Id, ...] = Field(alias="integrationIds", min_length=1, max_length=16)
    editor: _Pattern = Field(alias="editorVersionPattern")
    plugin: _Pattern = Field(alias="pluginVersionPattern")
    discard: tuple[_Metadata, ...] = Field(alias="discardHeaders", min_length=1, max_length=16)


class ClientProfiles(BaseModel):
    """Reject stale policy and ambiguous clients on either transport."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    revision: str = Field(alias="policyRevision", pattern=r"^[a-f0-9]{64}$")
    provider_id: _Id = Field(alias="providerId")
    api_version: _Pattern = Field(alias="apiVersionPattern")
    clients: tuple[ClientProfile, ...] = Field(min_length=1, max_length=16)

    @model_validator(mode="after")
    def validate_profiles(self) -> Self:
        """Validate chart-owned patterns and unique selectors before accepting traffic."""
        ids = [name for client in self.clients for name in client.integration_ids]
        if len(set(ids)) != len(ids):
            raise ValueError("ambiguous client integration")  # noqa: TRY003
        patterns = [self.api_version]
        for client in self.clients:
            if len(set(client.discard)) != len(client.discard) or any(
                name in NEGOTIATION_HEADERS
                or name in CLIENT_HEADERS
                or name in {"x-api-key", "x-goog-api-key"}
                or name.startswith(("x-neurwerk-", "x-agentgateway-"))
                for name in client.discard
            ):
                raise ValueError("invalid discard-only metadata")  # noqa: TRY003
            patterns.extend((client.editor, client.plugin))
        try:
            for pattern in patterns:
                if (
                    not pattern.startswith(("^", "(?i)^"))
                    or not pattern.endswith("$")
                    or re.fullmatch(pattern, "", re.ASCII)
                ):
                    raise ValueError("invalid compatibility expression")  # noqa: TRY003
        except re.error:
            raise ValueError("invalid compatibility expression") from None  # noqa: TRY003
        return self

    @property
    def metadata(self) -> frozenset[str]:
        """These headers identify a client rule but must never reach the provider."""
        return frozenset(name for client in self.clients for name in client.discard)

    def negotiation_headers(
        self, headers: Mapping[str, str], provider: str | None, revision: str
    ) -> dict[str, str]:
        """Validate negotiation metadata after the gateway selects the provider."""
        if self.provider_id != provider or self.revision != revision:
            raise GatewayPolicyError("permission_denied")
        integration = headers.get("copilot-integration-id")
        editor = headers.get("editor-version")
        plugin = headers.get("editor-plugin-version")
        api = headers.get("x-github-api-version")
        supplied = {name for name in self.metadata if name in headers}
        if any(
            len(headers[name]) > 512 or not headers[name].isascii()
            for name in NEGOTIATION_HEADERS | supplied
            if name in headers
        ):
            raise GatewayPolicyError("invalid_request")
        if api is not None and not re.fullmatch(self.api_version, api, re.ASCII):
            raise GatewayPolicyError("invalid_request")
        # A known selector binds every other hint. Unknown selectors by themselves
        # are discarded; they cannot admit plugin or client-specific metadata.
        selected = [
            c
            for c in self.clients
            if integration in c.integration_ids
            or (editor is not None and re.fullmatch(c.editor, editor, re.ASCII))
        ]
        if not selected and not supplied and plugin is None:
            return {"x-github-api-version": api} if api is not None else {}
        if len(selected) != 1:
            raise GatewayPolicyError("invalid_request")
        client = selected[0]
        if (
            (integration is not None and integration not in client.integration_ids)
            or (editor is not None and not re.fullmatch(client.editor, editor, re.ASCII))
            or (plugin is not None and not re.fullmatch(client.plugin, plugin, re.ASCII))
            or not supplied.issubset(client.discard)
        ):
            raise GatewayPolicyError("invalid_request")
        return {name: headers[name] for name in NEGOTIATION_HEADERS if name in headers}


NEGOTIATION_HEADERS = frozenset(
    {"editor-version", "editor-plugin-version", "copilot-integration-id", "x-github-api-version"}
)
