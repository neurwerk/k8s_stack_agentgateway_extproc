"""Provider-scoped negotiation rules projected by the gateway chart."""

import re
from collections.abc import Mapping
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agentgateway_extproc.config.copilot import CLIENT_HEADERS
from agentgateway_extproc.models.exceptions import GatewayPolicyError

type _Pattern = Annotated[str, Field(min_length=3, max_length=256)]
type _Id = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9-]{0,47}$")]
type _Metadata = Annotated[str, Field(pattern=r"^(x-|vscode-|editor-)[a-z0-9-]+$", max_length=64)]


class ClientProfile(BaseModel):
    """Optional discard-only hints. Accept old projections during the upgrade."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    integration_ids: tuple[_Id, ...] = Field(default=(), alias="integrationIds", max_length=16)
    editor: _Pattern | None = Field(default=None, alias="editorVersionPattern")
    plugin: _Pattern | None = Field(default=None, alias="pluginVersionPattern")
    discard: tuple[_Metadata, ...] = Field(alias="discardHeaders", min_length=1, max_length=16)


class ClientProfiles(BaseModel):
    """Validate the provider policy independently of client identity."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    revision: str = Field(alias="policyRevision", pattern=r"^[a-f0-9]{64}$")
    provider_id: _Id = Field(alias="providerId")
    api_version: _Pattern = Field(alias="apiVersionPattern")
    clients: tuple[ClientProfile, ...] = Field(default=(), max_length=16)

    @model_validator(mode="after")
    def validate_profiles(self) -> Self:
        """Only provider-owned negotiation fields may reach the wire."""
        for client in self.clients:
            if len(set(client.discard)) != len(client.discard) or any(
                name in NEGOTIATION_HEADERS
                or name in CLIENT_HEADERS
                or name in {"x-api-key", "x-goog-api-key"}
                or name.startswith(("x-neurwerk-", "x-agentgateway-"))
                for name in client.discard
            ):
                raise ValueError("invalid discard-only metadata")  # noqa: TRY003
        try:
            if (
                not self.api_version.removeprefix("(?i)").startswith("^")
                or not self.api_version.endswith("$")
                or re.fullmatch(self.api_version, "", re.ASCII)
            ):
                raise ValueError("invalid compatibility expression")  # noqa: TRY003
        except re.error:
            raise ValueError("invalid compatibility expression") from None  # noqa: TRY003
        return self

    @property
    def metadata(self) -> frozenset[str]:
        """These headers must never reach the provider."""
        return frozenset(name for client in self.clients for name in client.discard)

    def negotiation_headers(
        self, headers: Mapping[str, str], provider: str | None, revision: str
    ) -> dict[str, str]:
        """Validate negotiation metadata after the gateway selects the provider."""
        if self.provider_id != provider or self.revision != revision:
            raise GatewayPolicyError("permission_denied")
        if any(len(headers[name]) > 512 for name in self.metadata if name in headers):
            raise GatewayPolicyError("invalid_request")
        result = {}
        for name, pattern in _NEGOTIATION.items():
            value = headers.get(name)
            if value is None:
                continue
            if len(value) > 256 or not re.fullmatch(pattern or self.api_version, value, re.ASCII):
                raise GatewayPolicyError("invalid_request")
            result[name] = value
        return result


_PRODUCT = r"[a-zA-Z0-9][a-zA-Z0-9._+-]*"
_VERSION = rf"{_PRODUCT}(?:/{_PRODUCT}){{1,3}}"
_NEGOTIATION = {
    "editor-version": _VERSION,
    "editor-plugin-version": _VERSION,
    "copilot-integration-id": _PRODUCT,
    "x-github-api-version": None,
}
NEGOTIATION_HEADERS = frozenset(_NEGOTIATION)
