"""Best-effort, bounded lookup of effective notice preferences from Studio."""

from __future__ import annotations

import asyncio
import json
import ssl
import time
from collections import OrderedDict

import aiohttp
from pydantic import BaseModel, ConfigDict

from agentgateway_extproc.config.settings import NoticePreferencesSettings
from agentgateway_extproc.lib.http import create_session
from agentgateway_extproc.models.admission import AdmissionContext
from agentgateway_extproc.models.destination import ModelDestinationPolicy

_PATH = "/internal/v1/notice-preferences"
_TTL = 30.0
_CAPACITY = 1024
_MAX_BYTES = 2048


class NoticePreferences(BaseModel):
    """Effective display flags; missing and invalid replies use all-on defaults."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    notices_enabled: bool = True
    show_no_pii: bool = True
    show_pass: bool = True
    show_changes: bool = True
    show_reroutes: bool = True
    show_timing: bool = True
    show_no_faces: bool = True
    show_detected_faces: bool = True
    show_unscanned_faces: bool = True


DEFAULT_PREFERENCES = NoticePreferences()


class NoticePreferencesClient:
    """Share a short-lived, principal-scoped cache across request streams."""

    def __init__(
        self, settings: NoticePreferencesSettings, client: aiohttp.ClientSession | None = None
    ) -> None:
        """Create the private mTLS client only when lookup is enabled."""
        self._settings = settings
        self._cache: OrderedDict[tuple[str, str | None], tuple[float, NoticePreferences]] = (
            OrderedDict()
        )
        self._owns_client = client is None and settings.enabled
        self._client = client
        if settings.enabled and client is None:
            if not settings.ca_cert or not settings.client_cert or not settings.client_key:
                raise ValueError("notice preferences require mTLS files")  # noqa: TRY003
            context = ssl.create_default_context(cafile=settings.ca_cert)
            context.load_cert_chain(certfile=settings.client_cert, keyfile=settings.client_key)
            self._client = create_session(settings.timeout, tls=context)

    async def close(self) -> None:
        """Release the owned connection pool."""
        if self._owns_client and self._client is not None:
            await self._client.close()

    async def get(self, policy: ModelDestinationPolicy | AdmissionContext) -> NoticePreferences:
        """Fetch at most once per stream; errors never delay model traffic beyond the timeout."""
        if not self._settings.enabled or self._client is None:
            return DEFAULT_PREFERENCES
        personal_id = policy.credential_id if policy.credential_kind == "personal" else None
        key = (policy.principal_id, personal_id)
        now = time.monotonic()
        cached = self._cache.get(key)
        if cached is not None and cached[0] > now:
            self._cache.move_to_end(key)
            return cached[1]
        self._cache.pop(key, None)
        params = {"principal_id": policy.principal_id}
        if personal_id is not None:
            params["credential_id"] = personal_id
        try:
            async with asyncio.timeout(self._settings.timeout):
                async with self._client.get(
                    self._settings.base_url.rstrip("/") + _PATH,
                    params=params,
                    allow_redirects=False,
                ) as response:
                    if not 200 <= response.status < 300:
                        return DEFAULT_PREFERENCES
                    content = bytearray()
                    async for chunk in response.content.iter_chunked(65_536):
                        if len(content) + len(chunk) > _MAX_BYTES:
                            return DEFAULT_PREFERENCES
                        content.extend(chunk)
                # Accept the old five-field Studio contract during rollout, but not
                # partial replies or unknown fields in either version.
                payload = json.loads(content)
                legacy = {
                    "show_no_pii",
                    "show_pass",
                    "show_changes",
                    "show_reroutes",
                    "show_timing",
                }
                if not isinstance(payload, dict) or set(payload) not in {
                    frozenset(legacy),
                    frozenset(NoticePreferences.model_fields),
                }:
                    return DEFAULT_PREFERENCES
                preferences = NoticePreferences.model_validate(payload, strict=True)
        except (TimeoutError, aiohttp.ClientError, ValueError):
            return DEFAULT_PREFERENCES
        self._cache[key] = (time.monotonic() + _TTL, preferences)
        self._cache.move_to_end(key)
        if len(self._cache) > _CAPACITY:
            self._cache.popitem(last=False)
        return preferences
