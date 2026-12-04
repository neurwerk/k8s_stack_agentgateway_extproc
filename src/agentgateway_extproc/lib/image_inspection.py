"""Bounded private OpenAI-compatible inspection of canonical images."""

from __future__ import annotations

import asyncio
import base64
import re
import ssl
from typing import Literal

import aiohttp
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agentgateway_extproc.config.settings import ImageInspectionSettings
from agentgateway_extproc.lib.http import create_session
from agentgateway_extproc.lib.json_limits import strict_json_loads

_MAX_RESPONSE_BYTES = 262_144
_IMAGE_ONLY = re.compile(r"(?:\s*!\[image\]\(image_\d+\.png\)\s*)+")


class ImageInspectionResult(BaseModel):
    """Retain only a bounded inspection outcome and optional transcription."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    outcome: Literal["text_extracted", "no_text_detected", "unreadable", "failed"]
    transcription: str | None = Field(default=None, max_length=100_000)


class ImageInspectionTimeoutError(Exception):
    """Report a naturally distinct private inspection timeout."""


class ImageInspectionClient:
    """Call one administrator-configured image reader with fixed request settings."""

    def __init__(
        self,
        settings: ImageInspectionSettings,
        client: aiohttp.ClientSession | None = None,
    ) -> None:
        """Own a verified HTTP client unless a test transport is supplied."""
        self.settings = settings
        self._client = client
        self._owns_client = client is None
        if client is None and settings.enabled:
            self._client = create_session(
                settings.timeout,
                tls=ssl.create_default_context(cafile=settings.ca_cert),
                limit=1,
                auto_decompress=False,
            )

    async def inspect(self, png: bytes) -> ImageInspectionResult:
        """Inspect one canonical PNG and collapse all non-timeout failures."""
        client = self._client
        key = self.settings.api_key
        if not self.settings.enabled or client is None or key is None:
            return ImageInspectionResult(outcome="failed")
        uri = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        payload = {
            "model": self.settings.model,
            "temperature": 0.2,
            "top_p": 0.9,
            "max_tokens": 2048,
            "stream": False,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": uri}},
                    ],
                },
            ],
        }
        try:
            async with (
                asyncio.timeout(self.settings.timeout),
                client.request(
                    "POST",
                    self.settings.base_url.rstrip("/") + "/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {key.get_secret_value()}",
                        "Accept-Encoding": "identity",
                    },
                    json=payload,
                    allow_redirects=False,
                ) as response,
            ):
                if not 200 <= response.status < 300 or response.headers.getall(
                    "content-encoding", ["identity"]
                ) != ["identity"]:
                    return ImageInspectionResult(outcome="failed")
                content = bytearray()
                async for chunk in response.content.iter_chunked(65_536):
                    if len(content) + len(chunk) > _MAX_RESPONSE_BYTES:
                        return ImageInspectionResult(outcome="failed")
                    content.extend(chunk)
            return _parse_result(content)
        except TimeoutError:
            raise ImageInspectionTimeoutError from None
        except (aiohttp.ClientError, UnicodeDecodeError, ValueError, ValidationError):
            return ImageInspectionResult(outcome="failed")

    async def close(self) -> None:
        """Close the owned HTTP transport."""
        if self._owns_client and self._client is not None:
            await self._client.close()


def _parse_result(content: bytearray) -> ImageInspectionResult:
    value = strict_json_loads(content.decode("utf-8"))
    if not isinstance(value, dict):
        return ImageInspectionResult(outcome="failed")
    choices = value.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        return ImageInspectionResult(outcome="failed")
    choice = choices[0]
    if not isinstance(choice, dict):
        return ImageInspectionResult(outcome="failed")
    if choice.get("finish_reason") == "length":
        return ImageInspectionResult(outcome="unreadable")
    if choice.get("finish_reason") != "stop":
        return ImageInspectionResult(outcome="failed")
    message = choice.get("message")
    text = message.get("content") if isinstance(message, dict) else None
    if not isinstance(text, str) or not text.strip():
        return ImageInspectionResult(outcome="failed")
    transcription = text.strip()
    if _IMAGE_ONLY.fullmatch(transcription):
        return ImageInspectionResult(outcome="no_text_detected")
    return ImageInspectionResult(outcome="text_extracted", transcription=transcription)
