"""Shared, fail-closed native Docling async client with no waiting queue."""

from __future__ import annotations

import asyncio
import logging
import re
import ssl
import threading
import time

import aiohttp

from agentgateway_extproc.config.settings import DoclingSettings
from agentgateway_extproc.lib.documents import (
    _MIMES,
    MAX_TEXT,
    DocumentError,
    ImageBatch,
    Upload,
    inspect_canonical_faces,
    preflight,
    project_document,
)
from agentgateway_extproc.lib.extraction_diagnostics import log_native_errors, native_error_metadata
from agentgateway_extproc.lib.http import create_session
from agentgateway_extproc.lib.image_inspection import (
    ImageInspectionClient,
    ImageInspectionTimeoutError,
)
from agentgateway_extproc.lib.json_limits import strict_json_loads
from agentgateway_extproc.lib.local_attachments import LocalAttachments
from agentgateway_extproc.lib.native_admission import (
    NATIVE_ADMISSION_HEADER,
    NATIVE_NOT_FORWARDED,
    SELF_HOSTED_API_PREFIX,
)
from agentgateway_extproc.models.engine import EngineAttachmentPart

_STATUSES = {"pending", "started", "success", "partial_success", "failure", "skipped"}
_ACTIVE = {"pending", "started"}
_TASK_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")
_GATEWAY_SUBMISSION_PATH = "/document/file/async"
_logger = logging.getLogger(__name__)


class _SubmissionNotForwardedError(DocumentError):
    """The trusted gateway confirmed no conversion could have started."""


def _http_rejection(response: aiohttp.ClientResponse, *, gateway_submission: bool) -> DocumentError:
    # The gateway reserves this field and strips it from upstream responses.
    if (
        gateway_submission
        and response.status == 503
        and response.headers.getall(NATIVE_ADMISSION_HEADER, []) == [NATIVE_NOT_FORWARDED]
    ):
        return _SubmissionNotForwardedError(
            reason="extraction_unavailable",
            diagnostic="gateway_submission_not_forwarded",
            http_status=503,
        )
    return DocumentError(
        reason="extraction_unavailable",
        diagnostic="http_status_rejected",
        http_status=response.status,
    )


class DoclingClient:
    """Admit one batch until all local work and its native job have stopped."""

    def __init__(
        self,
        settings: DoclingSettings,
        client: aiohttp.ClientSession | None = None,
        image_inspection: ImageInspectionClient | None = None,
    ) -> None:
        """Own one verified HTTP client; an injected transport is for local tests."""
        self.settings = settings
        self._client = client
        self._owns_client = client is None
        if client is None and settings.enabled:
            self._client = create_session(
                30,
                tls=ssl.create_default_context(cafile=settings.ca_cert),
                limit=1,
                auto_decompress=False,
            )
        self._task: asyncio.Task[dict[int, str]] | None = None
        self._abandoned = threading.Event()
        self._poisoned = False
        self._closed = False
        self._active_stage = "extraction"
        self.image_inspection = image_inspection
        self.local_attachments = LocalAttachments(settings)

    async def convert(
        self,
        parts: list[EngineAttachmentPart],
        *,
        images: ImageBatch | None = None,
        inspect_images: set[int] | None = None,
        pdf_mode: str | None = None,
        document_mode: str | None = None,
        incomplete: set[int] | None = None,
    ) -> list[str]:
        """Extract every attachment, preserving the legacy ordered result."""
        texts = await self.convert_selected(
            parts,
            set(range(len(parts))),
            images=images,
            inspect_images=inspect_images,
            pdf_mode=pdf_mode,
            document_mode=document_mode,
            incomplete=incomplete,
        )
        return list(texts.values())

    async def convert_selected(
        self,
        parts: list[EngineAttachmentPart],
        selected: set[int],
        *,
        images: ImageBatch | None = None,
        inspect_images: set[int] | None = None,
        pdf_mode: str | None = None,
        document_mode: str | None = None,
        incomplete: set[int] | None = None,
    ) -> dict[int, str]:
        """Admit one batch; an empty selection normalizes images without Docling."""
        if (
            (selected and not self.settings.enabled)
            or self._closed
            or self._poisoned
            or self._task is not None
        ):
            raise DocumentError(reason="extraction_unavailable", diagnostic="admission_unavailable")
        abandoned = threading.Event()
        self._abandoned = abandoned
        self._active_stage = "extraction"
        deadline = time.monotonic() + self.settings.timeout
        task = asyncio.create_task(
            self._batch(
                parts,
                selected,
                abandoned,
                deadline,
                images,
                inspect_images or set(),
                pdf_mode,
                document_mode,
                incomplete,
            )
        )
        self._task = task
        task.add_done_callback(self._finished)
        try:
            async with asyncio.timeout(self.settings.timeout):
                return await asyncio.shield(task)
        except TimeoutError:
            abandoned.set()
            reason = (
                "image_inspection_timeout"
                if self._active_stage == "image_inspection"
                else "extraction_timeout"
            )
            raise DocumentError(504, reason=reason, diagnostic="batch_timeout") from None
        except asyncio.CancelledError:
            abandoned.set()
            raise

    def _finished(self, task: asyncio.Task[dict[int, str]]) -> None:
        # Retrieve errors even after the requesting stream has gone away.
        if not task.cancelled():
            error = task.exception()
            if self._abandoned.is_set() and isinstance(error, DocumentError):
                error.log()
        self._task = None

    async def close(self) -> None:
        """Stop admission and allow at most five seconds of native-job draining."""
        self._closed = True
        self._abandoned.set()
        await self.local_attachments.close()
        if self._task is not None:
            await asyncio.wait({self._task}, timeout=5)
        if self._owns_client and self._client is not None:
            await self._client.close()

    async def _batch(
        self,
        parts: list[EngineAttachmentPart],
        selected: set[int],
        abandoned: threading.Event,
        deadline: float,
        images: ImageBatch | None = None,
        inspect_images: set[int] | None = None,
        pdf_mode: str | None = None,
        document_mode: str | None = None,
        incomplete: set[int] | None = None,
    ) -> dict[int, str]:
        """Validate every part before extracting the selected uploads in order."""
        try:
            uploads = await asyncio.to_thread(
                preflight, parts, self.settings, images, abandoned, deadline
            )
        except DocumentError:
            raise
        except Exception:  # noqa: BLE001
            # Third-party parsers have multiple malformed-input exception types.
            raise DocumentError(400, diagnostic="preflight_failed") from None
        del parts
        try:
            return await self._extract_uploads(
                uploads,
                selected,
                abandoned,
                deadline,
                images,
                inspect_images,
                pdf_mode,
                document_mode,
                incomplete,
            )
        finally:
            for upload in uploads:
                upload.data = b""

    async def _extract_uploads(  # noqa: C901
        self,
        uploads: list[Upload],
        selected: set[int],
        abandoned: threading.Event,
        deadline: float,
        images: ImageBatch | None,
        inspect_images: set[int] | None,
        pdf_mode: str | None,
        document_mode: str | None,
        incomplete: set[int] | None,
    ) -> dict[int, str]:
        """Extract each selected upload once, retaining admission until completion."""
        if any(
            (pdf_mode if upload.format == "pdf" and pdf_mode is not None else document_mode)
            == "block"
            for upload in uploads
            if upload.format != "img"
        ):
            raise DocumentError(403, reason="attachments_disabled")
        # The retained task owns the thread and native job, not the caller timeout.
        output: dict[int, str] = {}
        pages = size = 0
        for index, upload in enumerate(uploads):
            if index not in selected:
                upload.data = b""
                continue
            if abandoned.is_set():
                break
            if time.monotonic() >= deadline:
                raise DocumentError(504, reason="extraction_timeout", diagnostic="batch_timeout")
            canonical_image = (
                upload.data
                if index in (inspect_images or set()) and upload.format == "img"
                else None
            )
            self._active_stage = "extraction"
            document = await self._convert_one(upload, abandoned)
            upload.data = b""
            if abandoned.is_set():
                break
            text, count = await asyncio.to_thread(
                project_document,
                document,
                upload,
                self.settings.pages - pages,
                allow_empty_image=images is not None and images.policy_version >= 3,
            )
            if upload.extraction_incomplete:
                if not text.strip():
                    raise DocumentError(diagnostic="projection_incomplete", has_text=False)
                if incomplete is not None:
                    incomplete.add(index)
                text = (
                    "Warning: document extraction is incomplete. Acknowledge that content is "
                    "missing and do not infer the missing content.\n\n" + text
                )
            if images is not None and upload.format == "img":
                if index in (inspect_images or set()):
                    if canonical_image is None:
                        raise DocumentError(reason="image_inspection_failed")
                    self._active_stage = "image_inspection"
                    await self._inspect_image(index, canonical_image, images, abandoned, deadline)
                    if images.protect_faces and images.defer_face_inspection:
                        if abandoned.is_set() or time.monotonic() >= deadline:
                            raise DocumentError(504, reason="image_inspection_timeout")
                        self._active_stage = "image_analysis"
                        await asyncio.to_thread(
                            inspect_canonical_faces, images, index, canonical_image
                        )
                inspection = images.inspections.get(index)
                transcription = (
                    inspection.transcription
                    if inspection is not None and inspection.outcome == "text_extracted"
                    else None
                )
                images.text_present[index] = bool(text.strip() or transcription)
                if transcription is not None:
                    text = (
                        f"{text}\n\n[Image inspection transcription]\n{transcription}"
                        if text
                        else transcription
                    )
                text = text or "[Image: no text extracted]"
            document = None
            pages += count
            size += len(text)
            if size > MAX_TEXT:
                raise DocumentError(413, diagnostic="batch_text_limit")
            output[index] = text
        return output

    async def _inspect_image(
        self,
        index: int,
        png: bytes,
        images: ImageBatch,
        abandoned: threading.Event,
        deadline: float,
    ) -> None:
        """Inspect one canonical image after its complete Docling projection."""
        if abandoned.is_set():
            return
        if time.monotonic() >= deadline:
            raise DocumentError(504, reason="image_inspection_timeout")
        inspector = self.image_inspection
        if inspector is None:
            raise DocumentError(reason="image_inspection_failed")
        try:
            async with asyncio.timeout(deadline - time.monotonic()):
                result = await inspector.inspect(png)
        except (TimeoutError, ImageInspectionTimeoutError):
            raise DocumentError(504, reason="image_inspection_timeout") from None
        if abandoned.is_set() or time.monotonic() >= deadline:
            raise DocumentError(504, reason="image_inspection_timeout")
        images.inspections[index] = result
        if result.outcome == "unreadable":
            raise DocumentError(403, reason="image_inspection_unreadable")
        if result.outcome == "failed":
            raise DocumentError(reason="image_inspection_failed")

    async def _convert_one(
        self,
        upload: Upload,
        abandoned: threading.Event,
    ) -> object:
        terminal = False
        gateway = self.settings.mode == "gateway"
        poll_path = "/document/status" if gateway else "/v1/status/poll"
        result_path = "/document/result" if gateway else "/v1/result"
        try:
            value = await self._http(
                "POST",
                _GATEWAY_SUBMISSION_PATH if gateway else "/v1/convert/file/async",
                limit=65_536,
                upload=upload,
            )
            task_id, status = _task_status(value)
            while status in _ACTIVE:
                # The native job is not cancelled by an HTTP/caller timeout.
                await asyncio.sleep(0.1)
                value = await self._http("GET", f"{poll_path}/{task_id}?wait=2", limit=65_536)
                _, status = _task_status(value, task_id)
            terminal = True
        except _SubmissionNotForwardedError:
            terminal = True
            raise
        finally:
            if not terminal:
                # A lost POST reply or status does not prove native capacity is free.
                self._poisoned = True
                _logger.warning("Docling admission disabled: native job completion is unknown")
        if status not in {"success", "partial_success"}:
            log_native_errors([value], task_id)
            raise DocumentError(
                diagnostic="task_unsuccessful", task_id=task_id, native_status=status
            )
        if abandoned.is_set():
            return None
        value = await self._http(
            "GET", f"{result_path}/{task_id}", limit=self.settings.max_response_bytes
        )
        if (
            not isinstance(value, dict)
            or value.get("status") not in ("success", "partial_success")
            or not isinstance(value.get("errors"), list)
            or any(
                not isinstance(error, dict)
                or any(
                    not isinstance(error.get(field), str)
                    for field in ("component_type", "module_name", "error_message")
                )
                for error in value["errors"]
            )
            or (value["status"] == "success" and value["errors"] != [])
            or not isinstance(value.get("document"), dict)
        ):
            result = value if isinstance(value, dict) else {}
            errors = result.get("errors")
            log_native_errors(errors, task_id)
            error_metadata = native_error_metadata(errors)
            raise DocumentError(
                diagnostic="result_rejected",
                task_id=task_id,
                native_status=result.get("status"),
                error_count=len(errors) if isinstance(errors, list) else None,
                errors_present=isinstance(errors, list),
                document_present=isinstance(result.get("document"), dict),
                category=error_metadata.get("category"),
                page_no=error_metadata.get("page_no"),
                stop_reason=error_metadata.get("stop_reason"),
                error_code=error_metadata.get("error_code"),
            )
        upload.extraction_incomplete = (
            status == "partial_success" or value["status"] == "partial_success"
        )
        return value["document"].get("json_content")

    async def _http(
        self,
        method: str,
        path: str,
        *,
        limit: int,
        upload: Upload | None = None,
    ) -> object:
        client = self._client
        gateway = self.settings.mode == "gateway"
        key = self.settings.gateway_api_key if gateway else self.settings.api_key
        origin = self.settings.gateway_base_url if gateway else self.settings.base_url
        if client is None or key is None or origin is None:
            raise DocumentError(reason="extraction_unavailable", diagnostic="transport_unavailable")
        credential = key.get_secret_value()
        auth = {"Authorization": f"Bearer {credential}"} if gateway else {"X-Api-Key": credential}
        route = SELF_HOSTED_API_PREFIX + path if gateway else path
        form = self._form(upload) if upload is not None else None
        gateway_submission = gateway and method == "POST" and path == _GATEWAY_SUBMISSION_PATH
        try:
            async with (
                asyncio.timeout(30),
                client.request(
                    method,
                    origin.rstrip("/") + route,
                    headers={
                        **auth,
                        "Accept-Encoding": "identity",
                        "Accept-Docling-Document-Version": "1.10.0",
                    },
                    data=form,
                    expect100=gateway_submission,
                    allow_redirects=False,
                ) as response,
            ):
                if not 200 <= response.status < 300:
                    raise _http_rejection(
                        response,
                        gateway_submission=gateway_submission,
                    )
                if response.headers.getall("content-encoding", ["identity"]) != ["identity"]:
                    raise DocumentError(diagnostic="http_encoding_rejected")
                content = bytearray()
                async for chunk in response.content.iter_chunked(65_536):
                    if len(content) + len(chunk) > limit:
                        raise DocumentError(diagnostic="http_response_limit", response_limit=limit)
                    content.extend(chunk)
                return strict_json_loads(content.decode("utf-8"))
        except TimeoutError:
            raise DocumentError(504, diagnostic="http_timeout") from None
        except aiohttp.ClientError:
            raise DocumentError(reason="extraction_unavailable", diagnostic="http_failed") from None
        except ValueError:
            raise DocumentError(diagnostic="http_json_invalid") from None

    def _form(self, upload: Upload) -> aiohttp.FormData:
        source_format = "md" if upload.format == "txt" else upload.format
        extension = "png" if source_format == "img" else source_format
        mime = "image/png" if source_format == "img" else _MIMES[source_format]
        form = aiohttp.FormData()
        for name, value in self._options(source_format).items():
            form.add_field(name, value)
        form.add_field("files", upload.data, filename=f"upload.{extension}", content_type=mime)
        return form

    def _options(self, source_format: str) -> dict[str, str]:
        options = {
            "target_type": "inbody",
            "to_formats": "json",
            "image_export_mode": "placeholder",
            "include_images": "false",
            "include_page_images": "false",
            "abort_on_error": "true",
            "document_timeout": str(self.settings.document_timeout),
            "do_code_enrichment": "false",
            "do_formula_enrichment": "false",
            "do_chart_extraction": "false",
            "do_picture_classification": "false",
            "do_picture_description": "false",
            "do_pdf_heading_hierarchy": "false",
        }
        backend = {"img": "image", "htm": "html", "adoc": "asciidoc", "xlsm": "xlsx"}.get(
            source_format, source_format
        )
        if backend in {
            "pdf",
            "image",
            "docx",
            "xlsx",
            "pptx",
            "md",
            "csv",
            "html",
            "asciidoc",
            "vtt",
        }:
            options["from_formats"] = backend
        # Other native backends use service detection from the preserved extension.
        # Their extension names are not necessarily Serve InputFormat enum values.
        # The trusted service owns model placement, pinned options and credentials.
        options.update(
            pipeline="standard",
            layout_preset="default",
            ocr_preset="default",
            table_structure_preset="default",
            do_ocr="true",
            do_table_structure="true",
        )
        return options


def _task_status(value: object, expected_id: str | None = None) -> tuple[str, str]:
    if not isinstance(value, dict):
        raise DocumentError(diagnostic="task_envelope_invalid")
    task_id, status = value.get("task_id"), value.get("task_status")
    if (
        not isinstance(task_id, str)
        or not _TASK_ID.fullmatch(task_id)
        or (expected_id is not None and task_id != expected_id)
        or value.get("task_type") != "convert"
        or not isinstance(status, str)
        or status not in _STATUSES
    ):
        raise DocumentError(diagnostic="task_envelope_invalid")
    return task_id, status
