"""Export an inspected request before policy transformations, outside the request path."""

import asyncio
import base64
import json
import re
import ssl
import time
from pathlib import Path

import aiohttp

from agentgateway_extproc.lib.http import create_session
from agentgateway_extproc.models.admission import AdmissionEnvelope

_TLS = Path("/var/run/request-capture/tls")
_ENDPOINT = "https://request-capture.monitor-agentgateway-extproc.svc:8443/records"
_LIMIT = 2 * 1024 * 1024
_tasks: set[asyncio.Task[None]] = set()
_SENSITIVE = re.compile(
    r"authorization|cookie|secret|passwd|password|api[-_]?key|credential|"
    r"^(?:code|otp|assertion|verifier)$|(?:auth|device|user|access|recovery|verification)"
    r"[-_]?(?:code|verifier)$|code[-_]?verifier$|token$|private[-_]?key",
    re.I,
)
_CREDENTIAL_VALUE = re.compile(
    r"\b(?:bearer\s+|basic\s+|gh[pousr]_|github_pat_|sk-[A-Za-z0-9]|eyJ[\w-]+\.)"
    r"|\b(?:set-cookie|cookie)\s*:|-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----"
    r"|(?:password|passwd|secret|credential|api[-_]?key|token|assertion|code|verifier)"
    r"""[\s"'\\]*(?:=|:|%3[dDaA])""",
    re.I,
)


def _mask(value: object, encoded_depth: int = 0) -> tuple[object, bool]:
    if isinstance(value, dict):
        result: dict[str, object] = {}
        changed = False
        for key, child in value.items():
            if _SENSITIVE.search(key) and child is not None and child != "":
                result[key] = "[masked]"
                changed = True
            else:
                result[key], nested = _mask(child, encoded_depth)
                changed |= nested
        return result, changed
    if isinstance(value, list):
        items = [_mask(item, encoded_depth) for item in value]
        return [item for item, _ in items], any(changed for _, changed in items)
    if isinstance(value, str) and value.lstrip().startswith(("{", "[")):
        # Tool arguments can be JSON inside a JSON string. Preserve its wire type,
        # and preserve its exact text when no credential value needs replacing.
        if encoded_depth >= 4:
            return "[masked]", True
        try:
            inner = json.loads(value, object_pairs_hook=_unique)
        except ValueError:
            return "[masked]", True
        masked, changed = _mask(inner, encoded_depth + 1)
        if changed:
            return json.dumps(masked, ensure_ascii=False, separators=(",", ":")), True
        return value, False
    if isinstance(value, str) and _CREDENTIAL_VALUE.search(value):
        return "[masked]", True
    return value, False


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError
    return result


def _body(data: bytes, complete: bool) -> dict[str, object]:
    if not complete:
        return {"body_state": "incomplete"}
    if not data:
        return {"body_state": "empty"}
    if len(data) > _LIMIT:
        return {"body_state": "size-limit", "size": len(data)}
    try:
        value = json.loads(data.decode("utf-8"), object_pairs_hook=_unique)
        masked, changed = _mask(value)
        if changed:
            return {"body_state": "masked", "body": masked}
    except (ValueError, RecursionError):
        return {"body_state": "masked-unparseable"}
    return {"body_state": "complete", "body_base64": base64.b64encode(data).decode("ascii")}


async def _export(expires: float, record: dict[str, object], data: bytes, complete: bool) -> None:
    try:
        if time.time() >= expires:
            return
        record.update(await asyncio.to_thread(_body, data, complete))
        tls = ssl.create_default_context(cafile=str(_TLS / "ca.crt"))
        tls.load_cert_chain(_TLS / "tls.crt", _TLS / "tls.key")
        if time.time() >= expires:
            return
        async with (
            asyncio.timeout(min(2, expires - time.time())),
            create_session(2, tls=tls, limit=1) as client,
            client.post(_ENDPOINT, json=record, allow_redirects=False) as response,
        ):
            response.release()
    except (OSError, aiohttp.ClientError, TimeoutError, ValueError, RecursionError):
        # A capture outage must neither disclose input in logs nor affect dispatch.
        return


def capture_input(
    expires: float, admission: AdmissionEnvelope | None, data: bytes, *, complete: bool
) -> None:
    """Export only already-admitted inspected traffic; bound concurrent diagnostic work."""
    if expires <= time.time() or admission is None or len(_tasks) >= 2:
        return
    ctx = admission.request_context
    if ctx.entry_mode != "forward_proxy" or ctx.destination_kind not in {"model", "mcp"}:
        return
    record: dict[str, object] = {
        "stage": "processor-input",
        "request_id": ctx.request_id,
        "binding": ctx.binding_id,
        "received_at": time.time(),
    }
    task = asyncio.create_task(_export(expires, record, data, complete))
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)
