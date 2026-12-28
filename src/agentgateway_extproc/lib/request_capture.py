"""Bounded, scope-checked diagnostics. Only complete redacted records leave the process."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import re
import ssl
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any, Literal

import aiohttp
from pydantic import Field

from agentgateway_extproc.config.settings import Settings
from agentgateway_extproc.lib.http import create_session
from agentgateway_extproc.lib.json_limits import strict_json_loads
from agentgateway_extproc.lib.pipeline.sse import SseDecoder
from agentgateway_extproc.models.admission import AdmissionEnvelope, AdmissionModel

_TLS = Path("/var/run/request-capture/tls")
_ENDPOINT = "https://request-capture.monitor-agentgateway-extproc.svc:8443"
_LIMIT = 2 * 1024 * 1024
_SCOPE = Path("/var/run/request-capture/scope/scope.json")
_ID = re.compile(
    r"(?:^|[_-])(?:ids?|uuid|handle|identifier|fingerprint)$|[a-z](?:Id|ID|Identifier)$",
    re.ASCII,
)
_OMIT = re.compile(
    r"^(?:attachments?|image(?:_url)?|audio|file(?:_data)?|headers|data_url|base64|inline_?data|"
    r"obfuscation|encrypted_content|reasoning_opaque|prompt_cache_key|session|user|traceparent|tracestate)$",
    re.I,
)
_SENSITIVE = re.compile(
    r"authorization|cookie|secret|passwd|password|api[-_]?key|credential|signature|proof|"
    r"^(?:sig|code|otp|assertion|verifier)$|recovery[-_ ]?phrase|"
    r"(?:auth|device|user|access|recovery|verification)"
    r"[-_]?(?:code|verifier)$|code[-_]?verifier$|token$|private[-_]?key",
    re.I,
)
# The previous fragment may end in a word character even for an unrelated message.
_CREDENTIAL_VALUE = re.compile(
    r"(?:bearer\s+|basic\s+|gh[pousr]_|github_pat_|sk-[A-Za-z0-9]|eyJ[\w-])"
    r"|(?:set-cookie|cookie)\s*:|-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----"
    r"|//[^/\s?#@]*@"
    r"|(?:authorization(?:[-_]neurwerk)?|password|passwd|secret|credential|api[-_]?key|"
    r"token|assertion|code|verifier|"
    r"tid|sig(?:nature)?|proof|request[-_]?id|recovery[-_ ]?phrase)"
    r"""[\s"'\\]*(?:=|:|%3[dDaA])""",
    re.I,
)
_OPAQUE = re.compile(
    r"\b(?:resp_|msg_|call_|chatcmpl-|toolu_)[A-Za-z0-9._~-]+"
    r"|\b[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\b"
)


def _reference(key: bytes, value: str) -> str:
    return "<ref:" + hmac.digest(key, value.encode(), "sha256").hex()[:24] + ">"


class _CheckedArgument(str):
    """One exact fragment of a tool argument object checked as a whole."""


def _field(name: str, key: bytes) -> str:
    # Usage attribution may be keyed by message IDs. Keep the same references as events.
    if name != "call_id" and _OPAQUE.fullmatch(name):
        return _reference(key, name)
    if _CREDENTIAL_VALUE.search(name) or (name != "call_id" and _OPAQUE.search(name)):
        raise ValueError
    return name


def _mask(value: object, key: bytes, encoded_depth: int = 0) -> object:
    if isinstance(value, dict):
        result: dict[str, object] = {}
        for name, child in value.items():
            field = _field(name, key)
            if field in result:
                raise ValueError
            if (
                _SENSITIVE.search(name)
                or _OMIT.fullmatch(name)
                or (name == "data" and isinstance(child, str))
                or (name == "url" and value.get("type") == "url")
            ):
                result[field] = "[masked]"
            elif _ID.search(name) and child is not None:
                result[field] = _reference(key, child) if isinstance(child, str) else "[masked]"
            else:
                result[field] = _mask(child, key, encoded_depth)
        return result
    if isinstance(value, list):
        return [_mask(item, key, encoded_depth) for item in value]
    if isinstance(value, _CheckedArgument):
        return value
    return _mask_string(value, key, encoded_depth) if isinstance(value, str) else value


def _mask_string(value: str, key: bytes, encoded_depth: int) -> str:
    if value.lstrip().lower().startswith("data:") or len(value) > 65536:
        return "[masked]"
    if value.lstrip().startswith(("{", "[")):
        # Tool arguments can be JSON inside a JSON string. Preserve its wire type,
        # and preserve its exact text when no credential value needs replacing.
        if encoded_depth >= 4:
            return "[masked]"
        try:
            inner = strict_json_loads(value)
        except ValueError:
            return "[masked]"
        masked = _mask(inner, key, encoded_depth + 1)
        return (
            json.dumps(masked, ensure_ascii=False, separators=(",", ":"))
            if masked != inner
            else value
        )
    if _CREDENTIAL_VALUE.search(value):
        return "[masked]"
    return _OPAQUE.sub(lambda match: _reference(key, match[0]), value)


def _body(data: bytes, complete: bool, key: bytes) -> dict[str, object]:
    if not complete:
        return {"body_state": "incomplete"}
    if len(data) > _LIMIT:
        return {"body_state": "size-limit"}
    try:
        value = strict_json_loads(data)
        if isinstance(value, dict):
            groups: _Groups = {}
            _fragments(value, groups)
            _check_fragments(groups)
            return {"body_state": "masked", "body": _mask(value, key)}
    except (ValueError, RecursionError):
        return {"body_state": "gap"}
    return {"body_state": "gap"}


class _Scope(AdmissionModel):
    principal_id: str = Field(pattern=r"^[^\s\p{C}]+$", max_length=256, repr=False)
    binding: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,62}$")
    session: str = Field(pattern=r"^[0-9a-f]{32}$")
    nonce: str = Field(pattern=r"^[0-9a-f]{64}$", repr=False)
    expires: int
    exchange: bool
    connect: bool


type _Stage = Literal["transformed", "provider", "client"]
type _Part = tuple[int, _Stage, bytes]
type _Groups = dict[tuple[str, ...], list[str]]
type _Arguments = dict[tuple[str, ...], list[tuple[dict[str, Any], str]]]


def _fragments(
    value: object,
    groups: _Groups,
    lane: tuple[str, ...] = (),
    arguments: _Arguments | None = None,
) -> None:
    """Check both adjacent text and interleaved choices, content blocks and tool calls."""
    if isinstance(value, dict):
        lane += tuple(
            f"{k}:{value[k]}"
            for k in ("index", "output_index", "content_index", "item_id")
            if type(value.get(k)) in (int, str)
        )
        for name, child in value.items():
            if (
                arguments is not None
                and isinstance(child, str)
                and (
                    name == "partial_json"
                    or (name == "arguments" and "delta" in lane)
                    or (
                        name == "delta"
                        and value.get("type") == "response.function_call_arguments.delta"
                    )
                )
            ):
                arguments.setdefault((name, *lane), []).append((value, name))
            elif isinstance(child, str) and name in {
                "delta",
                "text",
                "content",
                "input",
                "output",
                "message",
                "arguments",
                "partial_json",
                "thinking",
                "reasoning",
                "reasoning_content",
                "reasoning_text",
                "summary",
                "refusal",
            }:
                groups.setdefault((), []).append(child)
                groups.setdefault((name, *lane), []).append(child)
            else:
                _fragments(child, groups, (*lane, "delta") if name == "delta" else lane, arguments)
    elif isinstance(value, list):
        for item in value:
            _fragments(item, groups, lane, arguments)


def _check_arguments(arguments: _Arguments, key: bytes) -> None:
    """Decode escaped keys across interleaved calls before retaining any fragment."""
    for parts in arguments.values():
        joined = "".join(obj[name] for obj, name in parts)
        decoded = strict_json_loads(joined)
        if not isinstance(decoded, dict) or _mask(decoded, key, 1) != decoded:
            raise ValueError
        for obj, name in parts:
            obj[name] = _CheckedArgument(obj[name])


def _check_fragments(groups: _Groups) -> None:
    for fragments in groups.values():
        if len(fragments) < 2:
            continue
        joined = "".join(fragments)
        if _OPAQUE.search(joined) or (
            _CREDENTIAL_VALUE.search(joined)
            and not all(_CREDENTIAL_VALUE.search(part) for part in fragments)
        ):
            raise ValueError


def _frames(decoder: SseDecoder, data: bytes, *, final: bool) -> list[tuple[str, str]]:
    frames = []
    for event in decoder.feed(data.decode(), final=final):
        if not any(name for name, _ in event.lines):
            continue  # Comment-only keepalive.
        # Never turn rejected framing into an apparently valid provider event.
        if (
            not event.data
            or any(name not in {"event", "data"} for name, _ in event.lines)
            or sum(name == "event" for name, _ in event.lines) > 1
        ):
            raise ValueError
        frames.append((event.event, event.data))
    return frames


def _events(parts: list[_Part], transport: str, key: bytes) -> list[dict[str, object]]:
    decoders = {"provider": SseDecoder(), "client": SseDecoder()}
    groups: dict[str, _Groups] = {}
    arguments: dict[str, _Arguments] = {"provider": {}, "client": {}}
    events: list[dict[str, object]] = []
    last = {stage: sequence for sequence, stage, _ in parts}
    for sequence, stage, data in parts:
        if transport == "sse" and stage in decoders:
            frames = _frames(decoders[stage], data, final=sequence == last[stage])
        else:
            frames = [("", data.decode())]
        for index, (name, text) in enumerate(frames):
            if len(events) >= 4096 or (
                name
                and (
                    not re.fullmatch(r"[a-z0-9._-]{1,96}", name)
                    or _OPAQUE.search(name)
                    or _CREDENTIAL_VALUE.search(name)
                )
            ):
                raise ValueError
            obj = text if text == "[DONE]" else strict_json_loads(text)
            if not isinstance(obj, dict) and text != "[DONE]":
                raise ValueError
            _fragments(
                obj,
                groups.setdefault(stage, {}),
                arguments=arguments.get(stage) if transport != "http" else None,
            )
            events.append(
                {
                    "sequence": sequence,
                    "index": index,
                    "stage": stage,
                    "event": name,
                    "data": obj,
                }
            )
    for fields in groups.values():
        _check_fragments(fields)
    for calls in arguments.values():
        _check_arguments(calls, key)
    for event in events:
        if event["data"] != "[DONE]":
            event["data"] = _mask(event["data"], key)
    return events


class Exchange:
    """Reserve one bounded record per operation, including events held by validation."""

    def __init__(self, session: _Session, data: bytes, *, complete: bool, websocket: bool) -> None:
        """Admission and the producer lease were checked before retaining any bytes."""
        self.session = session
        self.data = data if len(data) <= _LIMIT else b""
        self.size = len(data)
        self.complete = complete
        self.parts: list[_Part] = []
        self.transport = "websocket" if websocket else "http"
        self.started = time.time()
        self.sequence = session.issued
        self.closed = False
        self.lease_id = session.lease_id

    def discard(self) -> None:
        """Immediately release retained content when the lease or record is incomplete."""
        self.data = b""
        self.parts.clear()
        self.complete = False

    def add(self, stage: _Stage, data: bytes, *, sse: bool = False) -> None:
        """Sequence before export; never wait for the capture receiver in the data path."""
        if self.closed or not self.session.scope.exchange or not data:
            return
        if sse:
            self.transport = "sse"
        self.size += len(data)
        if self.size > _LIMIT or len(self.parts) >= 4096 or not self.session.live():
            self.discard()
        elif self.complete:
            self.parts.append((len(self.parts) + 1, stage, data))

    def record(self, outcome: str) -> bytes:
        """Redact one operation as a unit so split values cannot escape in earlier records."""
        scope = self.session.scope
        key = bytes.fromhex(scope.nonce)
        base = {
            "stage": "processor-input",
            "producer": self.session.replica,
            "sequence": self.sequence,
            "binding": scope.binding,
            "transport": self.transport,
            "received_at": self.started,
            "outcome": outcome,
        }
        record: dict[str, object] = {**base, "body_state": "size-limit"}
        if self.size <= _LIMIT:
            record.update(_body(self.data, self.complete, key))
        try:
            if scope.exchange and record["body_state"] == "masked":
                record["events"] = _events(self.parts, self.transport, key)
            wire = json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode()
            if len(wire) <= 4 * 1024 * 1024:
                return wire
        except (ValueError, RecursionError):
            pass
        return json.dumps({**base, "body_state": "gap"}).encode()

    def finish(self, *, completed: bool) -> None:
        """Hand off once, including interrupted requests and withheld provider output."""
        if self.closed:
            return
        self.closed = True
        session = self.session
        session.collecting.discard(self)
        if not session.live() or session.lease_id != self.lease_id or not self.lease_id:
            self.discard()
            return
        outcome = "processed" if completed else "withheld-or-interrupted"
        if not session.scope.exchange:
            outcome = "input-only"
        task = asyncio.create_task(session.export(self, outcome))
        session.tasks.add(task)
        task.add_done_callback(session.tasks.discard)


class _Session:
    def __init__(self, scope: _Scope, client: aiohttp.ClientSession) -> None:
        self.scope = scope
        self.client = client
        self.tasks: set[asyncio.Task[None]] = set()
        self.collecting: set[Exchange] = set()
        self.issued = 0
        self.interruptions = 0
        self.replica = -1
        self.lease = 0.0
        self.lease_id = ""

    def live(self) -> bool:
        return (
            bool(self.lease_id)
            and time.monotonic() < self.lease
            and time.time() < self.scope.expires
        )

    def revoke(self, *, interrupted: bool = False) -> None:
        if self.lease_id:
            if interrupted:
                self.interruptions += 1
            self.lease = 0
            self.lease_id = ""
            for exchange in self.collecting:
                exchange.discard()
                exchange.closed = True
            self.collecting.clear()
            for task in self.tasks:
                task.cancel()

    async def verify(self) -> None:
        """The receiver checks both replica UIDs and both scope fingerprints before 204."""
        while time.time() < self.scope.expires:
            if not self.live():
                self.revoke(interrupted=True)
            started = time.monotonic()
            try:
                async with (
                    asyncio.timeout(2),
                    self.client.head(
                        f"{_ENDPOINT}/sessions/{self.scope.expires}",
                        headers={
                            "X-Capture-Sequence": str(self.issued),
                            "X-Capture-Interruptions": str(self.interruptions),
                        },
                        allow_redirects=False,
                    ) as reply,
                ):
                    slot = reply.headers.get("X-Capture-Replica")
                    lease_id = reply.headers.get("X-Capture-Lease", "")
                    if (
                        reply.status == 204
                        and slot in ("0", "1")
                        and re.fullmatch("[a-f0-9]{32}", lease_id)
                    ):
                        if self.lease_id != lease_id or not self.live():
                            self.revoke(interrupted=self.lease_id == lease_id)
                        self.replica = int(slot)
                        self.lease_id = lease_id
                        self.lease = started + 3
                    else:
                        self.revoke(interrupted=True)
            except (OSError, aiohttp.ClientError, TimeoutError):
                self.revoke(interrupted=True)
            await asyncio.sleep(1)
        self.revoke()

    async def export(self, exchange: Exchange, outcome: str) -> None:
        try:
            wire = await asyncio.to_thread(exchange.record, outcome)
            if not self.live() or exchange.lease_id != self.lease_id:
                return
            async with (
                asyncio.timeout(
                    min(2, self.scope.expires - time.time(), self.lease - time.monotonic())
                ),
                self.client.post(
                    _ENDPOINT + "/records",
                    data=wire,
                    headers={
                        "Content-Type": "application/json",
                        "X-Capture-Lease": exchange.lease_id,
                    },
                    allow_redirects=False,
                ) as response,
            ):
                response.release()
        except (OSError, aiohttp.ClientError, TimeoutError, ValueError, RecursionError):
            # Missing sequence numbers are reported by the receiver, never retried.
            return
        finally:
            exchange.discard()


_active: dict[str, _Session] = {}


def _read_scope(settings: Settings) -> tuple[_Scope, str]:
    raw = _SCOPE.read_bytes()
    scope = _Scope.model_validate(strict_json_loads(raw))
    if (
        settings.request_capture_id != scope.session
        or settings.request_capture_v2_expires != scope.expires
        or not re.fullmatch(r"[a-f0-9-]{36}", settings.request_capture_pod)
        or not 0 < scope.expires - time.time() <= 3600
    ):
        raise ValueError
    return scope, hashlib.sha256(raw).hexdigest()


@asynccontextmanager
async def capture_session(settings: Settings) -> AsyncIterator[None]:
    """Fail closed for diagnostics without preventing ordinary processing."""
    try:
        scope, fingerprint = _read_scope(settings)
        tls = ssl.create_default_context(cafile=str(_TLS / "ca.crt"))
        tls.load_cert_chain(_TLS / "tls.crt", _TLS / "tls.key")
    except (OSError, ValueError, RecursionError):
        yield
        return
    headers = {
        "X-Capture-Session": fingerprint,
        "X-Capture-Producer": settings.request_capture_pod,
    }
    async with create_session(2, limit=3, tls=tls, headers=headers) as client:
        session = _Session(scope, client)
        _active[scope.session] = session
        verifier = asyncio.create_task(session.verify())
        try:
            yield
        finally:
            _active.pop(scope.session, None)
            session.revoke()
            verifier.cancel()
            with suppress(asyncio.CancelledError):
                await verifier
            await asyncio.gather(*session.tasks, return_exceptions=True)


def capture_input(
    session_id: str,
    admission: AdmissionEnvelope | None,
    data: bytes,
    *,
    complete: bool,
    websocket: bool = False,
) -> Exchange | None:
    """Match verified admission before taking a slot or making any diagnostic copy."""
    session = _active.get(session_id)
    if session is None or not session.live() or admission is None:
        return None
    ctx = admission.request_context
    if (
        ctx.entry_mode != "forward_proxy"
        or ctx.destination_kind not in {"model", "mcp"}
        or ctx.principal_id != session.scope.principal_id
        or ctx.binding_id != session.scope.binding
    ):
        return None
    session.issued += 1
    if len(session.collecting) + len(session.tasks) >= 2 or session.issued > 100_000:
        return None
    exchange = Exchange(session, data, complete=complete, websocket=websocket)
    session.collecting.add(exchange)
    if not session.scope.exchange:
        exchange.finish(completed=True)
        return None
    return exchange
