"""Semantic response reversal and notice injection for ext_proc streams."""

# ruff: noqa: ANN401, C901, TRY003

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

from neurwerk_request_segments import extract_request, parse_request
from neurwerk_request_segments.reasoning import CHAT_REASONING_FIELDS

from agentgateway_extproc.gen import ext_proc_pb2
from agentgateway_extproc.lib.json_limits import strict_json_loads
from agentgateway_extproc.lib.masking.reversal import PlaceholderStreamRewriter
from agentgateway_extproc.lib.notice.inject import WARNING_STATUS, render_notice
from agentgateway_extproc.lib.notice.report import face_status_visible, render_report, row_visible
from agentgateway_extproc.lib.pipeline.copilot_suggestions import is_nes_route
from agentgateway_extproc.lib.pipeline.copilot_tools import MAX_ARGUMENT_CHARS
from agentgateway_extproc.lib.pipeline.function_tools import restored_input
from agentgateway_extproc.lib.pipeline.guard import (
    GUARD_INSTRUCTION,
    GuardStreamStripper,
    strip_guard_instruction,
)
from agentgateway_extproc.lib.pipeline.mcp import (
    McpSseResponseProcessor,
    process_mcp_json_response,
)
from agentgateway_extproc.lib.pipeline.openai_response import (
    OpenAIStreamValidator,
    validate_json_response,
)
from agentgateway_extproc.lib.pipeline.ovh_chat import is_ovh_deepseek
from agentgateway_extproc.lib.pipeline.reasoning import response_receipts
from agentgateway_extproc.lib.pipeline.sse import SseDecoder, SseEvent
from agentgateway_extproc.metrics import invalid_placeholder_total
from agentgateway_extproc.models.admission import COPILOT_SUBSCRIPTION
from agentgateway_extproc.models.destination import ModelDestinationPolicy
from agentgateway_extproc.models.exceptions import InvalidReversalError
from agentgateway_extproc.models.types import RESERVED_PLACEHOLDER_PREFIX_RE

if TYPE_CHECKING:
    from agentgateway_extproc.lib.pipeline.function_tools import FunctionTools
    from agentgateway_extproc.lib.pipeline.stream_handler import StreamHandler
    from agentgateway_extproc.models.openai_response import ResponsesProfile

_RESPONSES_ITEM_DONE = {
    "response.output_text.done",
    "response.content_part.done",
    "response.output_item.done",
    "response.function_call_arguments.done",
    "response.refusal.done",
}
_RESPONSES_TERMINALS = {
    "response.completed",
    "response.failed",
    "response.incomplete",
    "error",
}


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _local_chat_dispatch(handler: StreamHandler) -> bool:
    """Select timestamp compatibility from the actual trusted local Chat target."""
    admission = handler.admission
    context = handler.request_context
    if (
        handler.response_api_kind != "chat"
        or admission is None
        or context is None
        or context.target_credential_mode != "none"
    ):
        return False
    if context.dispatch_destination_id == context.destination_id:
        policy = admission.destination_policy
        model = admission.model_bindings.get(context.destination_id)
        return (
            context.dispatch_binding_id == admission.request_context.binding_id
            and isinstance(policy, ModelDestinationPolicy)
            and policy.local_models.get(context.destination_id, False)
            and model is not None
            and model.normalize_stream_created
        )
    target = admission.reroute_targets.get(context.dispatch_destination_id)
    return (
        target is not None
        and context.dispatch_binding_id == target.binding_id
        and target.normalize_stream_created
    )


def _record(
    handler: StreamHandler,
    hits: dict[str, int],
    misses: int,
    *,
    report_target: bool = False,
    allow_invalid: bool = False,
) -> None:
    if report_target:
        for entity_type, count in hits.items():
            handler.restored_counts[entity_type] = (
                handler.restored_counts.get(entity_type, 0) + count
            )
    handler.reversal_misses += misses
    if misses:
        if allow_invalid:
            invalid_placeholder_total.inc(misses)
            return
        raise InvalidReversalError("response contained an unknown placeholder")


def _reverse_complete(
    handler: StreamHandler,
    value: str,
    *,
    report_target: bool = False,
    allow_invalid: bool = False,
) -> str:
    """Reverse placeholders in one complete semantic string."""
    guarded = strip_guard_instruction(value) if handler.guard_injected else value
    if not handler.restore_placeholders:
        return guarded
    rewriter = PlaceholderStreamRewriter(
        handler.reversal_map,
        mark_invalid=allow_invalid,
        entity_prefixes=handler.reversal_entity_prefixes or None,
    )
    result, hits, misses = rewriter.feed(guarded, final=True)
    _record(
        handler,
        hits,
        misses,
        report_target=report_target,
        allow_invalid=allow_invalid,
    )
    return result


def _reverse_json_values(
    handler: StreamHandler,
    value: Any,
    *,
    protocol_fields: bool = True,
    path: tuple[str | int, ...] = (),
) -> Any:
    """Reverse complete JSON string values, never keys or protocol structure."""
    if isinstance(value, str):
        if not protocol_fields:
            return _reverse_complete(handler, value)
        if RESERVED_PLACEHOLDER_PREFIX_RE.search(value):
            raise InvalidReversalError("response protocol field contains a placeholder")
        return value
    if isinstance(value, list):
        return [
            _reverse_json_values(
                handler,
                item,
                protocol_fields=protocol_fields,
                path=(*path, index),
            )
            for index, item in enumerate(value)
        ]
    if isinstance(value, dict):
        if any(RESERVED_PLACEHOLDER_PREFIX_RE.search(key) for key in value):
            raise InvalidReversalError("response contains a placeholder-shaped JSON key")
        reflections = _reverse_response_reflections(handler, value, path) if protocol_fields else {}
        transformed: dict[str, Any] = {}
        for key, item in value.items():
            if protocol_fields and _reasoning_field(handler.response_api_kind, value, key, path):
                # Never rewrite signed or encrypted state here. Editable Responses
                # reasoning is handled before this protocol traversal.
                transformed[key] = item
            elif key in reflections:
                transformed[key] = reflections[key]
            elif (
                protocol_fields
                and handler.admission is not None
                and key == "refusal"
                and isinstance(item, str)
                and (
                    value.get("type") in {"refusal", "response.refusal.done"}
                    or (
                        handler.response_api_kind == "chat"
                        and path
                        and path[-1] in {"message", "delta"}
                    )
                )
            ):
                transformed[key] = _reverse_complete(handler, item)
            elif (
                protocol_fields
                and isinstance(item, str)
                and _is_nested_json_field(handler, value, key, path)
            ):
                transformed[key] = _reverse_nested_json(handler, item)
            else:
                transformed[key] = _reverse_json_values(
                    handler,
                    item,
                    protocol_fields=protocol_fields,
                    path=(*path, key),
                )
        return transformed
    return value


def _reasoning_field(
    kind: str, value: dict[str, Any], key: str, path: tuple[str | int, ...]
) -> bool:
    if kind == "chat":
        return (
            len(path) == 3
            and path[0] == "choices"
            and isinstance(path[1], int)
            and path[2] in {"message", "delta"}
            and key in CHAT_REASONING_FIELDS
        )
    if kind != "responses":
        return False
    if value.get("type") == "reasoning":
        return key in {"summary", "content", "encrypted_content"} and (
            path == ("item",)
            or (len(path) == 2 and path[0] == "output")
            or (len(path) == 3 and path[:2] == ("response", "output"))
        )
    return (
        not path
        and str(value.get("type", "")).startswith(
            ("response.reasoning_summary_", "response.reasoning_text.")
        )
        and key in {"part", "delta", "text"}
    )


def _reverse_response_reflections(
    handler: StreamHandler, value: dict[str, Any], path: tuple[str | int, ...]
) -> dict[str, Any]:
    """Restore qualified reflected text through the same extractor as request masking."""
    if (
        handler.admission is None
        or handler.response_api_kind != "responses"
        or path not in {(), ("response",)}
        or value.get("object") != "response"
    ):
        return {}
    fields = {key: value[key] for key in ("instructions", "tools", "text") if key in value}
    if not fields:
        return {}
    # A reflection-only local view reuses the canonical schema traversal and rebuild.
    # Its empty input is not provider traffic or a new Engine analysis request.
    projection = dict(fields)
    if isinstance(fields.get("tools"), list):
        projection["tools"] = [
            {key: item for key, item in tool.items() if key != "output_schema"}
            for tool in fields["tools"]
        ]
    extracted = extract_request(
        parse_request({"model": value["model"], "input": "", **projection}, kind="responses")
    )
    # Canonical control_shape removes only eligible text leaves, retaining schema
    # keys, enums, refs, identifiers and uninspected extensions for this strict check.
    if RESERVED_PLACEHOLDER_PREFIX_RE.search(_json_dumps(extracted.control_shape())):
        raise InvalidReversalError("reflected protocol field contains a placeholder")
    restored = extracted.rebuild(
        [
            segment.model_copy(update={"text": _reverse_complete(handler, segment.text)})
            for segment in extracted.segments
        ]
    ).model_dump(mode="json", by_alias=True, exclude_unset=True)
    if isinstance(fields.get("tools"), list):
        restored["tools"] = [
            original | tool
            for original, tool in zip(fields["tools"], restored["tools"], strict=True)
        ]
    return {key: restored[key] for key in fields}


def _is_nested_json_field(
    handler: StreamHandler,
    container: dict[str, Any],
    key: str,
    path: tuple[str | int, ...],
) -> bool:
    if key == "arguments" and _is_function_arguments_path(handler, container, path):
        # _restore_calls has already checked and encoded the final semantic object.
        return handler.response_api_kind != "responses" or handler.function_tools is None
    if not handler.response_structured_json or key != "text":
        return False
    return container.get("type") in {"output_text", "response.output_text.done"}


def _is_function_arguments_path(
    handler: StreamHandler,
    container: dict[str, Any],
    path: tuple[str | int, ...],
) -> bool:
    """Recognize only documented Chat and Responses function argument carriers."""
    if handler.response_api_kind == "chat":
        return (
            len(path) == 6
            and path[0] == "choices"
            and isinstance(path[1], int)
            and path[2] in {"message", "delta"}
            and path[3] == "tool_calls"
            and isinstance(path[4], int)
            and path[5] == "function"
        )
    if handler.response_api_kind != "responses":
        return False
    if not path and container.get("type") == "response.function_call_arguments.done":
        return True
    if container.get("type") != "function_call":
        return False
    return (
        (len(path) == 2 and path[0] == "output" and isinstance(path[1], int))
        or path == ("item",)
        or (len(path) == 3 and path[0:2] == ("response", "output") and isinstance(path[2], int))
    )


def _reverse_nested_json(handler: StreamHandler, value: str) -> str:
    """Reverse semantic values in a complete JSON-encoded protocol string."""
    if not handler.restore_placeholders:
        return value
    guarded = strip_guard_instruction(value) if handler.guard_injected else value
    if guarded == value and not RESERVED_PLACEHOLDER_PREFIX_RE.search(value):
        return value
    try:
        parsed = strict_json_loads(guarded)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise InvalidReversalError("response contains invalid nested JSON") from exc
    return _json_dumps(_reverse_json_values(handler, parsed, protocol_fields=False))


def _reverse_structured_chat_content(handler: StreamHandler, payload: Any) -> None:
    if not handler.response_structured_json or not isinstance(payload, dict):
        return
    choices = payload.get("choices")
    if not isinstance(choices, list):
        return
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message")
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            message["content"] = _reverse_nested_json(handler, message["content"])


def process_json_response(handler: StreamHandler, text: str) -> str:
    """Transform one complete JSON document and insert one valid notice carrier."""
    payload = strict_json_loads(text)
    _validate_profile_response(handler, payload)
    if handler.response_api_kind == "chat":
        _reverse_structured_chat_content(handler, payload)
    target = _json_notice_target(handler, payload)
    if target is not None:
        container, field = target
        container[field] = _reverse_complete(
            handler,
            container[field],
            report_target=True,
            allow_invalid=not handler.response_structured_json,
        )
    if not handler.response_structured_json:
        _reverse_human_json_text(handler, payload)
    if handler.restore_placeholders:
        payload = _reverse_json_values(handler, payload)
    notice = _render_handler_notice(handler)
    transformed_target = _json_notice_target(handler, payload)
    if handler.incomplete_extractions and (
        not notice or transformed_target is None or _requests_tool_execution(handler, payload)
    ):
        raise InvalidReversalError("incomplete extraction requires a visible response warning")
    if notice and transformed_target is not None and not _requests_tool_execution(handler, payload):
        container, field = transformed_target
        container[field] += notice
    if handler.admission is not None and handler.response_api_kind in {"chat", "responses"}:
        handler.reasoning_digests.update(response_receipts(handler.response_api_kind, payload))
    return _json_dumps(payload)


def _requests_tool_execution(handler: StreamHandler, payload: dict[str, Any]) -> bool:
    """Recognize execution requests in this response, not tools in request history."""
    if handler.response_api_kind == "chat":
        return any(
            choice.get("finish_reason") == "tool_calls"
            or any(
                isinstance(choice.get(field), dict) and bool(choice[field].get("tool_calls"))
                for field in ("message", "delta")
            )
            for choice in payload.get("choices", [])
            if isinstance(choice, dict)
        )
    if handler.response_api_kind == "responses":
        item = payload.get("item")
        response = payload.get("response", payload)
        output = response.get("output", []) if isinstance(response, dict) else []
        return bool(isinstance(item, dict) and item.get("type") == "function_call") or any(
            isinstance(item, dict) and item.get("type") == "function_call" for item in output
        )
    return False


def _validate_profile_response(handler: StreamHandler, payload: Any) -> None:
    """Validate content carriers and completion before restoration."""
    if handler.admission is None or handler.response_api_kind == "mcp":
        return
    validate_json_response(
        handler.response_api_kind, payload, max_tool_calls=handler.max_tool_calls_per_response
    )
    _check_subscription_model(handler, payload["model"])


def _check_subscription_model(handler: StreamHandler, model: str) -> None:
    context = handler.request_context
    if (
        context is not None
        and context.destination_id == COPILOT_SUBSCRIPTION
        and model != context.resolved_model
    ):
        raise InvalidReversalError("unexpected subscription response model")


def _reverse_human_json_text(handler: StreamHandler, payload: Any) -> None:
    """Reverse ordinary assistant text while marking unauthorized model tokens."""
    if not isinstance(payload, dict):
        return
    if handler.response_api_kind == "responses":
        output = payload.get("output")
        if isinstance(output, list):
            for item in output:
                _reverse_output_item_text(handler, item)
        return
    choices = payload.get("choices")
    if not isinstance(choices, list):
        return
    for choice in choices:
        message = choice.get("message") if isinstance(choice, dict) else None
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            message["content"] = _reverse_complete(handler, message["content"], allow_invalid=True)


def _reverse_output_item_text(handler: StreamHandler, item: Any) -> None:
    """Reverse every ordinary output_text part in one Responses message item."""
    if not isinstance(item, dict) or item.get("type") != "message":
        return
    content = item.get("content")
    if not isinstance(content, list):
        return
    for part in content:
        if (
            isinstance(part, dict)
            and part.get("type") == "output_text"
            and isinstance(part.get("text"), str)
        ):
            part["text"] = _reverse_complete(handler, part["text"], allow_invalid=True)


def _json_notice_target(handler: StreamHandler, payload: Any) -> tuple[dict[str, Any], str] | None:
    if (
        not handler.response_notice_allowed
        or not _notice_configured(handler)
        or not isinstance(payload, dict)
        or (
            handler.response_api_kind == "responses"
            and payload.get("status") in {"failed", "incomplete"}
            and not handler.incomplete_extractions
        )
    ):
        return None
    if handler.response_api_kind == "responses":
        return _responses_json_notice_target(payload)
    return _chat_json_notice_target(payload)


def _chat_json_notice_target(payload: dict[str, Any]) -> tuple[dict[str, Any], str] | None:
    choices = payload.get("choices")
    if not isinstance(choices, list):
        return None
    for choice in choices:
        if not isinstance(choice, dict) or choice.get("index") not in (0, None):
            continue
        message = choice.get("message")
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            return message, "content"
    return None


def _responses_json_notice_target(
    payload: dict[str, Any],
) -> tuple[dict[str, Any], str] | None:
    output = payload.get("output")
    if not isinstance(output, list):
        return None
    for item in output:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        content = item.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if (
                isinstance(part, dict)
                and part.get("type") == "output_text"
                and isinstance(part.get("text"), str)
            ):
                return part, "text"
    return None


def _notice_configured(handler: StreamHandler) -> bool:
    return bool(_render_handler_notice(handler))


def _render_handler_notice(handler: StreamHandler) -> str:
    if not handler.response_notice_allowed:
        return ""
    mandatory = (
        ["Warning: document extraction is incomplete. Some document content is missing."]
        if handler.incomplete_extractions
        else []
    )
    if not handler.notice_preferences.notices_enabled:
        return render_notice(mandatory, status=WARNING_STATUS)
    safety_messages = handler.safety_notice_messages
    if safety_messages and _image_notice_visible(handler):
        mandatory.extend(safety_messages)
    messages = handler.notice_messages
    if stats := handler.request_stats:
        preferences = handler.notice_preferences
        # Engine prose describes the whole decision and cannot safely be split into
        # categories. Only include it when every reported category is visible.
        visible = (
            not stats.report.rows and stats.decision == "pass" and preferences.show_no_pii
        ) or (
            bool(stats.report.rows)
            and all(row_visible(row, preferences) for row in stats.report.rows)
            and (stats.decision != "reroute" or preferences.show_reroutes)
        )
        if stats.visual_findings is not None:
            faces = stats.visual_findings.faces
            visible = visible and face_status_visible(faces.scan_status, faces.count, preferences)
        if not visible:
            messages = []
        return render_report(
            stats.report,
            stats.analysis,
            handler.restored_counts,
            decision=stats.decision,
            route_class=stats.route_class,
            visual_findings=stats.visual_findings,
            text_pii_enabled=handler.text_pii_enabled,
            images_forwarded=stats.images_forwarded,
            preferences=preferences,
            messages=tuple(messages),
            warnings=tuple(mandatory),
        )
    return render_notice([*messages, *mandatory], status=WARNING_STATUS)


def _image_notice_visible(handler: StreamHandler) -> bool:
    stats = handler.request_stats
    if stats is None or stats.images_forwarded is not False:
        return False
    preferences = handler.notice_preferences
    if not preferences.show_changes or (
        stats.decision == "reroute" and not preferences.show_reroutes
    ):
        return False
    if stats.visual_findings is not None:
        faces = stats.visual_findings.faces
        if not face_status_visible(faces.scan_status, faces.count, preferences):
            return False
    return all(
        row_visible(row, preferences) for row in stats.report.rows if row.entity_type == "FACE"
    )


class _ResponseStream:
    """Restore validated Chat and Responses events across semantic output channels."""

    def __init__(self, handler: StreamHandler) -> None:
        """Initialize event framing and stream-local output channels."""
        self._handler = handler
        self._responses_profile = _responses_profile(handler)
        self._nes_text = handler.admission is not None and is_nes_route(
            handler.admission.request_context
        )
        self._rewriters: dict[str, PlaceholderStreamRewriter] = {}
        self._guard_strippers: dict[str, GuardStreamStripper] = {}
        self._held: list[SseEvent] = []
        self._terminal_seen = False
        self._chat_metadata: dict[str, Any] = {}
        self._responses_text_coordinates: dict[str, tuple[str, int, int]] = {}
        self._chat_notice_index: int | None = None
        self._chat_tail_held = False
        self._tool_execution_requested = False
        self._responses_coordinates: tuple[str, int, int] | None = None
        self._responses_count_source: str | None = None
        self._responses_tail_held = False
        self._responses_terminal_type: str | None = None
        self._inserted_deltas = 0
        self._profile = (
            OpenAIStreamValidator(
                handler.response_api_kind,
                openrouter=handler.admission.request_context.provider_id == "openrouter",
                ovh_deepseek=is_ovh_deepseek(handler.request_context),
                local_created_drift=_local_chat_dispatch(handler),
                max_tool_calls=handler.max_tool_calls_per_response,
            )
            if handler.admission is not None
            else None
        )

    def _finish_channels(self) -> list[tuple[str, str]]:
        detached: list[tuple[str, str]] = []
        for key, stripper in self._guard_strippers.items():
            if key not in self._rewriters:
                stripper.feed("", final=True)
        for key in list(self._rewriters):
            if tail := self._finish_channel(key):
                detached.append((key, tail))
        return detached

    def _finish_channel(self, key: str) -> str:
        stripper = self._guard_strippers.pop(key, None)
        guarded = stripper.feed("", final=True) if stripper else ""
        rewriter = self._rewriters.pop(key)
        tail, hits, misses = rewriter.feed(guarded, final=True)
        _record(self._handler, hits, misses, allow_invalid=rewriter.marks_invalid)
        if tail and not rewriter.marks_invalid:
            raise InvalidReversalError("response ended with detached placeholder output")
        return tail

    def _reject_event_metadata(self, event: SseEvent) -> None:
        if not self._handler.restore_placeholders:
            return
        for name, value in event.lines:
            if name != "data" and (
                RESERVED_PLACEHOLDER_PREFIX_RE.search(name)
                or RESERVED_PLACEHOLDER_PREFIX_RE.search(value)
            ):
                raise InvalidReversalError("SSE metadata contains an unauthorized placeholder")

    def _validate_event(self, event: SseEvent) -> dict[str, Any] | None:
        if not event.data:
            return None
        if event.data == "[DONE]":
            if self._profile is not None:
                self._profile.done(event)
            return None
        try:
            payload = strict_json_loads(event.data)
        except (ValueError, json.JSONDecodeError):
            raise InvalidReversalError("profile SSE data must be JSON") from None
        if self._profile is not None:
            business = self._responses_profile == "copilot_business"
            if business and isinstance(payload, dict):
                _discard_business_settings(payload)
            self._profile.accept(event, payload, profile=self._responses_profile)
            if business and self._profile.terminal:
                _response_usage(payload["response"].get("usage"), check_totals=True)
            if self._profile.identity is not None:
                _check_subscription_model(self._handler, self._profile.identity[1])
            if (
                self._profile.local_created_drift
                and self._profile.identity is not None
                and isinstance(payload, dict)
            ):
                # Configured local runtimes may timestamp each chunk independently.
                payload["created"] = self._profile.identity[2]
        if not isinstance(payload, dict):
            raise InvalidReversalError("SSE event data must be a JSON object")
        return payload

    def _transform_event(self, event: SseEvent, payload: dict[str, Any]) -> list[str]:
        if self._responses_profile == "copilot_business":
            self._restore_response_reasoning(payload)
        tail = self._transform_payload(payload)
        before_finish = (
            self._finish_nes_text(payload)
            if self._nes_text and not self._tool_execution_requested
            else []
        )
        if tail is not None:
            frame = SseEvent(lines=[("event", tail["type"]), ("data", _json_dumps(tail))])
            if self._responses_tail_held:
                self._held.append(frame)
            else:
                before_finish.append(frame.render())
        event.replace_data(_json_dumps(payload))
        return before_finish

    def _restore_response_reasoning(self, payload: dict[str, Any]) -> None:
        response = payload.get("response")
        if response is not None:
            for item in response["output"]:
                self._restore_reasoning_item(item)
        if "item" in payload:
            self._restore_reasoning_item(payload["item"])
        event_type = payload["type"]
        if event_type.startswith(("response.reasoning_summary_text.", "response.reasoning_text.")):
            if event_type.endswith(".delta"):
                index = payload.get("summary_index", payload.get("content_index"))
                key = f"{event_type}:{payload['output_index']}:{index}"
                self._transform_stream_string(payload, "delta", key)
            else:
                payload["text"] = _reverse_complete(self._handler, payload["text"])
        elif event_type == "response.reasoning_summary_part.done":
            part = payload["part"]
            part["text"] = _reverse_complete(self._handler, part["text"])

    def _restore_reasoning_item(self, item: dict[str, Any]) -> None:
        # Responses replay fingerprints cover only encrypted_content.
        if item["type"] == "reasoning":
            for field in ("summary", "content"):
                for part in item.get(field) or []:
                    part["text"] = _reverse_complete(self._handler, part["text"])

    def _restore_calls(self, tools: FunctionTools, pending: list[dict[str, Any]]) -> None:
        """Restore each validated JSON object once, including escaped and split aliases."""
        output = pending[-1]["response"]["output"]
        arguments: dict[int, str] = {}
        # The validator matched each snapshot to its fragments. Walk backwards so
        # only the last delta per call carries the complete restored arguments.
        for event in reversed(pending):
            kind = event["type"]
            if kind == "response.output_item.done" and event["item"]["type"] == "function_call":
                item = event["item"]
                if len(item["arguments"]) > MAX_ARGUMENT_CHARS:
                    raise InvalidReversalError("invalid function arguments")
                schema = tools.response(item["call_id"], item["name"])
                try:
                    value = strict_json_loads(item["arguments"], canonical_numbers=True)
                except ValueError:
                    raise InvalidReversalError("invalid function arguments") from None
                encoded = restored_input(self._handler, schema, value)
                if GUARD_INSTRUCTION in encoded or RESERVED_PLACEHOLDER_PREFIX_RE.search(encoded):
                    raise InvalidReversalError("unsafe restored arguments")
                index = event["output_index"]
                arguments[index] = item["arguments"] = encoded
                if output:
                    output[index]["arguments"] = encoded
            elif kind == "response.function_call_arguments.done":
                event["arguments"] = arguments[event["output_index"]]
            elif kind == "response.function_call_arguments.delta":
                event["delta"] = arguments.pop(event["output_index"], "")

    def _transform_payload(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        self._tool_execution_requested |= _requests_tool_execution(self._handler, payload)
        tail = None
        if self._handler.response_api_kind == "responses":
            tail = self._finish_response_text(payload)
            self._transform_responses(payload)
        else:
            self._transform_chat(payload)
        if self._handler.restore_placeholders:
            validated = _reverse_json_values(self._handler, payload)
            payload.clear()
            payload.update(validated)
        return tail

    def _finish_response_text(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        """Release a retained invalid-token marker before its text channel closes."""
        if not isinstance(payload.get("sequence_number"), int):
            return None
        payload["sequence_number"] += self._inserted_deltas
        if payload.get("type") != "response.output_text.done":
            return None
        key = (
            f"responses:{payload.get('item_id')}:{payload.get('output_index')}:"
            f"{payload.get('content_index')}:text"
        )
        if key not in self._rewriters or not (tail := self._finish_channel(key)):
            return None
        sequence = payload["sequence_number"]
        self._inserted_deltas += 1
        payload["sequence_number"] += 1
        return _text_delta(self._responses_text_coordinates[key], tail, sequence)

    def _finish_nes_text(self, payload: dict[str, Any]) -> list[str]:
        """Release retained edit text while its choice is still open on the client."""
        tails = []
        for choice in payload["choices"]:
            if choice.get("finish_reason") is None:
                continue
            key = f"chat:{choice['index']}:content"
            stripper = self._guard_strippers.pop(key, None)
            tail = stripper.feed("", final=True, allow_literal_lt=True) if stripper else ""
            rewriter = self._rewriters.pop(key, None)
            if rewriter:
                tail, hits, misses = rewriter.feed(tail, final=True, allow_literal_tail=True)
                _record(self._handler, hits, misses)
            if tail:
                # The finish frame may itself carry the last piece of text. Move
                # that piece with the suffix, leaving the finish and metadata intact.
                delta = choice["delta"]
                if delta.get("content"):
                    tail = delta["content"] + tail
                    delta["content"] = ""
                tails.append((key, tail))
        return self._render_detached_tails(tails)

    def _transform_chat(self, payload: dict[str, Any]) -> None:
        for key in ("id", "model", "created", "object", "system_fingerprint"):
            if key in payload:
                self._chat_metadata[key] = payload[key]
        choices = payload.get("choices")
        if not isinstance(choices, list):
            return
        for choice in choices:
            if not isinstance(choice, dict) or not isinstance(choice.get("index"), int):
                continue
            index = choice["index"]
            delta = choice.get("delta")
            if not isinstance(delta, dict):
                continue
            if (
                self._chat_notice_index is None
                and isinstance(delta.get("content"), str)
                and delta["content"]
            ):
                self._chat_notice_index = index
            self._transform_stream_string(
                delta,
                "content",
                f"chat:{index}:content",
                json_string_fragment=self._handler.response_structured_json,
                report_target=(
                    index == self._chat_notice_index
                    and self._handler.response_notice_allowed
                    and _notice_configured(self._handler)
                ),
                allow_invalid=not self._handler.response_structured_json and not self._nes_text,
            )
            self._transform_chat_tools(delta, index)
            if self._profile is not None:
                self._transform_stream_string(delta, "refusal", f"chat:{index}:refusal")

    def _transform_chat_tools(self, delta: dict[str, Any], choice_index: int) -> None:
        tools = delta.get("tool_calls")
        if not isinstance(tools, list):
            return
        for position, tool in enumerate(tools):
            if not isinstance(tool, dict) or not isinstance(tool.get("function"), dict):
                continue
            tool_index = tool.get("index") if isinstance(tool.get("index"), int) else position
            self._transform_stream_string(
                tool["function"],
                "arguments",
                f"chat:{choice_index}:tool:{tool_index}:arguments",
                json_string_fragment=True,
            )

    def _transform_responses(self, payload: dict[str, Any]) -> None:
        event_type = payload.get("type")
        if not isinstance(event_type, str):
            raise InvalidReversalError("Responses SSE event has no type")
        item_id = payload.get("item_id")
        output_index = payload.get("output_index")
        content_index = payload.get("content_index")
        if (
            event_type == "response.output_text.delta"
            and isinstance(item_id, str)
            and isinstance(output_index, int)
            and isinstance(content_index, int)
        ):
            coordinates = (item_id, output_index, content_index)
            key = f"responses:{item_id}:{output_index}:{content_index}:text"
            self._responses_text_coordinates[key] = coordinates
            if self._responses_coordinates is None:
                self._responses_coordinates = coordinates
                self._responses_count_source = "delta"
            self._transform_stream_string(
                payload,
                "delta",
                key,
                json_string_fragment=self._handler.response_structured_json,
                report_target=(
                    coordinates == self._responses_coordinates
                    and self._responses_count_source == "delta"
                    and self._handler.response_notice_allowed
                    and _notice_configured(self._handler)
                ),
                allow_invalid=not self._handler.response_structured_json,
            )
        elif event_type == "response.refusal.delta" and self._profile is not None:
            self._transform_stream_string(
                payload, "delta", f"responses:{item_id}:{output_index}:{content_index}:refusal"
            )
        elif (
            event_type == "response.function_call_arguments.delta"
            and isinstance(item_id, str)
            and self._handler.function_tools is None
        ):
            self._transform_stream_string(
                payload,
                "delta",
                f"responses:{item_id}:{output_index}:arguments",
                json_string_fragment=True,
            )
        elif event_type in _RESPONSES_ITEM_DONE | _RESPONSES_TERMINALS:
            self._select_responses_snapshot_target(payload)
            if not self._handler.response_structured_json:
                self._reverse_responses_event_text(payload)

    def _select_responses_snapshot_target(self, payload: dict[str, Any]) -> None:
        if self._responses_coordinates is not None:
            return
        target = _responses_snapshot_text_target(payload)
        if target is None:
            return
        coordinates, container, field = target
        self._responses_coordinates = coordinates
        self._responses_count_source = "snapshot"
        self._responses_tail_held = self._handler.response_notice_allowed and _notice_configured(
            self._handler
        )
        if self._handler.response_structured_json:
            return
        container[field] = _reverse_complete(
            self._handler,
            container[field],
            report_target=(
                self._handler.response_notice_allowed and _notice_configured(self._handler)
            ),
            allow_invalid=not self._handler.response_structured_json,
        )

    def _reverse_responses_event_text(self, payload: dict[str, Any]) -> None:
        """Mark invalid tokens in every ordinary Responses snapshot text field."""
        event_type = payload.get("type")
        if event_type == "response.output_text.done" and isinstance(payload.get("text"), str):
            payload["text"] = _reverse_complete(self._handler, payload["text"], allow_invalid=True)
            return
        if event_type == "response.content_part.done":
            part = payload.get("part")
            if (
                isinstance(part, dict)
                and part.get("type") == "output_text"
                and isinstance(part.get("text"), str)
            ):
                part["text"] = _reverse_complete(self._handler, part["text"], allow_invalid=True)
            return
        if event_type == "response.output_item.done":
            _reverse_output_item_text(self._handler, payload.get("item"))
            return
        if event_type in {"response.completed", "response.incomplete", "response.failed"}:
            response = payload.get("response")
            output = response.get("output") if isinstance(response, dict) else None
            if isinstance(output, list):
                for item in output:
                    _reverse_output_item_text(self._handler, item)

    def _transform_stream_string(
        self,
        payload: dict[str, Any],
        field: str,
        key: str,
        *,
        json_string_fragment: bool = False,
        report_target: bool = False,
        allow_invalid: bool = False,
    ) -> None:
        value = payload.get(field)
        if not isinstance(value, str):
            return
        guarded = value
        if self._handler.guard_injected:
            guard_stripper = self._guard_strippers.setdefault(key, GuardStreamStripper())
            guarded = guard_stripper.feed(value)
        if not self._handler.restore_placeholders:
            payload[field] = guarded
            return
        rewriter = self._rewriters.setdefault(
            key,
            PlaceholderStreamRewriter(
                self._handler.reversal_map,
                json_string_fragment=json_string_fragment,
                mark_invalid=allow_invalid,
                entity_prefixes=self._handler.reversal_entity_prefixes or None,
            ),
        )
        transformed, hits, misses = rewriter.feed(guarded)
        _record(
            self._handler,
            hits,
            misses,
            report_target=report_target,
            allow_invalid=allow_invalid,
        )
        payload[field] = transformed

    def _hold_event(self, event: SseEvent, *, terminal: bool) -> bool:
        if self._handler.response_api_kind != "responses":
            payload = _event_payload(event)
            if (
                not self._chat_tail_held
                and payload is not None
                and self._handler.response_notice_allowed
                and _notice_configured(self._handler)
                and self._chat_finishes_notice_target(payload)
            ):
                # Later choices may still request tools. Keep the notice before this
                # finish, but decide only after the complete stream is validated.
                # StreamHandler's decoded/emitted byte budgets bound this tail.
                self._chat_tail_held = True
            return terminal or self._chat_tail_held
        return self._hold_responses(_event_payload(event)) or terminal

    def _hold_responses(self, payload: dict[str, Any] | None) -> bool:
        if self._responses_tail_held:
            return True
        if payload is None or payload.get("type") != "response.output_text.done":
            return False
        coordinates = (
            payload.get("item_id"),
            payload.get("output_index"),
            payload.get("content_index"),
        )
        if (
            self._responses_coordinates in (None, coordinates)
            and self._handler.response_notice_allowed
            and _notice_configured(self._handler)
        ):
            self._responses_tail_held = True
            return True
        return False

    def _is_terminal(self, event: SseEvent) -> bool:
        if event.data == "[DONE]":
            return True
        try:
            payload = strict_json_loads(event.data)
        except (ValueError, json.JSONDecodeError):
            return False
        if not isinstance(payload, dict):
            return False
        if self._handler.response_api_kind == "responses":
            event_type = payload.get("type")
            if event_type in _RESPONSES_TERMINALS:
                self._responses_terminal_type = event_type
                return True
        return False

    def _chat_finishes_notice_target(self, payload: dict[str, Any]) -> bool:
        target = self._chat_notice_index
        choices = payload.get("choices")
        return (
            target is not None
            and isinstance(choices, list)
            and any(
                isinstance(choice, dict)
                and choice.get("index") == target
                and choice.get("finish_reason") in {"stop", "length", "content_filter"}
                for choice in choices
            )
        )

    def _render_terminal(self) -> list[str]:
        notice = self._terminal_notice()
        if not notice:
            return [event.render() for event in self._held]
        if self._handler.response_api_kind == "responses":
            return self._render_responses_notice(notice)
        return self._render_chat_notice(notice)

    def _terminal_notice(self) -> str:
        notice = _render_handler_notice(self._handler)
        if self._handler.incomplete_extractions and (
            not notice
            or self._tool_execution_requested
            or self._responses_terminal_type in {"response.failed", "error"}
            or (
                self._responses_coordinates is None
                if self._handler.response_api_kind == "responses"
                else self._chat_notice_index is None
            )
        ):
            raise InvalidReversalError("incomplete extraction requires a visible response warning")
        if (
            not notice
            or not self._handler.response_notice_allowed
            or self._tool_execution_requested
        ):
            return ""
        if not self._handler.incomplete_extractions and self._responses_terminal_type in {
            "response.failed",
            "response.incomplete",
            "error",
        }:
            return ""
        return notice

    def _render_detached_tails(self, detached: list[tuple[str, str]]) -> list[str]:
        """Emit safe markers retained until the semantic channel reached EOF."""
        chat_events: list[str] = []
        responses: list[tuple[tuple[str, int, int], str]] = []
        for key, tail in detached:
            if key.startswith("chat:") and key.endswith(":content"):
                index = int(key.split(":", 2)[1])
                payload = {
                    **self._chat_metadata,
                    "object": self._chat_metadata.get("object", "chat.completion.chunk"),
                    "choices": [
                        {"index": index, "delta": {"content": tail}, "finish_reason": None}
                    ],
                }
                if not self._hold_chat_tail(index, payload):
                    chat_events.append(SseEvent(lines=[("data", _json_dumps(payload))]).render())
            elif coordinates := self._responses_text_coordinates.get(key):
                responses.append((coordinates, tail))
        if not responses:
            return chat_events
        sequence = self._first_held_sequence()
        response_events: list[str] = []
        for offset, (coordinates, tail) in enumerate(responses):
            payload = _text_delta(coordinates, tail, sequence + offset)
            response_events.append(
                SseEvent(
                    lines=[("event", "response.output_text.delta"), ("data", _json_dumps(payload))]
                ).render()
            )
        self._increment_held_sequences(len(responses))
        return [*chat_events, *response_events]

    def _hold_chat_tail(self, index: int, tail_payload: dict[str, Any]) -> bool:
        """Place an EOF marker after buffered text but before its choice finishes."""
        for position, event in enumerate(self._held):
            payload = _event_payload(event)
            if payload is None:
                continue
            for choice in payload.get("choices", []):
                if choice.get("index") != index or choice.get("finish_reason") is None:
                    continue
                # A finish may carry the last text itself. Move it ahead of the marker.
                content = choice["delta"].get("content")
                if isinstance(content, str) and content:
                    tail_payload["choices"][0]["delta"]["content"] = (
                        content + tail_payload["choices"][0]["delta"]["content"]
                    )
                    choice["delta"]["content"] = ""
                    event.replace_data(_json_dumps(payload))
                self._held.insert(position, SseEvent(lines=[("data", _json_dumps(tail_payload))]))
                return True
        return False

    def _first_held_sequence(self) -> int:
        for event in self._held:
            payload = _event_payload(event)
            sequence = payload.get("sequence_number") if payload is not None else None
            if isinstance(sequence, int):
                return sequence
        return 0

    def _increment_held_sequences(self, amount: int) -> None:
        for event in self._held:
            payload = _event_payload(event)
            if payload is not None and isinstance(payload.get("sequence_number"), int):
                payload["sequence_number"] += amount
                event.replace_data(_json_dumps(payload))

    def _render_chat_notice(self, notice: str) -> list[str]:
        notice_event = self._chat_notice_event(notice)
        if notice_event is None:
            return [event.render() for event in self._held]
        output = [event.render() for event in self._held]
        position = next(
            (
                index
                for index, event in enumerate(self._held)
                if (payload := _event_payload(event)) is not None
                and self._chat_finishes_notice_target(payload)
            ),
            0,
        )
        output.insert(position, notice_event.render())
        return output

    def _chat_notice_event(self, notice: str) -> SseEvent | None:
        index = self._chat_notice_index
        if index is None or self._tool_execution_requested:
            return None
        payload = {
            **self._chat_metadata,
            "object": self._chat_metadata.get("object", "chat.completion.chunk"),
            "choices": [{"index": index, "delta": {"content": notice}, "finish_reason": None}],
        }
        return SseEvent(lines=[("data", _json_dumps(payload))])

    def _render_responses_notice(self, notice: str) -> list[str]:
        coordinates = self._responses_coordinates
        if coordinates is None:
            return [event.render() for event in self._held]
        sequence = self._first_held_sequence()
        delta = _text_delta(coordinates, notice, sequence)
        notice_event = SseEvent(
            lines=[("event", "response.output_text.delta"), ("data", _json_dumps(delta))]
        )
        output = [notice_event.render()]
        for event in self._held:
            if event.data != "[DONE]":
                payload = strict_json_loads(event.data)
                if isinstance(payload, dict):
                    if isinstance(payload.get("sequence_number"), int):
                        payload["sequence_number"] += 1
                    _append_notice_to_snapshots(payload, coordinates, notice)
                    event.replace_data(_json_dumps(payload))
            output.append(event.render())
        return output


def _text_delta(coordinates: tuple[str, int, int], text: str, sequence: int) -> dict[str, Any]:
    return {
        "type": "response.output_text.delta",
        "item_id": coordinates[0],
        "output_index": coordinates[1],
        "content_index": coordinates[2],
        "delta": text,
        "sequence_number": sequence,
    }


class SseResponseProcessor(_ResponseStream):
    """Transform Chat and Responses SSE events without buffering the whole response."""

    def __init__(self, handler: StreamHandler) -> None:
        """Initialize incremental framing for one HTTP response."""
        super().__init__(handler)
        self._decoder = SseDecoder()
        self._call_suffix: list[tuple[SseEvent, dict[str, Any]]] = []

    def feed(self, text: str, *, final: bool) -> str:
        """Transform complete SSE events and retain terminal frames for notices."""
        output: list[str] = []
        for event in self._decoder.feed(text, final=final):
            if self._profile is not None and not self._profile.frame(event):
                continue
            self._reject_event_metadata(event)
            if self._terminal_seen:
                if event.data != "[DONE]":
                    raise InvalidReversalError("SSE stream contains data after its terminal event")
                self._held.append(event)
                continue
            payload = self._validate_event(event)
            if (
                payload is not None
                and self._handler.function_tools is not None
                and self._handler.response_api_kind == "responses"
                and self._profile is not None
                and self._profile.call_ids
            ):
                # Preserve order from the first function item, before any fragment
                # transformation. A later bad call or trailing data invalidates all.
                self._call_suffix.append((event, payload))
                continue
            output.extend(self._render_event(event, payload))
        if final:
            if self._profile is not None:
                self._profile.finish()
                self._handler.reasoning_digests.update(self._profile.reasoning_digests)
            if self._call_suffix:
                tools = self._handler.function_tools
                if tools is None or self._call_suffix[-1][1]["type"] != "response.completed":
                    raise InvalidReversalError("incomplete function response")
                self._restore_calls(tools, [data for _, data in self._call_suffix])
                for event, payload in self._call_suffix:
                    output.extend(self._render_event(event, payload))
                self._call_suffix.clear()
            output.extend(self._render_detached_tails(self._finish_channels()))
            output.extend(self._render_terminal())
        return "".join(output)

    def _render_event(self, event: SseEvent, payload: dict[str, Any] | None) -> list[str]:
        output = self._transform_event(event, payload) if payload is not None else []
        terminal = self._is_terminal(event)
        if terminal:
            self._terminal_seen = True
        if self._hold_event(event, terminal=terminal):
            self._held.append(event)
        else:
            output.append(event.render())
        return output


def _validate_business_usage(counts: dict[str, int]) -> None:
    """Check reported totals without inferring missing counters or disjoint cache subsets."""
    cached = max(counts.get("cached_tokens", 0), counts.get("cache_write_tokens", 0))
    reasoning = counts.get("reasoning_tokens", 0)
    inputs = counts.get("input_tokens", cached)
    outputs = counts.get("output_tokens", reasoning)
    if cached > inputs or reasoning > outputs:
        raise InvalidReversalError("Responses token details exceed their parent count")
    total = counts.get("total_tokens")
    if total is not None and (
        total < inputs + outputs
        or ("input_tokens" in counts and "output_tokens" in counts and total != inputs + outputs)
    ):
        raise InvalidReversalError("inconsistent Responses token total")


def _response_usage(value: object, *, check_totals: bool) -> dict[str, object] | None:
    """Retain reported token counts only, excluding attribution and provider extensions."""
    if not isinstance(value, dict):
        return None
    counts = {
        name: _token_count(value[name])
        for name in ("input_tokens", "output_tokens", "total_tokens")
        if value.get(name) is not None
    }
    usage: dict[str, object] = dict(counts)
    for name, keys in (
        ("input_tokens_details", ("cached_tokens", "cache_write_tokens")),
        ("output_tokens_details", ("reasoning_tokens",)),
    ):
        details = value.get(name)
        if details is None:
            continue
        if not isinstance(details, dict):
            raise InvalidReversalError("invalid Responses token details")
        counters = {key: _token_count(details[key]) for key in keys if details.get(key) is not None}
        if counters:
            usage[name] = counters
            counts.update(counters)
    if check_totals:
        _validate_business_usage(counts)
    return usage or None


def _token_count(value: object) -> int:
    if type(value) is not int or value < 0:
        raise InvalidReversalError("invalid Responses token count")
    return value


def _responses_profile(handler: StreamHandler) -> ResponsesProfile:
    admission = handler.admission
    if not admission or admission.request_context.protocol_profile != "github-copilot-responses-v1":
        return "standard"
    context = handler.request_context
    if (
        context is not None
        and context.destination_id == COPILOT_SUBSCRIPTION
        and context.upstream_authority == "api.business.githubcopilot.com"
    ):
        return "copilot_business"
    return "copilot"


def _discard_business_metadata(payload: dict[str, object]) -> None:
    """Remove private socket metadata before validation, buffering or restoration."""
    for key in ("headers", "copilot_usage", "copilot_quota_snapshots"):
        if key not in payload:
            continue
        facts = payload.pop(key)
        if (
            not isinstance(facts, dict)
            or len(facts) > 64
            or len(_json_dumps(facts).encode()) > 16384
        ):
            raise InvalidReversalError("invalid Copilot metadata")
        if key == "headers":
            if not all(isinstance(value, str) for value in facts.values()):
                raise InvalidReversalError("invalid Copilot headers")
        elif payload.get("type") != "response.completed":
            # Never mix provider quota or credit snapshots with response.usage.
            raise InvalidReversalError("unexpected Copilot accounting")
    if payload.pop("copilot_annotations", {}) != {}:
        raise InvalidReversalError("unsupported Copilot annotations")
    _discard_business_settings(payload)


def _discard_business_settings(payload: dict[str, object]) -> None:
    """Only these provider settings are known not to carry content."""
    response = payload.get("response")
    if isinstance(response, dict) and (
        response.pop("input_transformations", None) not in (None, [])
        or response.pop("image", None)
        not in (None, {"context_compression": "enabled"}, {"context_compression": "disabled"})
    ):
        raise InvalidReversalError("unsupported Copilot response setting")


def _use_closed_reasoning(
    payload: dict[str, object], closed_items: dict[int, dict[str, Any]]
) -> None:
    """Business can re-encrypt an already closed reasoning item at completion."""
    response = payload.get("response")
    if payload.get("type") != "response.completed" or not isinstance(response, dict):
        return
    output = response.get("output")
    if not isinstance(output, list):
        return
    for index, item in enumerate(output):
        closed = closed_items.get(index)
        if not closed or closed["type"] != "reasoning" or len(closed["id"]) != 512:
            continue
        if not isinstance(item, dict):
            raise InvalidReversalError("invalid reasoning snapshot")
        original = closed.get("encrypted_content")
        repeated = item.get("encrypted_content")
        if original == repeated:
            continue
        # Both copies count towards the stream byte limit. Only the opaque string
        # may rotate. Never forward, receipt or replay the replacement.
        if (
            not isinstance(original, str)
            or not isinstance(repeated, str)
            or len(original) != len(repeated)
            or not re.fullmatch(r"[A-Za-z0-9._+/=-]+", original)
            or not re.fullmatch(r"[A-Za-z0-9._+/=-]+", repeated)
            or {**item, "encrypted_content": original} != closed
        ):
            raise InvalidReversalError("reasoning snapshot disagrees")
        item["encrypted_content"] = original


class WebSocketResponseProcessor(_ResponseStream):
    """Process one Responses operation, finishing on its validated terminal event."""

    def __init__(
        self, handler: StreamHandler, *, previous_response_id: str | None, generate: bool = True
    ) -> None:
        """Use only the verified parent supplied by the operation owner."""
        super().__init__(handler)
        if handler.response_api_kind != "responses":
            raise InvalidReversalError("WebSocket operation requires Responses")
        self._validator = self._profile or OpenAIStreamValidator(
            "responses", max_tool_calls=handler.max_tool_calls_per_response
        )
        self._previous_response_id = previous_response_id
        self._generate = generate
        self._pending: list[dict[str, Any]] = []
        self.outcome: str | None = None
        self.call_ids: set[str] = set()
        self.usage: dict[str, object] | None = None

    @property
    def terminal(self) -> bool:
        """Return whether this operation has a validated outcome."""
        return self.outcome is not None

    @property
    def response_id(self) -> str | None:
        """Expose the validated start identity for early duplicate checks."""
        return self._validator.identity[0] if self._validator.identity else None

    def feed(
        self,
        payload: dict[str, object],
        *,
        closed_items: dict[int, dict[str, Any]] | None = None,
    ) -> list[dict[str, object]]:
        """Consume one decoded provider event without transport framing."""
        try:
            business = self._responses_profile == "copilot_business"
            if business:
                _discard_business_metadata(payload)
                if closed_items:
                    _use_closed_reasoning(payload, closed_items)
            sanitized = self._validator.accept_websocket(
                payload,
                previous_response_id=self._previous_response_id,
                profile=self._responses_profile,
                progress=self._handler.progress,
            )
            response = payload.get("response")
            usage = _response_usage(
                response.get("usage") if isinstance(response, dict) else None,
                check_totals=business and self._validator.terminal,
            )
            output: list[dict[str, object]]
            if sanitized is not None:
                self._pending.clear()
                # Apply the same sequence offset as for ordinary events.
                self._finish_response_text(sanitized)
                self.outcome = str(sanitized["type"]).removeprefix("response.")
                output = [sanitized]
            elif self._validator.terminal:
                self._pending.append(payload)
                self._responses_terminal_type = str(payload["type"])
                output = self._finish_responses()
                self.outcome = self._responses_terminal_type.removeprefix("response.")
                if self.outcome == "completed":
                    self.call_ids = self._validator.call_ids.copy()
                    self._handler.reasoning_digests.update(self._validator.reasoning_digests)
            elif self._hold_socket_event(payload):
                self._pending.append(payload)
                output = []
            else:
                tail = self._restore_event(payload)
                output = [tail, payload] if tail is not None else [payload]
        except ValueError:
            raise InvalidReversalError("invalid Responses provider event") from None
        # Copilot progress snapshots cannot establish usage for an interrupted turn.
        if usage is not None and (not business or self.terminal):
            self.usage = usage
        return output

    def _hold_socket_event(self, payload: dict[str, object]) -> bool:
        """Keep the ordered suffix until the terminal validates the whole operation."""
        if self._pending or self._validator.call_ids or self._hold_responses(payload):
            return True
        # On disconnect Copilot can treat a finished message as a successful response,
        # even without response.completed. Text deltas can still stream immediately.
        if self._responses_profile == "copilot_business":
            match payload:
                case {"type": "response.output_item.done", "item": {"type": "message"}}:
                    return True
        return False

    def _restore_event(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        response = payload.get("response")
        if response is not None and isinstance(metadata := response.get("metadata"), dict):
            response["metadata"] = {
                key: _reverse_complete(self._handler, value) for key, value in metadata.items()
            }
        self._restore_response_reasoning(payload)
        return self._transform_payload(payload)

    def _finish_responses(self) -> list[dict[str, object]]:
        pending: list[dict[str, Any]] = []
        tools = self._handler.function_tools
        if tools and self._validator.call_ids:
            self._restore_calls(tools, self._pending)
        elif (
            tools
            and tools.required
            and self._generate
            and self._responses_terminal_type == "response.completed"
        ):
            raise InvalidReversalError("missing required function call")
        for event in self._pending:
            if (tail := self._restore_event(event)) is not None:
                pending.append(tail)
            pending.append(event)
        self._pending.clear()
        if self._finish_channels():
            raise InvalidReversalError("unclosed Responses text channel")
        notice = self._terminal_notice()
        coordinates = self._responses_coordinates
        if notice and coordinates is not None:
            # A retained invalid-token marker belongs before the notice.
            start = 1 if pending[0]["type"] == "response.output_text.delta" else 0
            delta = _text_delta(coordinates, notice, pending[start]["sequence_number"])
            for event in pending[start:]:
                event["sequence_number"] += 1
                _append_notice_to_snapshots(event, coordinates, notice)
            pending.insert(start, delta)
        return [*pending]


def _responses_snapshot_text_target(
    payload: dict[str, Any],
) -> tuple[tuple[str, int, int], dict[str, Any], str] | None:
    """Find the first logical Responses output text when no deltas were emitted."""
    event_type = payload.get("type")
    if event_type == "response.output_text.done":
        return _coordinate_text_target(payload, payload, "text")
    if event_type == "response.content_part.done":
        part = payload.get("part")
        if isinstance(part, dict) and part.get("type") == "output_text":
            return _coordinate_text_target(payload, part, "text")
    if event_type == "response.output_item.done":
        output_index = payload.get("output_index")
        if isinstance(output_index, int):
            return _item_text_target(payload.get("item"), output_index)
    if event_type in {"response.completed", "response.incomplete"}:
        response = payload.get("response")
        output = response.get("output") if isinstance(response, dict) else None
        if isinstance(output, list):
            for output_index, item in enumerate(output):
                if target := _item_text_target(item, output_index):
                    return target
    return None


def _coordinate_text_target(
    payload: dict[str, Any], container: dict[str, Any], field: str
) -> tuple[tuple[str, int, int], dict[str, Any], str] | None:
    item_id = payload.get("item_id")
    output_index = payload.get("output_index")
    content_index = payload.get("content_index")
    if (
        isinstance(item_id, str)
        and isinstance(output_index, int)
        and isinstance(content_index, int)
        and isinstance(container.get(field), str)
    ):
        return (item_id, output_index, content_index), container, field
    return None


def _item_text_target(
    value: Any, output_index: int
) -> tuple[tuple[str, int, int], dict[str, Any], str] | None:
    if not isinstance(value, dict) or not isinstance(value.get("id"), str):
        return None
    content = value.get("content")
    if not isinstance(content, list):
        return None
    for content_index, part in enumerate(content):
        if (
            isinstance(part, dict)
            and part.get("type") == "output_text"
            and isinstance(part.get("text"), str)
        ):
            return (value["id"], output_index, content_index), part, "text"
    return None


def _append_notice_to_snapshots(
    payload: dict[str, Any], coordinates: tuple[str, int, int], notice: str
) -> None:
    """Update only the selected Responses text snapshots after inserting a delta."""
    item_id, output_index, content_index = coordinates
    if (
        payload.get("type") == "response.output_text.done"
        and payload.get("item_id") == item_id
        and payload.get("output_index") == output_index
        and payload.get("content_index") == content_index
        and isinstance(payload.get("text"), str)
    ):
        payload["text"] += notice
        return
    if (
        payload.get("type") == "response.content_part.done"
        and payload.get("item_id") == item_id
        and payload.get("output_index") == output_index
        and payload.get("content_index") == content_index
    ):
        part = payload.get("part")
        if isinstance(part, dict) and isinstance(part.get("text"), str):
            part["text"] += notice
        return
    if payload.get("type") == "response.output_item.done":
        if payload.get("output_index") == output_index:
            _append_item_notice(payload.get("item"), item_id, content_index, notice)
        return
    if payload.get("type") not in {"response.completed", "response.incomplete"}:
        return
    response = payload.get("response")
    output = response.get("output") if isinstance(response, dict) else None
    if isinstance(output, list) and 0 <= output_index < len(output):
        _append_item_notice(output[output_index], item_id, content_index, notice)


def _append_item_notice(value: Any, item_id: str, content_index: int, notice: str) -> None:
    if not isinstance(value, dict) or value.get("id") not in {None, item_id}:
        return
    content = value.get("content")
    if not isinstance(content, list) or not 0 <= content_index < len(content):
        return
    part = content[content_index]
    if (
        isinstance(part, dict)
        and part.get("type") == "output_text"
        and isinstance(part.get("text"), str)
    ):
        part["text"] += notice


def _event_payload(event: SseEvent) -> dict[str, Any] | None:
    """Return one parsed object payload for already validated event data."""
    if not event.data or event.data == "[DONE]":
        return None
    try:
        payload = strict_json_loads(event.data)
    except (ValueError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def process_response_chunk(
    handler: StreamHandler, chunk: str, end_of_stream: bool
) -> ext_proc_pb2.ProcessingResponse:
    """Transform a decoded body chunk according to the negotiated response format."""
    if handler.response_api_kind == "completion" or handler.copilot_stream is not None:
        if handler.copilot_stream is None or handler.response_format != "sse":
            raise InvalidReversalError("invalid completion stream")
        transformed = handler.copilot_stream.feed(chunk, final=end_of_stream)
    elif handler.response_api_kind in {"anthropic", "google"}:
        from agentgateway_extproc.lib.pipeline.native_response import (
            NativeSseProcessor,
            process_native_json,
        )

        if handler.response_format == "sse":
            if handler.native_sse_processor is None:
                handler.native_sse_processor = NativeSseProcessor(handler)
            transformed = handler.native_sse_processor.feed(chunk, final=end_of_stream)
        else:
            transformed = process_native_json(handler, chunk)
    elif handler.response_api_kind == "mcp" and handler.response_format == "json":
        transformed = process_mcp_json_response(handler, chunk)
    elif handler.response_api_kind == "mcp" and handler.response_format == "sse":
        if handler.sse_processor is None:
            handler.sse_processor = McpSseResponseProcessor(handler)
        if not isinstance(handler.sse_processor, McpSseResponseProcessor):
            raise InvalidReversalError("MCP response processor state is invalid")
        transformed = handler.sse_processor.feed(chunk, final=end_of_stream)
    elif handler.response_format == "sse":
        if handler.sse_processor is None:
            handler.sse_processor = SseResponseProcessor(handler)
        transformed = handler.sse_processor.feed(chunk, final=end_of_stream)
    elif handler.response_format == "json":
        transformed = process_json_response(handler, chunk)
    else:
        raise InvalidReversalError("unsupported response format")
    if end_of_stream:
        handler.reversal_map.clear()
        handler.notice_messages.clear()
        handler.safety_notice_messages.clear()
    return _streamed(transformed, end_of_stream)


def _streamed(text: str, end_of_stream: bool) -> ext_proc_pb2.ProcessingResponse:
    return ext_proc_pb2.ProcessingResponse(
        response_body=ext_proc_pb2.BodyResponse(
            response=ext_proc_pb2.CommonResponse(
                body_mutation={
                    "streamed_response": {"body": text.encode(), "end_of_stream": end_of_stream}
                }
            )
        )
    )
