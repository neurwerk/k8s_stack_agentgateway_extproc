"""Bounded client-function contract shared by inspected Chat, Responses and Messages."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from neurwerk_request_segments import ExtractedRequest
from neurwerk_request_segments.native import AnthropicRequest, AnthropicToolResult, AnthropicToolUse

from agentgateway_extproc.lib.json_limits import strict_json_loads
from agentgateway_extproc.lib.pipeline.copilot_tools import MAX_ARGUMENT_CHARS
from agentgateway_extproc.models.engine import EngineChatRequest, EngineResponsesRequest
from agentgateway_extproc.models.exceptions import GatewayPolicyError, InvalidReversalError

if TYPE_CHECKING:
    from agentgateway_extproc.lib.pipeline.stream_handler import StreamHandler

_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")
_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
_MAX_HISTORY_CALLS = 128
_UUID = re.compile(r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
_TYPES = {
    "string": (str,),
    "boolean": (bool,),
    "integer": (int,),
    "number": (int, float),
    "object": (dict,),
    "array": (list,),
    "null": (type(None),),
}
_BOUNDS = {
    "string": ("minLength", "maxLength"),
    "array": ("minItems", "maxItems"),
    "number": ("minimum", "maximum"),
    "integer": ("minimum", "maximum"),
}


def _require(condition: bool) -> None:
    if not condition:
        raise GatewayPolicyError("unsupported_feature")


def _inspection_shape(extracted: ExtractedRequest) -> dict[str, object]:
    shape = extracted.control_shape()
    if extracted.protocol_kind == "responses" and isinstance(items := shape.get("input"), list):
        for item in items:
            if item.get("type") == "reasoning":
                # Opaque provider state is verified by receipt, never sent to the scanner.
                item.pop("encrypted_content", None)
    return shape


def immutable_values(extracted: ExtractedRequest, controls: dict[str, Any]) -> tuple[str, ...]:
    """Inspect structural keys and values left after the shared extractor removed editable text."""
    values: set[str] = set()

    def visit(value: object) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                values.add(key)
                # With no string leaves the extractor leaves encoded arguments intact.
                if key == "arguments" and isinstance(child, str) and child.lstrip().startswith("{"):
                    child = strict_json_loads(child)
                visit(child)
        elif isinstance(value, list | tuple):
            for item in value:
                visit(item)
        elif value is not None:
            values.add(value if isinstance(value, str) else json.dumps(value))
        _require(len(values) <= 2048)

    visit(_inspection_shape(extracted))
    visit(controls)
    return tuple(sorted(values))


@dataclass
class Parameter:
    """A closed, non-recursive subset of the schemas advertised by the IDE."""

    kinds: tuple[str, ...]
    properties: dict[str, Parameter] = field(default_factory=dict)
    required: set[str] = field(default_factory=set)
    items: Parameter | None = None
    alternatives: tuple[Parameter, ...] = ()
    choices: list[str] | None = None
    uuid_format: bool = False
    lower: int | float | None = None
    upper: int | float | None = None

    def accepts(self, value: object) -> bool:
        """Check both original and reconstructed values against the same constraints."""
        if self.alternatives:
            return any(option.accepts(value) for option in self.alternatives)
        if not any(type(value) in _TYPES[kind] for kind in self.kinds):
            return False
        if self.choices is not None and value not in self.choices:
            return False
        if self.uuid_format and isinstance(value, str) and not _UUID.fullmatch(value):
            return False
        if isinstance(value, dict):
            return self.required <= value.keys() <= self.properties.keys() and all(
                self.properties[key].accepts(child) for key, child in value.items()
            )
        measure = len(value) if isinstance(value, list | str) else value
        if isinstance(measure, int | float) and (
            (self.lower is not None and measure < self.lower)
            or (self.upper is not None and measure > self.upper)
        ):
            return False
        return not isinstance(value, list) or (
            self.items is not None and all(self.items.accepts(item) for item in value)
        )


def _parameter(schema: object, depth: int = 0) -> Parameter:  # noqa: C901
    if not isinstance(schema, dict) or depth > 12:
        raise GatewayPolicyError("unsupported_feature")
    allowed = {"title", "description", "default", "examples"}
    _require(all(isinstance(schema.get(k, ""), str) for k in ("description", "title")))
    if "anyOf" in schema:
        allowed.add("anyOf")
        options = schema["anyOf"]
        _require(isinstance(options, list) and 1 <= len(options) <= 8)
        node = Parameter((), alternatives=tuple(_parameter(v, depth + 1) for v in options))
    else:
        allowed.add("type")
        if "type" in schema:
            kinds = schema["type"]
        elif "properties" in schema:
            kinds = "object"
        else:
            _require(depth > 0 and schema.keys() <= allowed)
            kinds = ["string", "number", "boolean", "null"]
        if not isinstance(kinds, list):
            kinds = [kinds]
        _require(
            1 <= len(kinds) <= len(_TYPES)
            and all(isinstance(k, str) and k in _TYPES for k in kinds)
        )
        _require(len(kinds) == len(set(kinds)))
        node = Parameter(tuple(kinds))
        concrete = set(kinds) - {"null"}
        kind = next(iter(concrete)) if len(concrete) == 1 else ""
        if kind == "object":
            allowed.update(("properties", "required", "additionalProperties"))
            props, required = schema.get("properties", {}), schema.get("required", [])
            _require(schema.get("additionalProperties", False) is False)
            _require(isinstance(props, dict) and isinstance(required, list))
            _require(all(isinstance(k, str) and k in props for k in required))
            node.required = set(required)
            _require(len(required) == len(node.required))
            for name, child in props.items():
                _require(0 < len(name) <= 256 and name.isprintable())
                node.properties[name] = _parameter(child, depth + 1)
        elif kind == "array":
            allowed.add("items")
            node.items = _parameter(schema.get("items"), depth + 1)
        elif kind == "string" and "enum" in schema:
            allowed.add("enum")
            choices = schema["enum"]
            _require(
                isinstance(choices, list)
                and 1 <= len(choices) <= 256
                and all(isinstance(v, str) for v in choices)
                and len(set(choices)) == len(choices)
            )
            node.choices = choices
        if kind == "string" and "format" in schema:
            _require(schema["format"] == "uuid")
            allowed.add("format")
            node.uuid_format = True
        if bounds := _BOUNDS.get(kind):
            allowed.update(bounds)
            for key in bounds:
                if key in schema:
                    value = schema[key]
                    _require(type(value) in (int, float))
                    if kind in {"array", "string"}:
                        _require(type(value) is int and value >= 0)
            node.lower, node.upper = (schema.get(k) for k in bounds)
            _require(node.lower is None or node.upper is None or node.lower <= node.upper)
    _require(not schema.keys() - allowed)
    examples = schema.get("examples", [])
    _require(isinstance(examples, list) and len(examples) <= 32)
    _require(all(node.accepts(v) for v in examples))
    _require("default" not in schema or node.accepts(schema["default"]))
    return node


@dataclass
class FunctionTools:
    """Bind calls to this turn's definitions and reject unrelated or repeated results."""

    limit: int
    definitions: dict[str, Parameter] = field(default_factory=dict)
    history: set[str] = field(default_factory=set)
    selected: str | None = None
    required: bool = False
    replay_items: int = 0

    def _register(self, name: str, schema: object) -> None:
        _require(bool(_NAME.fullmatch(name)) and name not in self.definitions)
        node = _parameter(schema)
        _require(node.kinds == ("object",))
        self.definitions[name] = node

    def _call(
        self, pending: set[str], call_id: str, name: str, value: object, *, replay: bool = False
    ) -> None:
        _require(
            len(self.history) < _MAX_HISTORY_CALLS
            and call_id not in self.history
            and bool(_ID.fullmatch(call_id))
        )
        # Committed calls already passed their own turn's schema on both sides
        # of restoration. Retired definitions must not authorize new invocations.
        if replay:
            _require(isinstance(value, dict))
        else:
            _require(name in self.definitions and self.definitions[name].accepts(value))
        self.history.add(call_id)
        pending.add(call_id)

    def validate(
        self, request: EngineChatRequest | EngineResponsesRequest | AnthropicRequest
    ) -> None:
        """Qualify the request before inspection and again after content reconstruction."""
        self.history.clear()
        self.definitions.clear()
        if isinstance(request, EngineChatRequest):
            self._chat(request)
        elif isinstance(request, EngineResponsesRequest):
            self._responses(request)
        else:
            self._messages(request)
        if not self.definitions:
            self.limit = 0
        _require(not self.required or self.limit > 0)

    def _responses(self, request: EngineResponsesRequest) -> None:
        for tool in request.tools or []:
            self._register(tool.name, tool.parameters)
        _require(request.tool_choice in (None, "auto", "required", "none"))
        self.required = request.tool_choice == "required"
        if request.tool_choice == "none":
            self.limit = 0
        elif (request.model_extra or {}).get("parallel_tool_calls") is False:
            self.limit = min(1, self.limit)
        pending: set[str] = set()
        for index, item in enumerate(request.input if isinstance(request.input, list) else ()):
            if item.type == "function_call":
                args = item.arguments
                if not isinstance(args, str) or len(args) > MAX_ARGUMENT_CHARS:
                    raise GatewayPolicyError("unsupported_feature")
                self._call(
                    pending,
                    item.call_id,
                    item.name,
                    # The extractor can forward unchanged argument strings verbatim.
                    # Require the same numeric spelling that immutable_values inspects.
                    strict_json_loads(args, canonical_numbers=True),
                    replay=index < self.replay_items,
                )
            elif item.type == "function_call_output":
                _require(item.call_id in pending and isinstance(item.output, str))
                pending.remove(item.call_id)
            elif item.type == "message":
                # A verified provider turn can contain commentary after its calls.
                _require(not pending or (index < self.replay_items and item.role == "assistant"))
        _require(not pending)
        self.limit = min(self.limit, _MAX_HISTORY_CALLS - len(self.history))

    def _chat(self, request: EngineChatRequest) -> None:
        for tool in request.tools or []:
            self._register(tool.function.name, tool.function.parameters)
        _require(request.tool_choice in (None, "auto", "required", "none"))
        self.required = request.tool_choice == "required"
        if request.tool_choice == "none":
            self.limit = 0
        elif (request.model_extra or {}).get("parallel_tool_calls") is False:
            self.limit = min(1, self.limit)
        pending: set[str] = set()
        for message in request.messages:
            fields = message.model_dump(exclude_none=True, exclude_unset=True).keys()
            _require(not fields - {"role", "content", "tool_calls", "tool_call_id"})
            _require(message.role != "function" and (message.role == "tool") == bool(pending))
            _require(
                isinstance(message.content, str)
                or (
                    isinstance(message.content, list)
                    and bool(message.content)
                    and all(
                        part.type == "text" and part.model_fields_set == {"type", "text"}
                        for part in message.content
                    )
                )
                or (message.content is None and bool(message.tool_calls))
            )
            if pending:
                _require(message.tool_call_id in pending)
                pending.remove(message.tool_call_id or "")
            else:
                _require(message.tool_call_id is None)
            for call in message.tool_calls or []:
                args = call.function.arguments
                if not isinstance(args, str) or len(args) > MAX_ARGUMENT_CHARS:
                    raise GatewayPolicyError("unsupported_feature")
                value = strict_json_loads(args)
                self._call(pending, call.id, call.function.name, value)
                call.function.arguments = json.dumps(
                    value, ensure_ascii=False, separators=(",", ":")
                )
        _require(not pending)

    def _messages(self, request: AnthropicRequest) -> None:
        for tool in request.tools or []:
            self._register(tool.name, tool.input_schema)
        if choice := request.tool_choice:
            self.selected = choice.name
            _require(self.selected is None or self.selected in self.definitions)
            self.required = choice.type in {"any", "tool"}
            if choice.type == "none":
                self.limit = 0
            elif choice.disable_parallel_tool_use:
                self.limit = min(1, self.limit)
        pending: set[str] = set()
        for message in request.messages:
            _require(not pending or message.role == "user")
            for block in message.content if isinstance(message.content, list) else []:
                if isinstance(block, AnthropicToolUse):
                    _require(
                        len(json.dumps(block.input, ensure_ascii=False, separators=(",", ":")))
                        <= MAX_ARGUMENT_CHARS
                    )
                    self._call(pending, block.id, block.name, block.input)
                elif isinstance(block, AnthropicToolResult):
                    _require(block.tool_use_id in pending)
                    pending.remove(block.tool_use_id)
                elif message.role == "user":
                    _require(not pending)
            _require(message.role == "assistant" or not pending)
        _require(not pending)

    def response(self, call_id: str, name: str) -> Parameter:
        """Reserve one previously unseen call and return its approved input schema."""
        if (
            name not in self.definitions
            or call_id in self.history
            or not _ID.fullmatch(call_id)
            or self.limit <= 0
            or self.selected not in {None, name}
        ):
            raise InvalidReversalError
        self.history.add(call_id)
        self.limit -= 1
        return self.definitions[name]


def restored_input(handler: StreamHandler, schema: Parameter, value: object) -> str:
    """Validate a complete call on both sides of semantic placeholder restoration."""
    from agentgateway_extproc.lib.pipeline.response import _reverse_json_values

    if not schema.accepts(value):
        raise InvalidReversalError
    restored = _reverse_json_values(handler, value, protocol_fields=False)
    if not schema.accepts(restored):
        raise InvalidReversalError
    encoded = json.dumps(restored, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    if len(encoded) > MAX_ARGUMENT_CHARS:
        raise InvalidReversalError
    return encoded
