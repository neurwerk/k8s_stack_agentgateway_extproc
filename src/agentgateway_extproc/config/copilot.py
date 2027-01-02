"""Reviewed Copilot wire exceptions. These never select a model or confer permission."""

from dataclasses import dataclass, replace

INLINE_ENGINE = "gpt-41-copilot"
NES_MODEL = "copilot-nes-oct"
SUGGESTION_HOSTS = frozenset(
    {
        "copilot-proxy.githubusercontent.com",
        "proxy.business.githubcopilot.com",
        "proxy.individual.githubcopilot.com",
    }
)
# Known suggestion alternatives without an approved wire contract.
RESERVED_SUGGESTION_MODELS = frozenset(
    {"gpt-4o-copilot", "copilot-nes-lysithea-24", "copilot-nes-xtab", "nes-callisto"}
)


@dataclass(frozen=True)
class ModelCompatibility:
    """Only exceptions to the shared protocol; unlisted models keep native behavior."""

    omit_sampling: bool = False
    inspect_thinking_hints: bool = False
    response_aliases: tuple[str, ...] = ()


_DEFAULT = ModelCompatibility()
_SONNET_55 = ModelCompatibility(omit_sampling=True, inspect_thinking_hints=True)
_MODELS = {
    ("chat", "claude-sonnet-5"): ModelCompatibility(omit_sampling=True),
    ("anthropic", "claude-sonnet-5-5"): _SONNET_55,
    ("anthropic", "claude-sonnet-5.5"): replace(
        _SONNET_55, response_aliases=("claude-sonnet-5-5",)
    ),
}


def model_compatibility(protocol: str, model: str) -> ModelCompatibility:
    """Look up wire behavior after resolving the requested model's actual grant."""
    return _MODELS.get((protocol, model), _DEFAULT)


# Both transports retain only recognized, bounded provider negotiation headers.
_IDE_VERSION = r"[0-9]{1,10}(?:\.[0-9]{1,10}){1,3}"
_CHANNEL = r"-(?:insider|pre|rc)(?:\.[0-9]{1,10})?"
CLIENT_HEADERS = {
    "anthropic-version": r"2023-06-01",
    "accept": r"(?:application/json|text/event-stream|\*/\*)",
    "copilot-language-server-version": rf"{_IDE_VERSION}(?:{_CHANNEL})?",
    "openai-organization": r"github-copilot",
    "openai-intent": r"copilot-(?:ghost|panel)|conversation-(?:panel|inline|agent)",
    "x-interaction-type": r"conversation-(?:panel|inline|agent|background|subagent)",
    "x-initiator": r"user|agent",
    "x-policy-id": r"nil",
    "x-request-id": r"[A-Fa-f0-9-]{32,36}",
}

MESSAGES_METADATA = (
    "copilot_usage",
    "copilot_annotations",
    "request_id",
    "container",
    "context_management",
    "model_context_window",
    "stop_details",
    "metadata",
    "service_tier",
)
