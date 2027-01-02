"""Operation limits for the fixed Copilot suggestion origins, separate from API origins."""

import re

from agentgateway_extproc.config.copilot import NES_MODEL
from agentgateway_extproc.models.admission import AdmissionContext
from agentgateway_extproc.models.exceptions import GatewayPolicyError

SUGGESTION_HOSTS = frozenset(
    {
        "copilot-proxy.githubusercontent.com",
        "proxy.business.githubcopilot.com",
        "proxy.individual.githubcopilot.com",
    }
)
# vscode-copilot-chat 5863f5a: the paid OCT default uses the Xtab275 prompting strategy.
_XTAB_SYSTEM = (
    "Predict the next code edit based on user context, following Microsoft content policies "
    "and avoiding copyright violations. If a request may breach guidelines, reply: "
    '"Sorry, I can\'t assist with that."'
)
_WINDOW_MARKERS = re.compile(r"^<\|(/?(?:area_around_code_to_edit|code_to_edit))\|>$", re.MULTILINE)


def is_nes_route(context: AdmissionContext) -> bool:
    """Identify the suggestion-only Chat route from gateway admission."""
    return (
        context.upstream_authority in SUGGESTION_HOSTS
        and context.protocol_profile == "github-copilot-chat-v1"
    )


def _has_edit_window(user: str) -> bool:
    # promptCrafting.ts:462-470 emits whole marker lines. Scan each area separately;
    # copies in the file or in other context must not invalidate a later real window.
    order = (
        "area_around_code_to_edit",
        "code_to_edit",
        "/code_to_edit",
        "/area_around_code_to_edit",
    )
    next_marker = 0
    for marker in _WINDOW_MARKERS.finditer(user):
        if marker[1] == order[next_marker]:
            next_marker += 1
            if next_marker == len(order):
                return True
        elif marker[1] == "/area_around_code_to_edit":
            next_marker = 0
    return False


def validate_nes_body(payload: object) -> None:
    """Narrow proxy Chat to native next-edit before any general Chat/tool projection."""
    required = {"model", "messages", "stream", "n", "temperature", "top_p"}
    if (
        not isinstance(payload, dict)
        or not required <= payload.keys()
        or payload.keys() - required - {"prediction", "max_tokens"}
        or payload["model"] != NES_MODEL
        or payload["stream"] is not True
        or payload["n"] != 1
        or payload["temperature"] != 0
        or payload["top_p"] != 1
    ):
        raise GatewayPolicyError("unsupported_feature")
    # chatMLFetcher adds max_tokens when prediction is absent. If the supplied
    # prediction was empty, the serializer removes it without adding max_tokens.
    if "max_tokens" in payload and ("prediction" in payload or payload["max_tokens"] != 4096):
        raise GatewayPolicyError("unsupported_feature")
    match payload["messages"]:
        case [
            {"role": "system", "content": str(system), **system_extra},
            {"role": "user", "content": str(user), **user_extra},
        ] if (
            not system_extra
            and not user_extra
            and system == _XTAB_SYSTEM
            and _has_edit_window(user)
        ):
            return
    raise GatewayPolicyError("unsupported_feature")
