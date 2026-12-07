"""Operation limits for the fixed Copilot suggestion origins, separate from API origins."""

from agentgateway_extproc.models.exceptions import GatewayPolicyError

SUGGESTION_HOSTS = frozenset(
    {
        "copilot-proxy.githubusercontent.com",
        "proxy.business.githubcopilot.com",
        "proxy.individual.githubcopilot.com",
    }
)
NES_MODEL = "copilot-nes-oct"
# vscode-copilot-chat 5863f5a: the paid OCT default uses the Xtab275 prompting strategy.
_XTAB_SYSTEM = (
    "Predict the next code edit based on user context, following Microsoft content policies "
    "and avoiding copyright violations. If a request may breach guidelines, reply: "
    '"Sorry, I can\'t assist with that."'
)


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
            and "\n<|code_to_edit|>\n" in user
            and "\n<|/code_to_edit|>\n" in user
        ):
            return
    raise GatewayPolicyError("unsupported_feature")
