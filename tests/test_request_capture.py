import json

import pytest

from agentgateway_extproc.lib.request_capture import _body


@pytest.mark.parametrize(
    "text",
    [
        "Cookie: sessionid=opaque-session-sentinel",
        "Set-Cookie: sessionid=opaque-session-sentinel; Secure",
        "-----BEGIN OPENSSH PRIVATE KEY-----\n"
        "synthetic-sentinel\n-----END OPENSSH PRIVATE KEY-----",
    ],
)
def test_embedded_credentials_masked_in_message_and_serialized_arguments(text):
    arguments = {"note": text, "operation": "preview"}
    body = {"messages": [{"content": text}], "arguments": json.dumps(arguments)}
    record = _body(json.dumps(body).encode(), True)
    assert record["body_state"] == "masked"
    assert "body_base64" not in record
    masked = record["body"]
    assert isinstance(masked, dict)
    assert masked["messages"] == [{"content": "[masked]"}]
    assert json.loads(masked["arguments"]) == {"note": "[masked]", "operation": "preview"}
