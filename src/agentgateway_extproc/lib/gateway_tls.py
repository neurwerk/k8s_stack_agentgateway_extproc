"""The two ingress listeners share one service identity and one gateway peer."""

import ssl
from pathlib import Path
from typing import cast

import grpc

_TLS = Path("/var/run/extproc/tls")
GATEWAY = "infra-agentgateway-extproc-client"


def grpc_credentials() -> grpc.ServerCredentials:
    """Require a certificate signed by the installation issuer."""
    return cast(
        grpc.ServerCredentials,
        grpc.ssl_server_credentials(
            [((_TLS / "tls.key").read_bytes(), (_TLS / "tls.crt").read_bytes())],
            root_certificates=(_TLS / "ca.crt").read_bytes(),
            require_client_auth=True,
        ),
    )


def websocket_context() -> ssl.SSLContext:
    """Authenticate the client before receiving a WebSocket handoff."""
    context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH, cafile=str(_TLS / "ca.crt"))
    context.verify_mode = ssl.CERT_REQUIRED
    context.load_cert_chain(_TLS / "tls.crt", _TLS / "tls.key")
    return context
