"""No test asks anything over TLS, and reading the list of trusted authorities takes half a second on Windows, for every client of httpx."""

import ssl

from httpx._transports import default


def trust_nobody(patch) -> None:
    patch.setattr(default, "create_ssl_context", lambda *_, **__: ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT))
