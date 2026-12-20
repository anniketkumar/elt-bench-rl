"""Basic-auth front for Airbyte 2.x.

ELT-Bench, its Terraform provider pin (airbytehq/airbyte 0.6.5), its job checker
and this repo's grader all log in to Airbyte with a username and password. Airbyte
2.x (the default of current abctl releases) only accepts bearer tokens. This proxy
sits in front of Airbyte, drops whatever Authorization header a client sends, and
adds a token it gets from the instance's client credentials. It refreshes the token
before it expires, and once more if Airbyte answers 401.

Airbyte 2.x also refuses the config API's `workspaces/list`, which ELT-Bench's
setup script calls first; the proxy answers it from the public API instead.

Run it on the kind network, next to Airbyte (see README, "Airbyte 2.x"):

    AIRBYTE_UPSTREAM      Airbyte URL, default http://airbyte-abctl-control-plane:80
    AIRBYTE_CLIENT_ID     from the airbyte-auth-secrets secret (instance-admin-client-id)
    AIRBYTE_CLIENT_SECRET (instance-admin-client-secret)
    PROXY_PORT            default 8080

Only the standard library is used, so any python image can run it.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

logger = logging.getLogger("airbyte_proxy")

# Headers that describe one hop, or that we set ourselves.
_SKIP_REQUEST = {
    "host",
    "authorization",
    "connection",
    "content-length",
    "accept-encoding",
    "keep-alive",
    "proxy-connection",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}
_SKIP_RESPONSE = {
    "connection",
    "content-length",
    "content-encoding",
    "keep-alive",
    "transfer-encoding",
    "trailer",
    "upgrade",
}


class TokenSource:
    """Client-credentials token for Airbyte, refreshed a minute before it expires."""

    def __init__(self, upstream: str, client_id: str, client_secret: str, timeout: float = 60):
        self.url = upstream.rstrip("/") + "/api/v1/applications/token"
        self.body = json.dumps(
            {
                "client_id": client_id,
                "client_secret": client_secret,
                "grant-type": "client_credentials",
            }
        ).encode()
        self.timeout = timeout
        self._lock = threading.Lock()
        self._token: str | None = None
        self._expires = 0.0

    def get(self, force: bool = False) -> str:
        with self._lock:
            if force or self._token is None or time.time() > self._expires - 60:
                self._token, self._expires = self._fetch()
            return self._token

    def _fetch(self) -> tuple[str, float]:
        request = urllib.request.Request(
            self.url, self.body, {"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            token = json.loads(response.read())["access_token"]
        return token, _expiry(token)


def _expiry(token: str) -> float:
    """`exp` of a JWT; five minutes from now if it has none or can't be read."""
    try:
        payload = token.split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
        return float(claims["exp"])
    except (IndexError, KeyError, TypeError, ValueError):
        return time.time() + 300


class Upstream:
    def __init__(self, base: str, tokens: TokenSource, timeout: float = 300):
        self.base = base.rstrip("/")
        self.tokens = tokens
        self.timeout = timeout

    def send(self, method: str, path: str, headers: dict[str, str], body: bytes | None):
        """Forward one request; returns (status, headers, body)."""
        for attempt in range(2):
            token = self.tokens.get(force=attempt > 0)
            request = urllib.request.Request(
                self.base + path,
                body,
                {**headers, "Authorization": f"Bearer {token}"},
                method=method,
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return response.status, response.getheaders(), response.read()
            except urllib.error.HTTPError as exc:
                if exc.code == 401 and attempt == 0:
                    continue
                return exc.code, exc.headers.items(), exc.read()
        raise AssertionError("unreachable")

    def workspaces(self) -> list[dict]:
        out, offset = [], 0
        while True:
            status, _, raw = self.send(
                "GET",
                f"/api/public/v1/workspaces?limit=100&offset={offset}",
                {"Accept": "application/json"},
                None,
            )
            if status != 200:
                raise RuntimeError(f"public workspaces API returned {status}")
            page = json.loads(raw).get("data", [])
            out.extend(page)
            if len(page) < 100:
                return out
            offset += 100


def make_handler(upstream: Upstream):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _forward(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else None
            path = self.path.split("?")[0].rstrip("/")
            try:
                if self.command == "POST" and path == "/api/v1/workspaces/list":
                    workspaces = [
                        {"workspaceId": w["workspaceId"], "name": w.get("name", "")}
                        for w in upstream.workspaces()
                    ]
                    status, headers = 200, [("Content-Type", "application/json")]
                    raw = json.dumps({"workspaces": workspaces}).encode()
                else:
                    headers = {k: v for k, v in self.headers.items() if k.lower() not in _SKIP_REQUEST}
                    status, headers, raw = upstream.send(self.command, self.path, headers, body)
            except Exception as exc:  # upstream down, bad credentials, ...
                logger.warning("%s %s failed: %s", self.command, self.path, exc)
                status, headers = 502, [("Content-Type", "text/plain")]
                raw = f"airbyte proxy: {type(exc).__name__}".encode()
            self.send_response(status)
            for key, value in headers:
                if key.lower() not in _SKIP_RESPONSE:
                    self.send_header(key, value)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(raw)

        do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = do_HEAD = _forward

        def log_message(self, fmt, *args):
            logger.info("%s %s", self.address_string(), fmt % args)

    return Handler


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    base = os.environ.get("AIRBYTE_UPSTREAM", "http://airbyte-abctl-control-plane:80")
    tokens = TokenSource(base, os.environ["AIRBYTE_CLIENT_ID"], os.environ["AIRBYTE_CLIENT_SECRET"])
    tokens.get()  # fail at start, not on the first request, if the credentials are wrong
    port = int(os.environ.get("PROXY_PORT", "8080"))
    server = ThreadingHTTPServer(("0.0.0.0", port), make_handler(Upstream(base, tokens)))
    logger.info("forwarding :%d -> %s", port, base)
    server.serve_forever()


if __name__ == "__main__":
    main()
