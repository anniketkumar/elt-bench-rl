"""scripts/airbyte_proxy.py against a fake Airbyte 2.x that only takes bearer tokens."""

import base64
import importlib.util
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from elt_bench_rl.env import _fill_airbyte

_spec = importlib.util.spec_from_file_location(
    "airbyte_proxy", Path(__file__).parents[1] / "scripts" / "airbyte_proxy.py"
)
proxy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(proxy)


def _jwt(n: int, ttl: float) -> str:
    claims = base64.urlsafe_b64encode(json.dumps({"exp": time.time() + ttl}).encode()).decode()
    return f"h.{claims.rstrip('=')}.tok{n}"


class FakeAirbyte:
    """Issues tokens, rejects everything else unless it carries the current one."""

    def __init__(self, ttl: float = 3600):
        self.ttl = ttl
        self.issued = 0
        self.valid: set[str] = set()
        self.seen: list[tuple[str, str, bytes, str | None]] = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def _reply(self, status, body):
                raw = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _handle(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                if self.path == "/api/v1/applications/token":
                    req = json.loads(body)
                    if (req["client_id"], req["client_secret"]) != ("cid", "secret"):
                        return self._reply(401, {})
                    fake.issued += 1
                    token = _jwt(fake.issued, fake.ttl)
                    fake.valid = {token}
                    return self._reply(200, {"access_token": token})
                auth = self.headers.get("Authorization", "")
                fake.seen.append((self.command, self.path, body, self.headers.get("Host")))
                if auth.removeprefix("Bearer ") not in fake.valid:
                    return self._reply(401, {"message": "Unauthorized"})
                if self.path == "/api/v1/workspaces/list":
                    return self._reply(403, {"message": "Forbidden"})
                if self.path.startswith("/api/public/v1/workspaces"):
                    return self._reply(200, {"data": [{"workspaceId": "ws-1", "name": "Default"}]})
                if self.path == "/api/public/v1/missing":
                    return self._reply(404, {"message": "nope"})
                return self._reply(200, {"method": self.command, "path": self.path, "body": body.decode()})

            do_GET = do_POST = do_DELETE = do_PATCH = _handle

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def stack():
    fake = FakeAirbyte()
    tokens = proxy.TokenSource(fake.url, "cid", "secret")
    front = ThreadingHTTPServer(("127.0.0.1", 0), proxy.make_handler(proxy.Upstream(fake.url, tokens)))
    threading.Thread(target=front.serve_forever, daemon=True).start()
    yield fake, tokens, f"http://127.0.0.1:{front.server_address[1]}"
    front.shutdown()
    fake.server.shutdown()


def _call(url, method="GET", body=None, basic=("user@example.com", "pw")):
    headers = {"Content-Type": "application/json"}
    if basic:
        headers["Authorization"] = "Basic " + base64.b64encode(":".join(basic).encode()).decode()
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data, headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def test_basic_auth_clients_get_through(stack):
    fake, _, url = stack
    status, body = _call(url + "/api/public/v1/connections?workspaceIds=ws-1")
    assert status == 200 and body["path"] == "/api/public/v1/connections?workspaceIds=ws-1"
    status, body = _call(url + "/api/v1/sources/list", "POST", {"workspaceId": "ws-1"})
    assert status == 200 and json.loads(body["body"]) == {"workspaceId": "ws-1"}
    status, body = _call(url + "/api/public/v1/sources/s1", "DELETE", basic=None)
    assert status == 200 and body["method"] == "DELETE"
    assert fake.issued == 1  # one token, reused


def test_workspaces_list_is_answered_from_the_public_api(stack):
    _, _, url = stack
    status, body = _call(url + "/api/v1/workspaces/list", "POST", {})
    assert status == 200
    assert body == {"workspaces": [{"workspaceId": "ws-1", "name": "Default"}]}


def test_upstream_errors_pass_through(stack):
    _, _, url = stack
    assert _call(url + "/api/public/v1/missing") == (404, {"message": "nope"})


def test_revoked_token_is_refreshed_once(stack):
    fake, _, url = stack
    _call(url + "/api/public/v1/a")
    fake.valid = set()  # Airbyte restarted, say
    status, _ = _call(url + "/api/public/v1/b")
    assert status == 200 and fake.issued == 2


def test_token_is_refreshed_before_it_expires():
    fake = FakeAirbyte(ttl=30)  # inside the one-minute margin
    tokens = proxy.TokenSource(fake.url, "cid", "secret")
    first = tokens.get()
    assert tokens.get() != first and fake.issued == 2
    fake.server.shutdown()


def test_bad_client_credentials_fail_loudly():
    fake = FakeAirbyte()
    with pytest.raises(urllib.error.HTTPError):
        proxy.TokenSource(fake.url, "cid", "wrong").get()
    fake.server.shutdown()


def test_agent_config_can_point_at_the_proxy():
    config = {"Airbyte": {"config": {"server_url": "http://airbyte-abctl-control-plane:80/api/public/v1/"}}}
    creds = {"username": "u", "password": "p", "workspace_id": "ws-1"}
    kept = _fill_airbyte(config, creds)["Airbyte"]["config"]
    assert kept["server_url"].startswith("http://airbyte-abctl-control-plane")
    moved = _fill_airbyte(config, creds, "http://airbyte-proxy:8080/api/public/v1/")["Airbyte"]["config"]
    assert moved["server_url"] == "http://airbyte-proxy:8080/api/public/v1/"
    assert moved["username"] == "u" and config["Airbyte"]["config"]["server_url"] != moved["server_url"]
