"""Only the model provider is simulated on the recommendation HTTP path."""

import json
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from tests.fixtures.hub import LocalHub


@pytest.fixture
def local_hub(monkeypatch: pytest.MonkeyPatch) -> Iterator[LocalHub]:
    hub = LocalHub()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.headers.get("Authorization") != "Bearer test-local-key":
                self.send_error(401)
                return
            try:
                reply = hub.respond(self.path, body)
            except (ValueError, KeyError, IndexError) as exc:
                self.send_error(400, explain=str(exc))
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        monkeypatch.setenv("HUB_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
        monkeypatch.setenv("HUB_EMBEDDING_MODEL", "bge-m3")
        monkeypatch.setenv("HUB_CHAT_MODEL", "local-chat")
        monkeypatch.setenv("HUB_API_KEY", "test-local-key")
        worker = Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        worker.start()
        try:
            yield hub
        finally:
            server.shutdown()
            worker.join()
