"""The real Index executable with isolated databases and a loopback Hub double."""

import json
import os
import subprocess
import sys
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest
from weaviate import WeaviateClient

from coffee_curator.ingestion import transform
from coffee_curator.ingestion.adapters import postgres
from coffee_curator.ingestion.adapters.weaviate import ALIAS
from coffee_curator.ingestion.documents import build
from tests.fixtures.postgres import Database, stored_rows
from tests.fixtures.snapshots import SnapshotFactory


@pytest.fixture
def local_hub(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[list[str]]]:
    batches: list[list[str]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            assert self.path == "/v1/embeddings"
            assert self.headers["Authorization"] == "Bearer test-local-key"
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert request["model"] == "bge-m3"
            inputs = request["input"]
            assert isinstance(inputs, list)
            batches.append(inputs)
            self.send_response(200)
            self.end_headers()
            data = [
                {
                    "index": idx,
                    "embedding": [float(len(batches)), float(idx + 1)] + [0.0] * 1022,
                }
                for idx in range(len(inputs))
            ]
            self.wfile.write(json.dumps({"data": data}).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        monkeypatch.setenv("HUB_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
        monkeypatch.setenv("HUB_EMBEDDING_MODEL", "bge-m3")
        monkeypatch.setenv("HUB_API_KEY", "test-local-key")
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield batches
        finally:
            server.shutdown()
            worker.join()


def test_index_cli_rebuilds_from_postgres_alone_including_sparse_products(
    cli_root: Path,
    database: Database,
    vector_db: WeaviateClient,
    local_hub: list[list[str]],
    snapshot_factory: SnapshotFactory,
) -> None:
    snapshot = snapshot_factory(
        [{"code": "sparse"}, {"code": "full", "detail": {"story": ["First", "Second"]}}]
    )
    result = transform.run(snapshot, cli_root)
    assert result.replaced, result.failures
    before = stored_rows(database)
    docs = [build(p) for p in postgres.read_products()]
    assert len(docs) == 2
    assert "First\nSecond" in docs[0].text
    executable = Path(sys.executable).with_name(
        "coffee-curator.exe" if os.name == "win32" else "coffee-curator"
    )
    for _ in range(2):
        output = subprocess.run(
            [str(executable), "index"],
            cwd=cli_root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=40,
            check=False,
        )
        assert output.returncode == 0, output.stderr
        assert "Index: replaced" in output.stdout
        assert "batches: 1" in output.stdout
        assert "test-local-key" not in output.stderr + output.stdout
        assert stored_rows(database) == before
        stored = list(vector_db.collections.use(ALIAS).iterator(include_vector=True))
        assert len(stored) == 2
        assert {o.uuid: o.properties["text"] for o in stored} == {
            d.id: d.text for d in docs
        }
    assert local_hub == [[d.text for d in docs], [d.text for d in docs]]
