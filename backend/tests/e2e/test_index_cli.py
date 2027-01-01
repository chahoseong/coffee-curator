"""The real Index executable with isolated databases and a loopback Hub double."""

import os
import subprocess
import sys
from pathlib import Path

from weaviate import WeaviateClient

from coffee_curator.ingestion import transform
from coffee_curator.ingestion.adapters import postgres
from coffee_curator.ingestion.adapters.weaviate import ALIAS
from coffee_curator.ingestion.documents import build
from tests.fixtures.hub import LocalHub
from tests.fixtures.postgres import Database, stored_rows
from tests.fixtures.snapshots import SnapshotFactory


def test_index_cli_rebuilds_from_postgres_alone_including_sparse_products(
    cli_root: Path,
    database: Database,
    vector_db: WeaviateClient,
    local_hub: LocalHub,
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
    assert local_hub.batches == [[d.text for d in docs], [d.text for d in docs]]
