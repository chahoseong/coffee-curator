import json
from pathlib import Path

from coffee_curator.ingestion import collect
from coffee_curator.ingestion.adapters import snapshots
from tests.fixtures.http_source import UnspecialtyHTTP


def _json_files(directory: Path) -> dict[Path, bytes]:
    return {
        path.relative_to(directory): path.read_bytes()
        for path in directory.rglob("*.json")
    }


def test_collecting_again_creates_a_new_snapshot_without_modifying_the_previous_one(
    tmp_path: Path, catalog_api: UnspecialtyHTTP
) -> None:
    first = collect.run(tmp_path).snapshot
    original = _json_files(first.path)

    second = collect.run(tmp_path).snapshot

    assert first.id != second.id
    assert _json_files(first.path) == original
    assert snapshots.inspect(tmp_path, first.id).status == "complete"
    assert snapshots.inspect(tmp_path, second.id).status == "complete"


def test_missing_category_file_marks_snapshot_invalid(
    tmp_path: Path, catalog_api: UnspecialtyHTTP
) -> None:
    snapshot = collect.run(tmp_path).snapshot
    inspected = snapshots.inspect(tmp_path, snapshot.id)
    resource = inspected.categories[0].resource
    assert resource is not None
    (snapshot.path / resource.path).unlink()

    damaged = snapshots.inspect(tmp_path, snapshot.id)

    assert damaged.status == "invalid"
    assert damaged.problem is not None
    assert damaged.problem.startswith("missing_resource:")


def test_status_mismatch_in_manifest_marks_snapshot_invalid(
    tmp_path: Path, catalog_api: UnspecialtyHTTP
) -> None:
    snapshot = collect.run(tmp_path).snapshot
    manifest = snapshot.path / "manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["status"] = "incomplete"
    manifest.write_text(json.dumps(data), encoding="utf-8")

    damaged = snapshots.inspect(tmp_path, snapshot.id)

    assert damaged.status == "invalid"
    assert damaged.problem == "manifest_status_mismatch"
