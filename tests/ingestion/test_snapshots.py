import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from coffee_curator.ingestion import collect, snapshots


def test_repeated_runs_publish_separate_snapshots_without_changing_previous_bytes(
    tmp_path: Path, source_request: Mock
) -> None:
    first = collect.run(tmp_path)
    original = {
        path.relative_to(first.snapshot.path): path.read_bytes()
        for path in first.snapshot.path.rglob("*.json")
    }

    second = collect.run(tmp_path)

    assert first.snapshot.id != second.snapshot.id
    assert {
        path.relative_to(first.snapshot.path): path.read_bytes()
        for path in first.snapshot.path.rglob("*.json")
    } == original
    assert snapshots.inspect(tmp_path, first.snapshot.id).status == "complete"
    assert snapshots.inspect(tmp_path, second.snapshot.id).status == "complete"


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        ("missing_file", "unreadable_resource"),
        ("changed_bytes", "digest_mismatch"),
        ("missing_entry", "category_coverage_mismatch"),
        ("changed_status", "manifest_result_mismatch"),
    ],
)
def test_inspection_rejects_snapshots_with_inconsistent_metadata_or_originals(
    damage: str, reason: str, tmp_path: Path, source_request: Mock
) -> None:
    result = collect.run(tmp_path)
    resource = result.snapshot.path / "categories/001.json"
    manifest = result.snapshot.path / "manifest.json"
    if damage == "missing_file":
        resource.unlink()
    elif damage == "changed_bytes":
        original = resource.read_bytes()
        resource.write_bytes(original.replace(b"blend", b"blEnd", 1))
        assert resource.stat().st_size == len(original)
    else:
        data = json.loads(manifest.read_bytes())
        if damage == "missing_entry":
            data["categories"].pop()
        else:
            data["status"] = "incomplete"
        manifest.write_text(json.dumps(data), encoding="utf-8")

    inspected = snapshots.inspect(tmp_path, result.snapshot.id)

    assert inspected.status == "invalid"
    assert inspected.problem is not None
    assert inspected.problem.startswith(reason)
