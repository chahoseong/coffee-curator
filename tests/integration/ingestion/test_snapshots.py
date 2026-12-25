import json
import re
from collections.abc import Callable
from pathlib import Path

import pytest

from coffee_curator.ingestion import collect, snapshots
from tests.fixtures.http_source import UnspecialtyHTTP


def json_files(directory: Path) -> dict[Path, bytes]:
    return {
        path.relative_to(directory): path.read_bytes()
        for path in directory.rglob("*.json")
    }


def test_collecting_again_creates_a_second_complete_snapshot_without_rewriting_the_first(
    tmp_path: Path, catalog_api: UnspecialtyHTTP
) -> None:
    first = collect.run(tmp_path).snapshot
    original = json_files(first.path)

    second = collect.run(tmp_path).snapshot

    assert first.id != second.id
    assert json_files(first.path) == original
    assert snapshots.inspect(tmp_path, first.id).status == "complete"
    assert snapshots.inspect(tmp_path, second.id).status == "complete"


def saved_detail(directory: Path) -> Path:
    inspected = snapshots.inspect(directory.parent, directory.name)
    resource = inspected.categories[0].resource
    assert resource is not None
    return directory / resource.path


def missing_file(directory: Path) -> None:
    saved_detail(directory).unlink()


def different_bytes_of_same_size(directory: Path) -> None:
    original = saved_detail(directory)
    body = original.read_bytes()
    # Change a letter's case so the JSON remains readable and the size stays fixed.
    changed = re.sub(rb"[a-z]", lambda match: match[0].upper(), body, count=1)
    assert changed != body
    original.write_bytes(changed)
    assert original.stat().st_size == len(body)


def omitted_category(directory: Path) -> None:
    manifest = directory / "manifest.json"
    data = json.loads(manifest.read_bytes())
    data["categories"].pop()
    manifest.write_text(json.dumps(data), encoding="utf-8")


def false_incomplete_status(directory: Path) -> None:
    manifest = directory / "manifest.json"
    data = json.loads(manifest.read_bytes())
    data["status"] = "incomplete"
    manifest.write_text(json.dumps(data), encoding="utf-8")


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        (missing_file, "unreadable_resource"),
        (different_bytes_of_same_size, "digest_mismatch"),
        (omitted_category, "category_coverage_mismatch"),
        (false_incomplete_status, "manifest_result_mismatch"),
    ],
)
def test_offline_inspection_rejects_inconsistent_originals_and_metadata_with_a_reason(
    damage: Callable[[Path], None],
    reason: str,
    tmp_path: Path,
    catalog_api: UnspecialtyHTTP,
) -> None:
    snapshot = collect.run(tmp_path).snapshot
    damage(snapshot.path)

    inspected = snapshots.inspect(tmp_path, snapshot.id)

    assert inspected.status == "invalid"
    assert inspected.problem is not None
    assert inspected.problem.split(":", 1)[0] == reason


@pytest.mark.parametrize("resource_kind", ["catalog", "category"])
def test_a_changed_resource_is_rejected_even_if_inspection_already_succeeded(
    resource_kind: str, tmp_path: Path, catalog_api: UnspecialtyHTTP
) -> None:
    snapshot = collect.run(tmp_path).snapshot
    inspected = snapshots.inspect(tmp_path, snapshot.id)
    assert inspected.status == "complete"
    resource = (
        inspected.catalog
        if resource_kind == "catalog"
        else inspected.categories[0].resource
    )
    assert resource is not None

    path = snapshot.path / resource.path
    path.write_bytes(path.read_bytes() + b"\n")

    with pytest.raises(snapshots.ReadError) as caught:
        if resource_kind == "catalog":
            snapshots.read_catalog(snapshot.path, inspected)
        else:
            list(snapshots.read_categories(snapshot.path, inspected))

    assert caught.value.path == resource.path
    assert caught.value.reason == "file_changed_after_inspection"
