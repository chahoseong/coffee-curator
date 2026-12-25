import json
from collections import Counter
from email.message import Message
from pathlib import Path
from urllib.error import HTTPError

import pytest

from coffee_curator.ingestion import collect, snapshots, unspecialty
from tests.fixtures.http_source import BLEND, CATALOG, SINGLE, UnspecialtyHTTP


def test_two_listings_share_one_download_but_retain_both_references(
    tmp_path: Path, catalog_api: UnspecialtyHTTP
) -> None:
    result = collect.run(tmp_path)

    assert result.failure is None
    assert catalog_api.requests[0] == CATALOG
    assert Counter(catalog_api.requests) == {CATALOG: 1, BLEND: 1, SINGLE: 1}
    inspected = snapshots.inspect(tmp_path, result.snapshot.id)
    assert inspected.status == "complete"
    assert inspected.warnings == ()
    blend = next(item for item in inspected.categories if item.slug == "blend")
    assert [ref.product_no for ref in blend.references] == [101, 102]


def test_inspected_files_contain_the_exact_catalog_and_detail_bytes(
    tmp_path: Path, catalog_api: UnspecialtyHTTP
) -> None:
    result = collect.run(tmp_path)

    directory = result.snapshot.path
    assert (directory / "catalog.json").read_bytes() == catalog_api.replies[CATALOG]
    inspected = snapshots.inspect(tmp_path, result.snapshot.id)
    assert inspected.status == "complete"
    assert {item.url for item in inspected.categories} == {BLEND, SINGLE}
    for item in inspected.categories:
        assert item.resource is not None
        assert (directory / item.resource.path).read_bytes() == catalog_api.replies[
            item.url
        ]


def test_a_missing_detail_is_reported_once_and_the_next_category_is_preserved(
    tmp_path: Path, catalog_api: UnspecialtyHTTP
) -> None:
    catalog_api.replies[BLEND] = HTTPError(BLEND, 404, "Not found", Message(), None)

    result = collect.run(tmp_path)

    assert result.failure is None
    assert catalog_api.requests == [CATALOG, BLEND, SINGLE]
    inspected = snapshots.inspect(tmp_path, result.snapshot.id)
    assert inspected.status == "incomplete"
    by_category = {entry.slug: entry for entry in inspected.categories}
    assert by_category["blend"].failure == snapshots.Failure(
        "external_dependency", "http_error", 1, 404
    )
    assert by_category["blend"].resource is None
    saved = by_category["single-origin"].resource
    assert saved is not None
    assert list((result.snapshot.path / "categories").iterdir()) == [
        result.snapshot.path / saved.path
    ]
    assert (result.snapshot.path / saved.path).read_bytes() == catalog_api.replies[
        SINGLE
    ]


@pytest.mark.parametrize(
    "catalog",
    [b"not JSON", b'{"products": []}'],
    ids=["invalid-json", "missing-sources"],
)
def test_an_unusable_catalog_stops_collection_before_detail_requests(
    catalog: bytes, tmp_path: Path, catalog_api: UnspecialtyHTTP
) -> None:
    catalog_api.replies[CATALOG] = catalog

    result = collect.run(tmp_path)

    assert result.failure is not None
    assert result.failure.kind == "data"
    assert catalog_api.requests == [CATALOG]
    assert snapshots.inspect(tmp_path, result.snapshot.id).status == "unfinished"


def test_an_unsafe_reference_is_reported_without_fetching_it_or_losing_valid_references(
    tmp_path: Path, catalog_api: UnspecialtyHTTP
) -> None:
    catalog = catalog_api.replies[CATALOG]
    assert isinstance(catalog, bytes)
    data = json.loads(catalog)
    data["sources"][0]["categories"].insert(
        0, {"slug": "blend", "file": BLEND + "?secret=value"}
    )
    catalog_api.replies[CATALOG] = json.dumps(data).encode()

    result = collect.run(tmp_path)

    assert catalog_api.requests[0] == CATALOG
    assert Counter(catalog_api.requests) == {CATALOG: 1, BLEND: 1, SINGLE: 1}
    inspected = snapshots.inspect(tmp_path, result.snapshot.id)
    assert inspected.status == "incomplete"
    assert inspected.catalog_issues == (
        unspecialty.CatalogIssue(
            "sources[0].categories[0]", "invalid_category_reference"
        ),
    )


def test_product_count_drift_is_a_warning_when_all_category_files_are_saved(
    tmp_path: Path, catalog_api: UnspecialtyHTTP
) -> None:
    catalog_api.replies[BLEND] = b'{"category": "blend", "products": [{}]}'

    result = collect.run(tmp_path)

    inspected = snapshots.inspect(tmp_path, result.snapshot.id)
    assert inspected.status == "complete"
    assert inspected.warnings == (snapshots.CountWarning("blend", 2, 1),)


def test_interruption_keeps_the_first_download_but_leaves_the_snapshot_unfinished(
    tmp_path: Path, catalog_api: UnspecialtyHTTP
) -> None:
    catalog_api.replies[SINGLE] = KeyboardInterrupt()

    result = collect.run(tmp_path)

    assert result.failure == snapshots.Failure("interrupted", "collection_interrupted")
    (saved,) = (result.snapshot.path / "categories").glob("*.json")
    assert saved.read_bytes() == catalog_api.replies[BLEND]
    assert not (result.snapshot.path / "manifest.json").exists()
    assert snapshots.inspect(tmp_path, result.snapshot.id).status == "unfinished"


def test_failed_manifest_publication_leaves_only_a_draft_and_saved_originals(
    tmp_path: Path, catalog_api: UnspecialtyHTTP, monkeypatch: pytest.MonkeyPatch
) -> None:
    rename = Path.rename

    def refuse_manifest(path: Path, target: Path | str) -> Path:
        if path.is_relative_to(tmp_path) and Path(target).name == "manifest.json":
            raise PermissionError("Cannot publish the manifest")
        return rename(path, target)

    with monkeypatch.context() as filesystem:
        filesystem.setattr(Path, "rename", refuse_manifest)
        result = collect.run(tmp_path)

    assert result.failure == snapshots.Failure(
        "external_dependency", "snapshot_io_error"
    )
    assert (result.snapshot.path / "manifest.json.tmp").is_file()
    assert not (result.snapshot.path / "manifest.json").exists()
    saved = {
        path.read_bytes()
        for path in (result.snapshot.path / "categories").glob("*.json")
    }
    assert saved == {catalog_api.replies[BLEND], catalog_api.replies[SINGLE]}
    assert snapshots.inspect(tmp_path, result.snapshot.id).status == "unfinished"
