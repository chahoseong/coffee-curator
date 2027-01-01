import json
from collections import Counter
from pathlib import Path

import httpx2
import pytest

from coffee_curator import cli
from coffee_curator.ingestion import collect
from coffee_curator.ingestion.adapters import snapshots
from coffee_curator.ingestion.unspecialty.client import CatalogIssue
from tests.fixtures.http_source import BLEND, CATALOG, SINGLE, UnspecialtyHTTP


def test_two_listings_share_one_download_and_retain_both_references(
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


def test_saved_files_contain_the_exact_catalog_and_detail_bytes(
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


def test_missing_detail_records_failure_and_preserves_other_categories(
    tmp_path: Path, catalog_api: UnspecialtyHTTP
) -> None:
    catalog_api.replies[BLEND] = httpx2.Response(404, text="Not found")

    result = collect.run(tmp_path)

    assert result.failure is None
    assert catalog_api.requests == [CATALOG, BLEND, SINGLE]
    inspected = snapshots.inspect(tmp_path, result.snapshot.id)
    assert inspected.status == "incomplete"
    by_category = {entry.slug: entry for entry in inspected.categories}
    assert by_category["blend"].failure == snapshots.Failure(
        "external_dependency", "http_error", 404
    )
    saved = by_category["single-origin"].resource
    assert saved is not None
    assert (result.snapshot.path / saved.path).read_bytes() == catalog_api.replies[
        SINGLE
    ]


@pytest.mark.parametrize(
    "catalog",
    [b"not JSON", b'{"products": []}'],
    ids=["invalid-json", "missing-sources"],
)
def test_unusable_catalog_stops_collection_before_detail_requests(
    catalog: bytes, tmp_path: Path, catalog_api: UnspecialtyHTTP
) -> None:
    catalog_api.replies[CATALOG] = catalog

    result = collect.run(tmp_path)

    assert result.failure is not None
    assert result.failure.kind == "data"
    assert catalog_api.requests == [CATALOG]
    assert snapshots.inspect(tmp_path, result.snapshot.id).status == "unfinished"


def test_invalid_reference_is_reported_without_fetching_it(
    tmp_path: Path, catalog_api: UnspecialtyHTTP
) -> None:
    catalog = catalog_api.replies[CATALOG]
    assert isinstance(catalog, bytes)
    data = json.loads(catalog)
    data["sources"][0]["categories"].insert(
        0, {"slug": "blend", "file": BLEND + "?unexpected=1"}
    )
    catalog_api.replies[CATALOG] = json.dumps(data).encode()

    result = collect.run(tmp_path)

    assert Counter(catalog_api.requests) == {CATALOG: 1, BLEND: 1, SINGLE: 1}
    inspected = snapshots.inspect(tmp_path, result.snapshot.id)
    assert inspected.status == "incomplete"
    assert inspected.catalog_issues == (
        CatalogIssue("sources[0].categories[0]", "invalid_category_reference"),
    )


def test_product_count_drift_is_recorded_as_warning(
    tmp_path: Path, catalog_api: UnspecialtyHTTP
) -> None:
    catalog_api.replies[BLEND] = b'{"category": "blend", "products": [{}]}'

    result = collect.run(tmp_path)

    inspected = snapshots.inspect(tmp_path, result.snapshot.id)
    assert inspected.status == "complete"
    assert inspected.warnings == (snapshots.CountWarning("blend", 2, 1),)


def test_interruption_leaves_snapshot_unfinished(
    tmp_path: Path, catalog_api: UnspecialtyHTTP
) -> None:
    catalog_api.replies[SINGLE] = KeyboardInterrupt()

    result = collect.run(tmp_path)

    assert result.failure == snapshots.Failure("interrupted", "collection_interrupted")
    assert not (result.snapshot.path / "manifest.json").exists()
    assert snapshots.inspect(tmp_path, result.snapshot.id).status == "unfinished"


def test_cli_collect_and_offline_inspect_report_the_same_ready_snapshot(
    tmp_path: Path, catalog_api: UnspecialtyHTTP, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["collect", "--snapshot-root", str(tmp_path)]) == 0
    collected = capsys.readouterr()
    (snapshot,) = tmp_path.iterdir()
    assert f"Snapshot ID: {snapshot.name}" in collected.out
    assert "Status: complete" in collected.out
    assert "Ready for further processing: yes" in collected.out

    catalog_api.requests.clear()
    catalog_api.replies.clear()
    status = cli.main(
        ["snapshot", "inspect", snapshot.name, "--snapshot-root", str(tmp_path)]
    )

    assert status == 0
    assert catalog_api.requests == []
    assert capsys.readouterr().out == collected.out


def test_cli_collect_logs_share_snapshot_id_as_run_id(
    tmp_path: Path, catalog_api: UnspecialtyHTTP, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["collect", "--snapshot-root", str(tmp_path)]) == 0

    captured = capsys.readouterr()
    (snapshot,) = tmp_path.iterdir()
    logs = [json.loads(line) for line in captured.err.splitlines()]
    assert {event["run_id"] for event in logs} == {snapshot.name}
    assert all(
        event["timestamp"] and event["level"] and event["module"] for event in logs
    )
