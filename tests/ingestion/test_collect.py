import json
from email.message import Message
from pathlib import Path
from unittest.mock import Mock, call
from urllib.error import HTTPError

import pytest

from coffee_curator.ingestion import collect, snapshots, unspecialty

_BLEND = f"{unspecialty.ORIGIN}/ai/products/blend.json"
_SINGLE = f"{unspecialty.ORIGIN}/ai/products/single-origin.json"


def test_collect_requests_shared_categories_once_and_saves_exact_response_bytes(
    tmp_path: Path,
    source_documents: dict[str, bytes | BaseException],
    source_request: Mock,
) -> None:
    result = collect.run(tmp_path)

    assert result.failure is None
    assert source_request.call_args_list == [
        call(unspecialty.CATALOG_URL),
        call(_BLEND),
        call(_SINGLE),
    ]
    assert (result.snapshot.path / "catalog.json").read_bytes() == source_documents[
        unspecialty.CATALOG_URL
    ]
    assert (
        result.snapshot.path / "categories/001.json"
    ).read_bytes() == source_documents[_BLEND]
    assert (
        result.snapshot.path / "categories/002.json"
    ).read_bytes() == source_documents[_SINGLE]
    verified = snapshots.inspect(tmp_path, result.snapshot.id)
    assert verified.status == "complete"
    assert [
        reference.product_no for reference in verified.categories[0].references
    ] == [101, 102]
    assert verified.warnings == ()
    assert source_request.call_count == 3


def test_collect_keeps_successful_files_and_records_failed_category_for_inspection(
    tmp_path: Path,
    source_documents: dict[str, bytes | BaseException],
    source_request: Mock,
) -> None:
    source_documents[_BLEND] = HTTPError(_BLEND, 404, "Not found", Message(), None)

    result = collect.run(tmp_path)

    assert result.failure is None
    assert source_request.call_args_list == [
        call(unspecialty.CATALOG_URL),
        call(_BLEND),
        call(_SINGLE),
    ]
    verified = snapshots.inspect(tmp_path, result.snapshot.id)
    assert verified.status == "incomplete"
    assert verified.categories[0].failure == snapshots.Failure(
        "external_dependency", "http_error", 1, 404
    )
    assert not (result.snapshot.path / "categories/001.json").exists()
    assert (
        result.snapshot.path / "categories/002.json"
    ).read_bytes() == source_documents[_SINGLE]


@pytest.mark.parametrize("catalog", [b"not JSON", b'{"products": []}'])
def test_collect_stops_when_catalog_cannot_identify_categories(
    catalog: bytes,
    tmp_path: Path,
    source_documents: dict[str, bytes | BaseException],
    source_request: Mock,
) -> None:
    source_documents[unspecialty.CATALOG_URL] = catalog

    result = collect.run(tmp_path)

    assert result.failure is not None
    assert result.failure.kind == "data"
    source_request.assert_called_once_with(unspecialty.CATALOG_URL)
    assert snapshots.inspect(tmp_path, result.snapshot.id).status == "unfinished"


def test_collect_records_unusable_reference_and_still_requests_valid_categories(
    tmp_path: Path,
    source_documents: dict[str, bytes | BaseException],
    source_request: Mock,
) -> None:
    catalog = source_documents[unspecialty.CATALOG_URL]
    assert isinstance(catalog, bytes)
    data = json.loads(catalog)
    data["sources"][0]["categories"].insert(
        0, {"slug": "blend", "file": _BLEND + "?secret=value"}
    )
    source_documents[unspecialty.CATALOG_URL] = json.dumps(data).encode()

    result = collect.run(tmp_path)

    assert source_request.call_args_list == [
        call(unspecialty.CATALOG_URL),
        call(_BLEND),
        call(_SINGLE),
    ]
    verified = snapshots.inspect(tmp_path, result.snapshot.id)
    assert verified.status == "incomplete"
    assert verified.catalog_issues == (
        unspecialty.CatalogIssue(
            "sources[0].categories[0]", "invalid_category_reference"
        ),
    )


def test_collect_warns_about_product_count_drift_without_discarding_complete_files(
    tmp_path: Path,
    source_documents: dict[str, bytes | BaseException],
    source_request: Mock,
) -> None:
    source_documents[_BLEND] = b'{"category": "blend", "products": [{}]}'

    result = collect.run(tmp_path)

    verified = snapshots.inspect(tmp_path, result.snapshot.id)
    assert verified.status == "complete"
    assert verified.warnings == (snapshots.CountWarning("blend", 2, 1),)


def test_interrupted_collect_preserves_saved_data_without_publishing_a_manifest(
    tmp_path: Path,
    source_documents: dict[str, bytes | BaseException],
    source_request: Mock,
) -> None:
    source_documents[_SINGLE] = KeyboardInterrupt()

    result = collect.run(tmp_path)

    assert result.failure == snapshots.Failure("interrupted", "collection_interrupted")
    assert (
        result.snapshot.path / "categories/001.json"
    ).read_bytes() == source_documents[_BLEND]
    assert not (result.snapshot.path / "manifest.json").exists()
    assert snapshots.inspect(tmp_path, result.snapshot.id).status == "unfinished"


def test_collect_cannot_publish_a_complete_snapshot_if_the_manifest_rename_fails(
    tmp_path: Path, source_request: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    rename = Mock(side_effect=PermissionError("the manifest cannot be renamed"))
    monkeypatch.setattr(Path, "rename", rename)

    result = collect.run(tmp_path)

    assert result.failure == snapshots.Failure(
        "external_dependency", "snapshot_io_error"
    )
    assert (result.snapshot.path / "manifest.json.tmp").exists()
    assert (result.snapshot.path / "categories/002.json").exists()
    assert snapshots.inspect(tmp_path, result.snapshot.id).status == "unfinished"
