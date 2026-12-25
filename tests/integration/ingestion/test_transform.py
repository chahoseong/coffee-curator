import json
from collections import Counter
from pathlib import Path
from unittest.mock import Mock

import pytest

from coffee_curator.ingestion import collect, snapshots, transform
from tests.fixtures.http_source import BLEND, CATALOG, UnspecialtyHTTP
from tests.fixtures.snapshots import SnapshotFactory


@pytest.mark.parametrize("category", ["single-origin", "unspecialty-blend"])
def test_special_pick_is_excluded_even_when_it_uses_a_bean_category(
    category: str,
    tmp_path: Path,
    snapshot_factory: SnapshotFactory,
    no_database: Mock,
) -> None:
    snapshot_id = snapshot_factory([{"category": category}], event="스페셜 월픽")

    result = transform.run(snapshot_id, tmp_path)

    assert not result.replaced
    assert [failure["reason"] for failure in result.failures] == ["no_coffee_products"]
    no_database.assert_not_called()


@pytest.mark.parametrize(
    ("event", "category", "reason"),
    [
        ("월픽", "easy", "no_coffee_products"),
        ("기타 행사", "single-origin", "unrecognized_event"),
        ("월픽", "mystery", "unrecognized_coffee_category"),
    ],
    ids=[
        "drip-bags-only",
        "unknown-event",
        "unknown-category",
    ],
)
def test_empty_or_uncertain_selection_preserves_current_data_without_opening_a_connection(
    event: str,
    category: str,
    reason: str,
    tmp_path: Path,
    snapshot_factory: SnapshotFactory,
    no_database: Mock,
) -> None:
    snapshot_id = snapshot_factory([{"category": category}], event=event)

    result = transform.run(snapshot_id, tmp_path)

    assert not result.replaced
    assert [failure["reason"] for failure in result.failures] == [reason]
    no_database.assert_not_called()


@pytest.mark.parametrize(
    ("response", "failure_code"),
    [
        pytest.param(b"not JSON", "invalid_json", id="malformed-detail"),
        pytest.param(
            b'{"category":"single-origin","products":[]}',
            "category_mismatch",
            id="wrong-category-returned-for-blend",
        ),
    ],
)
def test_failed_category_blocks_transform_before_database_access(
    response: bytes,
    failure_code: str,
    tmp_path: Path,
    catalog_api: UnspecialtyHTTP,
    no_database: Mock,
) -> None:
    catalog_api.replies[BLEND] = response
    snapshot = collect.run(tmp_path).snapshot
    inspected = snapshots.inspect(tmp_path, snapshot.id)
    assert inspected.status == "incomplete"
    blend = next(outcome for outcome in inspected.categories if outcome.slug == "blend")
    assert blend.failure is not None
    assert blend.failure.kind == "data"
    assert blend.failure.code == failure_code

    result = transform.run(snapshot.id, tmp_path)

    assert not result.replaced
    assert result.failures[0]["reason"] == "incomplete"
    no_database.assert_not_called()


def test_a_missing_manifest_prevents_transform_even_when_all_downloads_are_present(
    tmp_path: Path, snapshot_factory: SnapshotFactory, no_database: Mock
) -> None:
    snapshot_id = snapshot_factory([{}])
    (tmp_path / snapshot_id / "manifest.json").unlink()

    result = transform.run(snapshot_id, tmp_path)

    assert not result.replaced
    assert result.failures[0]["reason"] == "manifest_not_published"
    no_database.assert_not_called()


def test_tampered_detail_is_rejected_at_inspection_before_opening_postgres(
    tmp_path: Path, snapshot_factory: SnapshotFactory, no_database: Mock
) -> None:
    snapshot_id = snapshot_factory([{}])
    (category,) = snapshots.inspect(tmp_path, snapshot_id).categories
    assert category.resource is not None
    (tmp_path / snapshot_id / category.resource.path).write_bytes(b"{}")

    result = transform.run(snapshot_id, tmp_path)

    assert not result.replaced
    assert result.failures[0]["stage"] == "inspect"
    no_database.assert_not_called()


@pytest.mark.parametrize(
    ("extra_summaries", "extra_details", "reason"),
    [
        pytest.param(
            [{"code": "catalog-only", "category": "single-origin"}],
            [],
            "missing_detail_product",
            id="catalog-product-has-no-detail",
        ),
        pytest.param(
            [],
            [{"code": "detail-only"}],
            "missing_catalog_product",
            id="detail-has-no-catalog-product",
        ),
        pytest.param(
            [{"code": "in-both", "category": "special-single"}],
            [{"code": "in-both", "category": "single-origin"}],
            "catalog_category_mismatch",
            id="different-categories-for-the-same-key",
        ),
    ],
)
def test_a_broken_catalog_link_blocks_replacement_even_with_a_valid_bean(
    extra_summaries: list[dict[str, object]],
    extra_details: list[dict[str, object]],
    reason: str,
    tmp_path: Path,
    snapshot_factory: SnapshotFactory,
    no_database: Mock,
) -> None:
    valid: dict[str, object] = {"code": "valid", "category": "single-origin"}
    snapshot_id = snapshot_factory(
        [valid, *extra_details],
        summaries=[valid, *extra_summaries],
    )

    result = transform.run(snapshot_id, tmp_path)

    assert [issue["reason"] for issue in result.failures] == [reason]
    assert result.transformed == 1
    assert not result.replaced
    no_database.assert_not_called()


def test_all_link_errors_are_reported_and_later_beans_are_processed_without_replacement(
    tmp_path: Path, snapshot_factory: SnapshotFactory, no_database: Mock
) -> None:
    valid: dict[str, object] = {"code": "valid", "category": "single-origin"}
    snapshot_id = snapshot_factory(
        [
            {"code": "mismatch", "category": "single-origin"},
            {"code": "detail-only", "category": "single-origin"},
            valid,
        ],
        summaries=[
            {"code": "mismatch", "category": "special-single"},
            valid,
            {"code": "catalog-only", "category": "single-origin"},
        ],
    )

    result = transform.run(snapshot_id, tmp_path)

    reported = Counter((issue["code"], issue["reason"]) for issue in result.failures)
    assert reported == Counter(
        [
            ("mismatch", "catalog_category_mismatch"),
            ("detail-only", "missing_catalog_product"),
            ("catalog-only", "missing_detail_product"),
        ]
    )
    assert result.transformed == 1
    assert not result.replaced
    no_database.assert_not_called()


def test_a_malformed_catalog_item_does_not_hide_other_failures_or_stop_later_products(
    tmp_path: Path, snapshot_factory: SnapshotFactory, no_database: Mock
) -> None:
    snapshot_id = snapshot_factory(
        [
            {"code": "no-category"},
            {
                "code": "bad-score",
                "detail": {"gauges": [{"label": "산미", "value": 6}]},
            },
            {"code": "valid"},
        ],
        summaries=[
            None,
            {"code": "no-category", "name": "Unknown"},
            {"code": "bad-score", "category": "single-origin"},
            {"code": "valid", "category": "single-origin"},
        ],
    )

    result = transform.run(snapshot_id, tmp_path)

    assert result.total == 3
    assert result.transformed == 1
    assert len(result.failures) == 3
    issues = {issue["code"]: issue for issue in result.failures}
    assert issues[None]["location"] == "/sources/0/products/0"
    assert issues[None]["reason"] == "expected_object"
    assert issues["no-category"]["field_location"] == "/sources/0/products/1/category"
    assert issues["no-category"]["reason"] == "missing_text"
    assert issues["bad-score"]["field"] == "detail.gauges[0].value"
    assert not result.replaced
    no_database.assert_not_called()


def test_a_non_array_catalog_product_list_stops_transform_before_linking(
    tmp_path: Path, catalog_api: UnspecialtyHTTP, no_database: Mock
) -> None:
    body = catalog_api.replies[CATALOG]
    assert isinstance(body, bytes)
    catalog = json.loads(body)
    catalog["sources"][0]["products"] = {}
    catalog_api.replies[CATALOG] = json.dumps(catalog).encode()
    snapshot_id = collect.run(tmp_path).snapshot.id

    result = transform.run(snapshot_id, tmp_path)

    assert result.total == 0
    (issue,) = result.failures
    assert (issue["stage"], issue["path"], issue["field"]) == (
        "read",
        "catalog.json",
        "sources[0].products",
    )
    assert issue["reason"] == "expected_array"
    no_database.assert_not_called()
