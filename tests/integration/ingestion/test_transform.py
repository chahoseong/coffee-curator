import json
from collections import Counter
from pathlib import Path
from unittest.mock import Mock

import psycopg
import pytest

from coffee_curator import cli
from coffee_curator.ingestion import collect, transform
from coffee_curator.ingestion.adapters import snapshots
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
    assert [f.reason for f in result.failures] == ["no_coffee_products"]
    no_database.assert_not_called()


@pytest.mark.parametrize(
    ("event", "category", "reason"),
    [
        ("월픽", "easy", "no_coffee_products"),
        ("기타 행사", "single-origin", "unrecognized_event"),
        ("월픽", "mystery", "unrecognized_coffee_category"),
    ],
    ids=["drip-bags-only", "unknown-event", "unknown-category"],
)
def test_empty_or_uncertain_selection_blocks_database_access(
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
    assert [f.reason for f in result.failures] == [reason]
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
def test_incomplete_snapshot_blocks_transform_before_database_access(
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
    assert blend.failure.code == failure_code

    result = transform.run(snapshot.id, tmp_path)

    assert not result.replaced
    assert result.failures[0].reason == "incomplete"
    no_database.assert_not_called()


def test_missing_manifest_blocks_transform(
    tmp_path: Path, snapshot_factory: SnapshotFactory, no_database: Mock
) -> None:
    snapshot_id = snapshot_factory([{}])
    (tmp_path / snapshot_id / "manifest.json").unlink()

    result = transform.run(snapshot_id, tmp_path)

    assert not result.replaced
    assert result.failures[0].reason == "manifest_not_published"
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
def test_broken_catalog_link_blocks_replacement(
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

    assert [f.reason for f in result.failures] == [reason]
    assert result.transformed == 1
    assert not result.replaced
    no_database.assert_not_called()


def test_all_link_errors_are_collected_while_valid_beans_still_process(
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

    reported = Counter((f.code, f.reason) for f in result.failures)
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


def test_non_array_catalog_products_stops_transform_before_linking(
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
    assert (issue.stage, issue.path, issue.field, issue.reason) == (
        "read",
        "catalog.json",
        "sources[0].products",
        "expected_array",
    )
    no_database.assert_not_called()


def test_cli_writes_all_product_failures_to_jsonl_for_post_mortem_diagnosis(
    tmp_path: Path,
    snapshot_factory: SnapshotFactory,
    no_database: Mock,
    diagnostics: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    snapshot_id = snapshot_factory(
        [
            {
                "name": "First",
                "detail": {"gauges": [{"label": "산미", "value": 6, "max": 5}]},
            },
            {"title": "Valid product"},
            {
                "title": "Last",
                "detail": {"specs": [{"label": "로스팅", "value": "Light #bad"}]},
            },
        ]
    )

    status = cli.main(["transform", snapshot_id, "--snapshot-root", str(tmp_path)])

    assert status == 1
    captured = capsys.readouterr()
    assert "transformed: 1" in captured.out
    assert "Database replaced: no" in captured.out
    no_database.assert_not_called()

    records = [
        json.loads(line)
        for line in diagnostics.read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == 2
    assert len({r["run_id"] for r in records}) == 1
    assert all(r["snapshot_id"] == snapshot_id for r in records)

    by_code = {r["code"]: r for r in records}
    assert set(by_code) == {"no0", "no2"}
    assert (by_code["no0"]["path"], by_code["no0"]["index"]) == (
        "categories/001.json",
        0,
    )
    assert by_code["no0"]["field"] == "detail.gauges.산미"
    assert by_code["no0"]["value"] == 6
    assert (by_code["no2"]["path"], by_code["no2"]["index"]) == (
        "categories/001.json",
        2,
    )
    assert by_code["no2"]["field"] == "detail.specs.로스팅"
    assert by_code["no2"]["reason"] == "invalid_roasting_specification"


def test_connection_error_writes_stage_without_exposing_dsn_password(
    tmp_path: Path,
    snapshot_factory: SnapshotFactory,
    monkeypatch: pytest.MonkeyPatch,
    diagnostics: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    snapshot_id = snapshot_factory([{}])
    failure = psycopg.OperationalError(
        "postgresql://user:top-secret@localhost/coffee_curator"
    )
    monkeypatch.setattr(psycopg, "connect", Mock(side_effect=failure))

    status = cli.main(["transform", snapshot_id, "--snapshot-root", str(tmp_path)])

    assert status == 1
    report = diagnostics.read_text(encoding="utf-8")
    captured = capsys.readouterr()
    assert "top-secret" not in report + captured.out + captured.err
    assert json.loads(report)["stage"] == "connect"
