import json
from pathlib import Path
from unittest.mock import Mock

import psycopg
import pytest

from coffee_curator.ingestion import cli
from tests.fixtures.snapshots import SnapshotFactory


def test_connection_error_reports_the_failed_stage_without_exposing_the_dsn(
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
    log = diagnostics.read_text(encoding="utf-8")
    captured = capsys.readouterr()
    assert "top-secret" not in log + captured.err + captured.out
    assert json.loads(log)["context"]["stage"] == "connect"


def test_all_product_failures_can_be_diagnosed_after_cli_exit_and_correct_items_still_run(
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
                "detail": {
                    "specs": [{"label": "로스팅", "value": "Light #bad?token=secret"}]
                },
            },
        ]
    )

    status = cli.main(["transform", snapshot_id, "--snapshot-root", str(tmp_path)])

    assert status == 1
    captured = capsys.readouterr()
    assert "transformed: 1" in captured.out
    assert "Database replaced: no" in captured.out
    no_database.assert_not_called()
    log = diagnostics.read_text(encoding="utf-8")
    records = [json.loads(line) for line in log.splitlines()]
    assert len(records) == 2
    assert len({r["run_id"] for r in records}) == 1
    assert all(r["context"]["snapshot_id"] == snapshot_id for r in records)
    by_code = {r["context"]["code"]: r["context"] for r in records}
    assert set(by_code) == {"no0", "no2"}

    first, last = by_code["no0"], by_code["no2"]
    assert (first["product_no"], first["code"], first["name"]) == (41, "no0", "First")
    assert (first["path"], first["location"]) == ("categories/001.json", "/products/0")
    assert first["field"] == "detail.gauges[0].value" and first["value"] == 6
    assert first["stage"] == "normalize" and "1_to_5" in first["reason"]

    assert last["location"] == "/products/2"
    assert last["reason"] == "invalid_roasting_specification"
    assert last["field"] == "detail.specs[0].value"
    assert "secret" not in log + captured.err + captured.out


def test_a_failed_blend_identifies_the_original_spec_and_empty_component(
    tmp_path: Path,
    snapshot_factory: SnapshotFactory,
    diagnostics: Path,
    no_database: Mock,
) -> None:
    snapshot_id = snapshot_factory(
        [
            {
                "title": "   ",
                "name": "House Blend",
                "category": "blend",
                "detail": {
                    "specs": [
                        {"label": "구성", "value": " "},
                        {"label": "구성", "value": "Lot A 50% /"},
                    ]
                },
            }
        ]
    )

    status = cli.main(["transform", snapshot_id, "--snapshot-root", str(tmp_path)])

    assert status == 1
    no_database.assert_not_called()
    issue = json.loads(diagnostics.read_text(encoding="utf-8"))["context"]
    assert issue["name"] == "House Blend"
    assert issue["reason"] == "empty_component"
    assert issue["component_index"] == 1
    assert (issue["label"], issue["field"]) == ("구성", "detail.specs[1].value")
    original = json.loads((tmp_path / snapshot_id / issue["path"]).read_bytes())
    assert original["products"][0]["detail"]["specs"][1]["value"] == "Lot A 50% /"


def test_invalid_sales_page_points_to_catalog_and_detail_without_exposing_credentials(
    tmp_path: Path,
    snapshot_factory: SnapshotFactory,
    diagnostics: Path,
    no_database: Mock,
    capsys: pytest.CaptureFixture[str],
) -> None:
    snapshot_id = snapshot_factory(
        [{"code": "one", "name": "Bean"}],
        page_url="https://user:private@invalid.example/product",
    )

    status = cli.main(["transform", snapshot_id, "--snapshot-root", str(tmp_path)])

    assert status == 1
    no_database.assert_not_called()
    captured = capsys.readouterr()
    log = diagnostics.read_text(encoding="utf-8")
    issue = json.loads(log)["context"]
    assert (issue["code"], issue["name"]) == ("one", "Bean")
    assert (issue["path"], issue["location"]) == ("categories/001.json", "/products/0")
    assert (issue["field_path"], issue["field_location"]) == (
        "catalog.json",
        "/sources/0/pageUrl",
    )
    assert issue["reason"] == "invalid_product_page"
    catalog = json.loads((tmp_path / snapshot_id / issue["field_path"]).read_bytes())
    assert "private" in catalog["sources"][0]["pageUrl"]
    assert "private" not in captured.out + captured.err + log


def test_unknown_category_points_to_the_catalog_product_even_when_detail_order_differs(
    tmp_path: Path,
    snapshot_factory: SnapshotFactory,
    diagnostics: Path,
    no_database: Mock,
) -> None:
    snapshot_id = snapshot_factory(
        [
            {"code": "first"},
            {"code": "second"},
            {"code": "unknown", "category": "mystery"},
        ]
    )

    status = cli.main(["transform", snapshot_id, "--snapshot-root", str(tmp_path)])

    no_database.assert_not_called()
    assert status == 1
    issue = json.loads(diagnostics.read_text(encoding="utf-8"))["context"]
    assert issue["reason"] == "unrecognized_coffee_category"
    assert issue["location"] == "/products/0"
    assert issue["field_path"] == "catalog.json"
    assert issue["field_location"] == "/sources/0/products/2/category"
    catalog = json.loads((tmp_path / snapshot_id / issue["field_path"]).read_bytes())
    summary = catalog["sources"][0]["products"][2]
    assert summary["code"] == issue["code"] == "unknown"
    assert summary["category"] == issue["value"] == "mystery"


@pytest.mark.parametrize(
    ("event", "company", "field"),
    [("기타 행사", "TEST", "title"), ("월픽", "  ", "company")],
)
def test_event_errors_point_to_the_sales_listing(
    event: str,
    company: str,
    field: str,
    tmp_path: Path,
    snapshot_factory: SnapshotFactory,
    diagnostics: Path,
    no_database: Mock,
) -> None:
    snapshot_id = snapshot_factory([{}], event=event, company=company)

    status = cli.main(["transform", snapshot_id, "--snapshot-root", str(tmp_path)])

    no_database.assert_not_called()
    assert status == 1
    issue = json.loads(diagnostics.read_text(encoding="utf-8"))["context"]
    assert issue["field_path"] == "catalog.json"
    assert issue["field_location"] == f"/sources/0/{field}"
    catalog = json.loads((tmp_path / snapshot_id / issue["field_path"]).read_bytes())
    assert catalog["sources"][0][field] == issue["value"]
