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
    assert "secret" not in log + captured.err + captured.out
