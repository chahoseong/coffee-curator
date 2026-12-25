import json
from pathlib import Path

import pytest

from coffee_curator.ingestion import cli
from tests.fixtures.http_source import BLEND, CATALOG, UnspecialtyHTTP


def test_offline_inspection_shows_the_same_ready_snapshot_as_collect(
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


def test_collect_logs_share_the_reported_snapshot_id_and_include_time_level_and_module(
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


def test_invalid_references_report_partial_success_without_disclosing_query_tokens(
    tmp_path: Path, catalog_api: UnspecialtyHTTP, capsys: pytest.CaptureFixture[str]
) -> None:
    catalog = catalog_api.replies[CATALOG]
    assert isinstance(catalog, bytes)
    data = json.loads(catalog)
    for source in data["sources"]:
        for reference in source["categories"]:
            if reference["slug"] == "blend":
                reference["file"] = BLEND + "?token=secret-value"
    catalog_api.replies[CATALOG] = json.dumps(data).encode()

    status = cli.main(["collect", "--snapshot-root", str(tmp_path)])

    captured = capsys.readouterr()
    assert status == 3
    assert "Status: incomplete" in captured.out
    assert "Ready for further processing: no" in captured.out
    assert "SAVED single-origin" in captured.out
    assert "FAILED sources[0].categories[0]" in captured.out
    assert "secret-value" not in captured.out + captured.err
    assert "invalid_category_reference" in captured.err
