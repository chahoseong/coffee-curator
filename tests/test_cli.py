import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from coffee_curator.ingestion import cli, unspecialty


def test_cli_collect_and_offline_inspection_report_ready_snapshot(
    tmp_path: Path, source_request: Mock, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["collect", "--snapshot-root", str(tmp_path)]) == 0
    collected = capsys.readouterr()
    snapshot = next(tmp_path.iterdir())
    assert f"Snapshot ID: {snapshot.name}" in collected.out
    assert "Status: complete" in collected.out
    assert "Ready for further processing: yes" in collected.out
    logs = [json.loads(line) for line in collected.err.splitlines()]
    assert {event["run_id"] for event in logs} == {snapshot.name}
    assert all(
        event["timestamp"] and event["level"] and event["module"] for event in logs
    )

    source_request.side_effect = AssertionError("inspection must not use the network")
    assert (
        cli.main(
            ["snapshot", "inspect", snapshot.name, "--snapshot-root", str(tmp_path)]
        )
        == 0
    )
    assert capsys.readouterr().out == collected.out


def test_cli_reports_incomplete_collection_without_leaking_source_data(
    tmp_path: Path,
    source_documents: dict[str, bytes | BaseException],
    source_request: Mock,
    capsys: pytest.CaptureFixture[str],
) -> None:
    catalog = source_documents[unspecialty.CATALOG_URL]
    assert isinstance(catalog, bytes)
    source_documents[unspecialty.CATALOG_URL] = catalog.replace(
        b"blend.json", b"blend.json?token=secret-value"
    )

    assert cli.main(["collect", "--snapshot-root", str(tmp_path)]) == 3

    captured = capsys.readouterr()
    assert "Status: incomplete" in captured.out
    assert "Ready for further processing: no" in captured.out
    assert "SAVED single-origin" in captured.out
    assert "FAILED sources[0].categories[0]" in captured.out
    assert "secret-value" not in captured.out + captured.err
    assert "invalid_category_reference" in captured.err
