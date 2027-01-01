"""Developer workflow: rebuild PostgreSQL from existing local snapshots."""

import subprocess
import sys
from pathlib import Path

from tests.fixtures.postgres import Database, stored_rows
from tests.fixtures.snapshots import SnapshotFactory


def run_transform(root: Path, snapshot_id: str) -> None:
    executable = Path(sys.executable).with_name(
        "coffee-curator.exe" if sys.platform == "win32" else "coffee-curator"
    )
    result = subprocess.run(
        [str(executable), "transform", snapshot_id, "--snapshot-root", str(root)],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Database replaced: yes" in result.stdout


def test_transform_replaces_the_previous_catalog_and_rebuilds_the_same_snapshot(
    cli_root: Path, snapshot_factory: SnapshotFactory, database: Database
) -> None:
    first = snapshot_factory([{"code": "old"}, {"code": "removed"}])
    second = snapshot_factory(
        [
            {
                "code": "next",
                "title": "New",
                "category": "blend",
                "detail": {
                    "specs": [{"label": "구성", "value": "India A 40% / India B 60%"}],
                    "story": ["소제목", "첫째 문단", "둘째 문단"],
                },
            }
        ]
    )

    run_transform(cli_root, first)
    assert database.execute(
        "SELECT code, snapshot_id FROM coffee_curator.coffee_products ORDER BY code"
    ).fetchall() == [("old", first), ("removed", first)]
    initial = stored_rows(database)
    assert len(initial["roasteries"]) == 1
    assert initial["components"] == []

    run_transform(cli_root, second)

    actual = stored_rows(database)
    assert len(actual["roasteries"]) == 1
    assert database.execute(
        "SELECT code, name, snapshot_id, story FROM coffee_curator.coffee_products"
    ).fetchall() == [("next", "New", second, ["소제목", "첫째 문단", "둘째 문단"])]
    assert database.execute(
        "SELECT code, country, ratio FROM coffee_curator.coffee_components ORDER BY position"
    ).fetchall() == [("next", "India", 40), ("next", "India", 60)]

    run_transform(cli_root, second)

    assert stored_rows(database) == actual
