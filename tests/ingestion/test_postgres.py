"""Exercise the CLI and real commits in a disposable database on loopback."""

import os
import secrets
import shutil
import subprocess
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import psycopg
import pytest

from coffee_curator.ingestion import cli, transform


@pytest.fixture(scope="module")
def isolated_database() -> Iterator[tuple[str, str]]:
    if (
        not shutil.which("docker")
        or subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            check=False,
            capture_output=True,
            timeout=15,
        ).returncode
    ):
        pytest.skip("Docker is required to run isolated PostgreSQL integration tests")
    password = secrets.token_urlsafe(32)
    container = subprocess.check_output(
        [
            "docker",
            "run",
            "-d",
            "--rm",
            "-p",
            "127.0.0.1::5432",
            "-e",
            "POSTGRES_DB=coffee_curator",
            "-e",
            "POSTGRES_USER=coffee_curator",
            "-e",
            "POSTGRES_PASSWORD",
            "postgres:18.6",
        ],
        env={**os.environ, "POSTGRES_PASSWORD": password},
        text=True,
        timeout=120,
    ).strip()
    try:
        address = subprocess.check_output(
            ["docker", "port", container, "5432/tcp"], text=True
        ).strip()
        host, port = address.rsplit(":", 1)
        assert host == "127.0.0.1" and port.isdecimal()
        for _ in range(60):
            try:
                with psycopg.connect(
                    host=host,
                    dbname="coffee_curator",
                    user="coffee_curator",
                    port=port,
                    password=password,
                    connect_timeout=2,
                ):
                    break
            except psycopg.OperationalError:
                time.sleep(0.5)
        else:
            pytest.fail("Temporary PostgreSQL did not become ready")
        yield port, password
    finally:
        subprocess.run(
            ["docker", "stop", "--time", "2", container],
            check=True,
            capture_output=True,
            timeout=20,
        )


@pytest.fixture
def database(
    isolated_database: tuple[str, str], monkeypatch: pytest.MonkeyPatch
) -> Iterator[psycopg.Connection[tuple[object, ...]]]:
    port, password = isolated_database
    monkeypatch.setenv("PGPORT", port)
    monkeypatch.setenv("PGPASSWORD", password)
    with psycopg.connect(
        host="127.0.0.1",
        port=port,
        user="coffee_curator",
        dbname="coffee_curator",
        autocommit=True,
    ) as connection:
        connection.execute("DROP SCHEMA IF EXISTS coffee_curator CASCADE")
        yield connection


def _contents(db: psycopg.Connection[tuple[object, ...]]) -> list[tuple[object, ...]]:
    return [
        *db.execute(
            "SELECT * FROM coffee_curator.roasteries ORDER BY company"
        ).fetchall(),
        *db.execute(
            "SELECT * FROM coffee_curator.coffee_products ORDER BY product_no,code"
        ).fetchall(),
        *db.execute(
            "SELECT * FROM coffee_curator.coffee_components ORDER BY product_no,code,position"
        ).fetchall(),
    ]


def test_cli_replaces_all_products_and_rebuilds_the_same_snapshot(
    tmp_path: Path,
    snapshot_factory: Callable[..., str],
    database: psycopg.Connection[tuple[object, ...]],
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

    assert cli.main(["transform", first, "--snapshot-root", str(tmp_path)]) == 0
    assert len(_contents(database)) == 3
    assert cli.main(["transform", second, "--snapshot-root", str(tmp_path)]) == 0
    actual = _contents(database)
    assert len(actual) == 4
    assert database.execute(
        "SELECT code, name, snapshot_id, story FROM coffee_curator.coffee_products"
    ).fetchall() == [("next", "New", second, ["소제목", "첫째 문단", "둘째 문단"])]
    assert database.execute(
        "SELECT country, ratio FROM coffee_curator.coffee_components ORDER BY position"
    ).fetchall() == [("India", 40), ("India", 60)]

    assert cli.main(["transform", second, "--snapshot-root", str(tmp_path)]) == 0
    assert _contents(database) == actual


def test_normalization_errors_and_a_mid_insert_constraint_violation_preserve_all_previous_tables(
    tmp_path: Path,
    snapshot_factory: Callable[..., str],
    database: psycopg.Connection[tuple[object, ...]],
    isolated_database: tuple[str, str],
) -> None:
    original = snapshot_factory(
        [{"detail": {"specs": [{"label": "국가", "value": "Brazil"}]}}]
    )
    assert transform.run(original, tmp_path).replaced
    before = _contents(database)
    assert len(before) == 3

    invalid = snapshot_factory(
        [{"detail": {"gauges": [{"label": "산미", "value": 6}]}}, {}, {"name": ""}]
    )
    failed = transform.run(invalid, tmp_path)
    assert len(failed.failures) == 2 and failed.transformed == 1
    assert _contents(database) == before

    database.execute(
        "ALTER TABLE coffee_curator.coffee_products ADD CONSTRAINT fixture_rejection CHECK (code <> 'no1')"
    )
    rejected = snapshot_factory(
        [{"title": "Inserted first"}, {"title": "Rejected second"}]
    )
    assert cli.main(["transform", rejected, "--snapshot-root", str(tmp_path)]) == 1
    assert _contents(database) == before
    report = transform.ERROR_FILE.read_text(encoding="utf-8")
    assert "fixture_rejection" in report and "23514" in report and "no1" in report
    assert "coffee_products" in report and "/products/1" in report
    assert isolated_database[1] not in report

    database.execute(
        "ALTER TABLE coffee_curator.coffee_products DROP CONSTRAINT fixture_rejection"
    )
    assert transform.run(rejected, tmp_path).replaced
    assert len(_contents(database)) == 3
