"""Disposable PostgreSQL shared by the DB integration tests and the Transform command."""

import os
import secrets
import shutil
import subprocess
import time
from collections.abc import Iterator

import psycopg
import pytest

type Database = psycopg.Connection[tuple[object, ...]]


@pytest.fixture(scope="session")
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
    # Keep inherited libpq service and host settings out of readiness checks, too.
    environment = {
        key: value for key, value in os.environ.items() if not key.startswith("PG")
    }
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
        env={**environment, "POSTGRES_PASSWORD": password},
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
                    hostaddr=host,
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
) -> Iterator[Database]:
    port, password = isolated_database
    # libpq also accepts PGHOSTADDR and PGSERVICE, which could bypass loopback.
    for key in tuple(os.environ):
        if key.startswith("PG"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("PGHOST", "127.0.0.1")
    monkeypatch.setenv("PGUSER", "coffee_curator")
    monkeypatch.setenv("PGDATABASE", "coffee_curator")
    monkeypatch.setenv("PGPORT", port)
    monkeypatch.setenv("PGPASSWORD", password)
    with psycopg.connect(
        host="127.0.0.1",
        port=port,
        user="coffee_curator",
        dbname="coffee_curator",
        autocommit=True,
    ) as connection:
        assert connection.info.host == "127.0.0.1"
        assert connection.info.port == int(port)
        connection.execute("DROP SCHEMA IF EXISTS coffee_curator CASCADE")
        yield connection


def stored_rows(db: Database) -> dict[str, list[tuple[object, ...]]]:
    """Capture every column of each table in stable primary-key order."""
    return {
        "roasteries": db.execute(
            "SELECT * FROM coffee_curator.roasteries ORDER BY company"
        ).fetchall(),
        "products": db.execute(
            "SELECT * FROM coffee_curator.coffee_products ORDER BY product_no, code"
        ).fetchall(),
        "components": db.execute(
            "SELECT * FROM coffee_curator.coffee_components ORDER BY product_no, code, position"
        ).fetchall(),
    }
