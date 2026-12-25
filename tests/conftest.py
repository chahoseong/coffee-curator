"""Opt-in fixtures shared across integration and single-stage CLI scenarios."""

from pathlib import Path

import pytest

pytest_plugins = (
    "tests.fixtures.http_source",
    "tests.fixtures.snapshots",
    "tests.fixtures.postgres",
    "tests.fixtures.weaviate",
)


@pytest.fixture
def diagnostics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Read the CLI's actual report without overwriting a developer's diagnostics."""
    monkeypatch.chdir(tmp_path)
    return tmp_path / "data/unspecialty/transform-errors.jsonl"
