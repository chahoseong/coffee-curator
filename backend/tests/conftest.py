"""Opt-in fixtures shared across integration and single-stage CLI scenarios."""

from pathlib import Path

import pytest

# Fixture plugins import ROOT for read-only knowledge and evaluation assets.
_environment = pytest.MonkeyPatch()
_environment.setenv("COFFEE_CURATOR_ROOT", str(Path(__file__).resolve().parents[2]))


def pytest_unconfigure() -> None:
    _environment.undo()


pytest_plugins = (
    "tests.fixtures.http_source",
    "tests.fixtures.snapshots",
    "tests.fixtures.postgres",
    "tests.fixtures.weaviate",
)


@pytest.fixture
def cli_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep CLI diagnostics in this test's directory, including in subprocesses."""
    monkeypatch.setenv("COFFEE_CURATOR_ROOT", str(tmp_path))
    return tmp_path


@pytest.fixture
def diagnostics(cli_root: Path) -> Path:
    return cli_root / "data/unspecialty/transform-errors.jsonl"
