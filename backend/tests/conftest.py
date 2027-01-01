"""Isolate imported paths and external service settings before fixture discovery."""

import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

# ROOT and several default arguments are bound at import time. Never point them
# at a developer's snapshots, diagnostics, readings or evaluation records.
_checkout = Path(__file__).resolve().parents[2]
_workspace = TemporaryDirectory(prefix="coffee-curator-tests-")
_root = Path(_workspace.name)
for pattern in (
    "knowledge/coffee/*.md",
    "evals/datasets/*.json",
    "evals/judges/*.json",
    "frontend/*.html",
    "frontend/*.js",
    "frontend/*.css",
):
    for source in _checkout.glob(pattern):
        dest = _root / source.relative_to(_checkout)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)

_environment = pytest.MonkeyPatch()
for key in tuple(os.environ):
    if key.startswith(("HUB_", "LANGFUSE_", "PG", "WEAVIATE_", "OTEL_")):
        _environment.delenv(key)
_environment.setenv("COFFEE_CURATOR_ROOT", str(_root))
_environment.setenv("RAGAS_DO_NOT_TRACK", "true")
_environment.setenv("NO_PROXY", "127.0.0.1,localhost,::1")


def pytest_unconfigure() -> None:
    _environment.undo()
    _workspace.cleanup()


def pytest_configure(config: pytest.Config) -> None:
    from coffee_curator.paths import ROOT

    if ROOT != _root.resolve():
        raise pytest.UsageError(
            "Coffee Curator paths were loaded before test isolation. "
            "Run pytest in a fresh process to protect local data."
        )
    config.addinivalue_line(
        "markers", "docker: uses a disposable PostgreSQL or Weaviate container"
    )


def pytest_itemcollected(item: pytest.Item) -> None:
    if isinstance(item, pytest.Function) and {
        "isolated_database",
        "isolated_weaviate",
    }.intersection(item.fixturenames):
        item.add_marker("docker")


@pytest.fixture(scope="session")
def docker_engine() -> None:
    """Probe once, before starting any container."""
    if (
        not shutil.which("docker")
        or subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            check=False,
            capture_output=True,
            timeout=15,
        ).returncode
    ):
        pytest.skip("Docker unavailable: disposable database tests were not run")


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
