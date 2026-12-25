import json
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock

import httpx2
import pytest

from coffee_curator.ingestion import cli, documents, index, transform
from coffee_curator.ingestion import models as m
from coffee_curator.ingestion.adapters import postgres
from coffee_curator.ingestion.adapters.openai_service_hub import OpenAIServiceHub
from coffee_curator.ingestion.adapters.weaviate import WeaviateIndex
from coffee_curator.ingestion.ports import IndexFailure
from tests.fixtures.postgres import Database
from tests.fixtures.snapshots import SnapshotFactory


def test_failed_embedding_preserves_index_and_writes_sanitized_jsonl(
    tmp_path: Path,
    database: Database,
    snapshot_factory: SnapshotFactory,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    snapshot = snapshot_factory([{}, {"title": "Hidden document"}, {}])
    assert transform.run(snapshot, tmp_path).replaced
    monkeypatch.chdir(tmp_path)
    sent: list[str] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content)["input"])
        if len(sent) == 2:
            return httpx2.Response(401, text="access_token=private-response")
        return httpx2.Response(
            200, json={"data": [{"index": 0, "embedding": [0.01] * 1024}]}
        )

    hub = OpenAIServiceHub(
        "https://example.invalid/v1",
        "bge-m3",
        "private-key",
        transport=httpx2.MockTransport(handle),
    )
    monkeypatch.setattr(OpenAIServiceHub, "from_environment", lambda: hub)
    store = Mock()
    monkeypatch.setattr(WeaviateIndex, "from_environment", lambda: store)

    status = cli.main(["index"])

    assert status == 1
    assert len(sent) == 2 and "Hidden document" in sent[-1]
    store.replace.assert_not_called()
    output = capsys.readouterr()
    report = index.ERROR_FILE.read_text(encoding="utf-8")
    record = json.loads(report)
    assert record["run_id"] in output.out
    assert record["snapshot_id"] == snapshot
    assert (record["code"], record["stage"], record["status"]) == ("no1", "embed", 401)
    assert (record["prepared"], record["embedded"], record["replaced"]) == (3, 1, False)
    for text in ("private-key", "private-response", "Hidden document"):
        assert text not in report + output.out + output.err


def test_document_error_stops_before_embedding_or_publication(
    tmp_path: Path,
    database: Database,
    snapshot_factory: SnapshotFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert transform.run(snapshot_factory([{}, {}]), tmp_path).replaced
    model, store = Mock(), Mock()
    monkeypatch.setattr(documents, "build", Mock(side_effect=ValueError("private")))

    result = index.run(model, store)

    assert result.failure and result.failure.stage == "document"
    assert result.failure.reason == "ValueError"
    assert result.failure.document and result.failure.document.code == "no0"
    model.embed.assert_not_called()
    store.replace.assert_not_called()


def test_empty_database_cannot_clear_current_index(database: Database) -> None:
    model, store = Mock(), Mock()

    result = index.run(model, store)

    assert result.failure and result.failure.stage == "read"
    model.embed.assert_not_called()
    store.replace.assert_not_called()


def test_storage_preflight_failure_avoids_embedding_calls(
    tmp_path: Path, database: Database, snapshot_factory: SnapshotFactory
) -> None:
    assert transform.run(snapshot_factory([{}]), tmp_path).replaced
    model, store = Mock(), Mock()
    store.check_ready.side_effect = IndexFailure("prepare", "unavailable")

    outcome = index.run(model, store)

    assert outcome.failure and outcome.failure.stage == "prepare"
    model.embed.assert_not_called()
    store.replace.assert_not_called()


def test_missing_hub_credentials_fail_before_contacting_databases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HUB_API_KEY", "")
    monkeypatch.setenv("HUB_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("HUB_EMBEDDING_MODEL", "bge-m3")
    connect = Mock(side_effect=AssertionError("unexpected_connection"))
    monkeypatch.setattr(postgres, "connect", connect)
    monkeypatch.setattr(WeaviateIndex, "from_environment", connect)

    assert cli.main(["index"]) == 2
    connect.assert_not_called()
    report = json.loads(index.ERROR_FILE.read_text(encoding="utf-8"))
    assert report["stage"] == "configure"
    assert report["run_id"] in capsys.readouterr().out


def test_postgres_roundtrip_preserves_every_field_and_separates_same_code_products(
    database: Database,
) -> None:
    def origin(number: int) -> m.Source:
        return m.Source(
            "batch",
            "categories/002.json",
            number,
            "https://example.org/detail",
            number,
            "no1",
            f"https://example.org/{number}",
        )

    roaster = m.Roastery("company", "Example")
    sparse = m.CoffeeProduct(
        origin(41), roaster, "Sparse", "single-origin", None, (), None, None, None
    )
    lots = (
        m.CoffeeComponent(m.Origin("Brazil"), "Brazil A 75%", ratio=Decimal(75)),
        m.CoffeeComponent(m.Origin("Brazil"), "Brazil B 25%", ratio=Decimal(25)),
    )
    blend = m.CoffeeProduct(
        origin(42),
        roaster,
        "Full",
        "blend",
        False,
        lots,
        m.SensoryProfile(("Citrus", "Pear"), 1, 2, 5),
        m.RoastingProfile("Light", Decimal("99.5")),
        m.Curation(("headline",), ("A", "B"), ("story", "A", "B")),
    )
    postgres.replace([blend, sparse])

    assert postgres.read_products() == [sparse, blend]
