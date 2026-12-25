import json
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from coffee_curator.ingestion import cli, documents, index, postgres, transform
from coffee_curator.ingestion import models as m
from coffee_curator.ingestion.ports import IndexFailure
from coffee_curator.ingestion.service_hub import Hub
from coffee_curator.ingestion.weaviate import WeaviateIndex
from tests.fixtures.postgres import Database
from tests.fixtures.snapshots import SnapshotFactory


def test_failed_embedding_stops_at_that_product_and_preserves_the_index(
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

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["input"])
        if len(sent) == 2:
            return httpx.Response(401, text="access_token=private-response")
        return httpx.Response(
            200, json={"data": [{"index": 0, "embedding": [0.01] * 1024}]}
        )

    model = Hub(
        "https://example.invalid/v1",
        "bge-m3",
        "private-key",
        transport=httpx.MockTransport(handle),
    )
    monkeypatch.setattr(Hub, "from_environment", lambda: model)
    store = Mock()
    monkeypatch.setattr(WeaviateIndex, "from_environment", lambda: store)

    status = cli.main(["index"])

    assert status == 1
    assert len(sent) == 2 and "Hidden document" in sent[-1]
    store.replace.assert_not_called()
    output = capsys.readouterr()
    report = index.ERROR_FILE.read_text(encoding="utf8")
    record = json.loads(report)
    assert record["run_id"] in output.out
    context = record["context"]
    assert context["snapshot_id"] == snapshot
    assert (context["code"], context["stage"], context["status"]) == (
        "no1",
        "embed",
        401,
    )
    assert (context["prepared"], context["embedded"], context["replacement"]) == (
        3,
        1,
        "unchanged",
    )
    for text in ("private-key", "private-response", "Hidden document"):
        assert text not in report + output.out + output.err


def test_a_document_error_stops_before_any_embedding_or_publication(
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


def test_an_empty_database_cannot_clear_the_current_index(database: Database) -> None:
    model, store = Mock(), Mock()
    result = index.run(model, store)

    assert result.failure and result.failure.stage == "read"
    model.embed.assert_not_called()
    store.replace.assert_not_called()


def test_a_second_build_must_wait_for_the_current_run_to_finish(
    tmp_path: Path,
    database: Database,
    snapshot_factory: SnapshotFactory,
) -> None:
    assert transform.run(snapshot_factory([{}]), tmp_path).replaced
    model, store = Mock(), Mock()
    with postgres.index_input():
        concurrent = index.run(model, store)
    assert concurrent.failure and concurrent.failure.reason == "index_already_running"
    model.embed.assert_not_called()
    store.replace.assert_not_called()
    with postgres.index_input() as products:
        assert len(products) == 1


def test_a_storage_preflight_failure_avoids_charging_for_embeddings(
    tmp_path: Path, database: Database, snapshot_factory: SnapshotFactory
) -> None:
    assert transform.run(snapshot_factory([{}]), tmp_path).replaced
    model, store = Mock(), Mock()
    store.check_ready.side_effect = IndexFailure("prepare", "unavailable")

    outcome = index.run(model, store)

    assert outcome.failure and outcome.failure.stage == "prepare"
    model.embed.assert_not_called()
    store.replace.assert_not_called()


def test_missing_hub_credentials_fail_before_contacting_either_database(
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
    report = json.loads(index.ERROR_FILE.read_text(encoding="utf8"))
    assert report["context"]["stage"] == "configure"
    assert report["run_id"] in capsys.readouterr().out


def test_reading_preserves_every_field_and_never_combines_products_with_the_same_code(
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

    with postgres.index_input() as products:
        assert products == [sparse, blend]
