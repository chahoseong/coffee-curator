import json
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock

import httpx2
import pytest

from coffee_curator import cli
from coffee_curator.ingestion import documents, index, transform
from coffee_curator.ingestion import models as m
from coffee_curator.ingestion.adapters import postgres
from coffee_curator.ingestion.adapters.openai_service_hub import OpenAIServiceHub
from coffee_curator.ingestion.adapters.weaviate import WeaviateIndex
from coffee_curator.ingestion.ports import EmbeddedDocument, IndexFailure
from tests.fixtures.postgres import Database
from tests.fixtures.snapshots import SnapshotFactory


def test_batch_embedding_splits_requests_handles_remainder_and_preserves_order(
    tmp_path: Path,
    database: Database,
    snapshot_factory: SnapshotFactory,
) -> None:
    snapshot = snapshot_factory([{"title": f"Bean {i}"} for i in range(5)])
    assert transform.run(snapshot, tmp_path).replaced

    received_batches: list[list[str]] = []

    class RecordingEmbedder:
        def embed_batch(self, texts: list[str]) -> list[list[float]]:
            received_batches.append(texts)
            batch_no = len(received_batches)
            return [[float(batch_no), float(pos)] for pos in range(len(texts))]

    published: list[EmbeddedDocument] = []

    class RecordingStore:
        def check_ready(self) -> None:
            pass

        def replace(self, docs: list[EmbeddedDocument]) -> None:
            published.extend(docs)

    result = index.run(RecordingEmbedder(), RecordingStore(), batch_size=2)

    assert result.failure is None
    assert result.replacement == "replaced"
    assert (result.total, result.prepared, result.embedded, result.embed_requests) == (
        5,
        5,
        5,
        3,
    )
    assert [len(batch) for batch in received_batches] == [2, 2, 1]
    assert [(row.document.code, row.vector) for row in published] == [
        ("no0", [1.0, 0.0]),
        ("no1", [1.0, 1.0]),
        ("no2", [2.0, 0.0]),
        ("no3", [2.0, 1.0]),
        ("no4", [3.0, 0.0]),
    ]


def test_failed_batch_preserves_index_and_records_batch_and_products_without_secrets(
    tmp_path: Path,
    database: Database,
    snapshot_factory: SnapshotFactory,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    snapshot = snapshot_factory([{"title": f"Hidden doc {i}"} for i in range(5)])
    assert transform.run(snapshot, tmp_path).replaced
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(index, "EMBED_BATCH_SIZE", 2)
    sent_batches: list[list[str]] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        batch: list[str] = json.loads(request.content)["input"]
        sent_batches.append(batch)
        if len(sent_batches) == 2:
            return httpx2.Response(403, text="access_token=private-response")
        return httpx2.Response(
            200,
            json={
                "data": [
                    {"index": i, "embedding": [0.01] * 1024} for i in range(len(batch))
                ]
            },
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

    original_run = index.run
    monkeypatch.setattr(index, "run", lambda e, s: original_run(e, s, batch_size=2))

    status = cli.main(["index"])

    assert status == 1
    assert [len(b) for b in sent_batches] == [2, 2]
    store.replace.assert_not_called()

    output = capsys.readouterr()
    assert "Index: unchanged" in output.out
    report = index.ERROR_FILE.read_text(encoding="utf-8")
    record = json.loads(report)
    assert record["run_id"] in output.out
    assert record["snapshot_id"] == snapshot
    assert (record["stage"], record["status"], record["batch_index"]) == (
        "embed",
        403,
        2,
    )
    assert (
        record["prepared"],
        record["embedded"],
        record["embed_requests"],
        record["replacement"],
    ) == (5, 2, 2, "unchanged")
    assert record["products"] == [
        {"product_no": 41, "code": "no2"},
        {"product_no": 41, "code": "no3"},
    ]
    for secret in ("private-key", "private-response", "Hidden doc"):
        assert secret not in report + output.out + output.err


def test_unknown_publish_failure_reports_unknown_in_cli_and_jsonl(
    tmp_path: Path,
    database: Database,
    snapshot_factory: SnapshotFactory,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    snapshot = snapshot_factory([{}])
    assert transform.run(snapshot, tmp_path).replaced
    monkeypatch.chdir(tmp_path)

    hub = OpenAIServiceHub(
        "https://example.invalid/v1",
        "bge-m3",
        "private-key",
        transport=httpx2.MockTransport(
            lambda request: httpx2.Response(
                200, json={"data": [{"index": 0, "embedding": [0.01] * 1024}]}
            )
        ),
    )
    store = Mock()
    store.replace.side_effect = IndexFailure(
        "publish", "TimeoutError", replacement="unknown"
    )
    monkeypatch.setattr(OpenAIServiceHub, "from_environment", lambda: hub)
    monkeypatch.setattr(WeaviateIndex, "from_environment", lambda: store)

    status = cli.main(["index"])

    assert status == 1
    output = capsys.readouterr()
    assert "Index: unknown" in output.out
    record = json.loads(index.ERROR_FILE.read_text(encoding="utf-8"))
    assert record["stage"] == "publish"
    assert record["replacement"] == "unknown"


def test_keyboard_interrupt_during_store_reports_unknown_replacement(
    tmp_path: Path, database: Database, snapshot_factory: SnapshotFactory
) -> None:
    assert transform.run(snapshot_factory([{}]), tmp_path).replaced
    embedder = Mock()
    embedder.embed_batch.return_value = [[0.1] * 1024]
    store = Mock()
    store.replace.side_effect = KeyboardInterrupt()

    result = index.run(embedder, store)

    assert result.replacement == "unknown"
    assert result.failure is not None
    assert result.failure.kind == "interrupted"
    assert result.failure.replacement == "unknown"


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

    assert result.replacement == "unchanged"
    assert result.failure and result.failure.stage == "document"
    assert result.failure.reason == "ValueError"
    assert [d.code for d in result.failure.documents] == ["no0"]
    model.embed_batch.assert_not_called()
    store.replace.assert_not_called()


def test_empty_database_cannot_clear_current_index(database: Database) -> None:
    model, store = Mock(), Mock()

    result = index.run(model, store)

    assert result.replacement == "unchanged"
    assert result.failure and result.failure.stage == "read"
    model.embed_batch.assert_not_called()
    store.replace.assert_not_called()


def test_storage_preflight_failure_avoids_embedding_calls(
    tmp_path: Path, database: Database, snapshot_factory: SnapshotFactory
) -> None:
    assert transform.run(snapshot_factory([{}]), tmp_path).replaced
    model, store = Mock(), Mock()
    store.check_ready.side_effect = IndexFailure("prepare", "unavailable")

    outcome = index.run(model, store)

    assert outcome.replacement == "unchanged"
    assert outcome.failure and outcome.failure.stage == "prepare"
    model.embed_batch.assert_not_called()
    store.replace.assert_not_called()


def test_external_http_hub_url_fails_before_contacting_databases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HUB_API_KEY", "secret-key")
    monkeypatch.setenv("HUB_BASE_URL", "http://open.hasa.re.kr/v1")
    monkeypatch.setenv("HUB_EMBEDDING_MODEL", "bge-m3")
    connect = Mock(side_effect=AssertionError("unexpected_connection"))
    monkeypatch.setattr(postgres, "connect", connect)
    monkeypatch.setattr(WeaviateIndex, "from_environment", connect)

    assert cli.main(["index"]) == 2
    connect.assert_not_called()
    output = capsys.readouterr()
    report_text = index.ERROR_FILE.read_text(encoding="utf-8")
    assert "secret-key" not in report_text + output.out + output.err
    report = json.loads(report_text)
    assert report["stage"] == "configure"
    assert report["reason"] == "invalid_hub_url"
    assert report["replacement"] == "unchanged"
    assert report["run_id"] in output.out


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
