from unittest.mock import Mock

import pytest

from coffee_curator.ingestion import documents, index
from coffee_curator.ingestion.ports import EmbeddedDocument, IndexFailure
from tests.fixtures.products import provide_products


def test_batch_embedding_splits_requests_handles_remainder_and_preserves_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provide_products(monkeypatch, 5)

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
        ("0", [1.0, 0.0]),
        ("1", [1.0, 1.0]),
        ("2", [2.0, 0.0]),
        ("3", [2.0, 1.0]),
        ("4", [3.0, 0.0]),
    ]


def test_keyboard_interrupt_during_store_reports_unknown_replacement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provide_products(monkeypatch, 1)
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
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provide_products(monkeypatch, 2)
    model, store = Mock(), Mock()
    monkeypatch.setattr(
        documents, "build_units", Mock(side_effect=ValueError("private"))
    )

    result = index.run(model, store)

    assert result.replacement == "unchanged"
    assert result.failure and result.failure.stage == "document"
    assert result.failure.reason == "ValueError"
    assert [d.code for d in result.failure.documents] == ["0"]
    model.embed_batch.assert_not_called()
    store.replace.assert_not_called()


def test_storage_preflight_failure_avoids_embedding_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provide_products(monkeypatch, 1)
    model, store = Mock(), Mock()
    store.check_ready.side_effect = IndexFailure("prepare", "unavailable")

    outcome = index.run(model, store)

    assert outcome.replacement == "unchanged"
    assert outcome.failure and outcome.failure.stage == "prepare"
    model.embed_batch.assert_not_called()
    store.replace.assert_not_called()


def test_short_embedding_batch_cannot_replace_the_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provide_products(monkeypatch, 2)
    model, store = Mock(), Mock()
    model.embed_batch.return_value = [[1.0]]
    result = index.run(model, store)
    assert result.failure and result.failure.reason == "unexpected_embedding_count"
    assert result.failure.batch_index == 1 and result.replacement == "unchanged"
    store.replace.assert_not_called()
