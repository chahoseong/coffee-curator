"""Build the search index from PostgreSQL products via Embedder and SearchIndex ports."""

import json
import logging
from dataclasses import dataclass, field
from itertools import batched
from pathlib import Path
from uuid import uuid4

from ..paths import project_root
from . import documents
from .adapters import postgres
from .documents import Document
from .ports import (
    EmbeddedDocument,
    Embedder,
    FailureReplacement,
    IndexFailure,
    IndexOutcome,
    SearchIndex,
)

EMBED_BATCH_SIZE = 20
ERROR_FILE = Path("data/unspecialty/index-errors.jsonl")
logger = logging.getLogger(__name__)


@dataclass
class IndexResult:
    run_id: str = field(default_factory=lambda: uuid4().hex)
    snapshot_id: str | None = None
    total: int = 0
    prepared: int = 0
    embedded: int = 0
    embed_requests: int = 0
    replacement: IndexOutcome = "unchanged"
    failure: IndexFailure | None = None


def write_error(result: IndexResult, path: Path | None = None) -> Path:
    """Persist a structured index failure as JSONL without secrets or document bodies."""
    assert result.failure is not None
    failure = result.failure
    record: dict[str, object] = {
        "run_id": result.run_id,
        "snapshot_id": result.snapshot_id,
        "stage": failure.stage,
        "kind": failure.kind,
        "reason": failure.reason,
        "status": failure.status,
        "total": result.total,
        "prepared": result.prepared,
        "embedded": result.embedded,
        "embed_requests": result.embed_requests,
        "replacement": result.replacement,
    }
    if failure.batch_index is not None:
        record["batch_index"] = failure.batch_index
    if failure.documents:
        record["products"] = [
            {"product_no": doc.product_no, "code": doc.code}
            for doc in failure.documents
        ]
    path = path or project_root() / ERROR_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def run(
    embedder: Embedder,
    store: SearchIndex,
    *,
    batch_size: int = EMBED_BATCH_SIZE,
) -> IndexResult:
    result = IndexResult()
    if batch_size < 1:
        result.failure = IndexFailure("configure", "invalid_batch_size", kind="input")
        return result

    stage = "read"
    current_batch: tuple[Document, ...] = ()
    current_batch_index: int | None = None
    logger.info("index_started", extra={"run_id": result.run_id, "context": {}})
    try:
        products = postgres.read_products()
        result.total = len(products)
        if not products:
            raise IndexFailure(stage, "empty_catalog", kind="data")
        result.snapshot_id = products[0].source.snapshot_id

        stage = "document"
        docs: list[Document] = []
        for product in products:
            try:
                docs.extend(documents.build_units(product))
            except Exception as error:
                source = product.source
                raise IndexFailure(
                    stage,
                    type(error).__name__,
                    kind="internal",
                    documents=(
                        Document(
                            source.product_no,
                            source.code,
                            source.snapshot_id,
                            source.page_url,
                            "",
                        ),
                    ),
                ) from error
            result.prepared += 1

        stage = "prepare"
        store.check_ready()

        stage = "embed"
        rows: list[EmbeddedDocument] = []
        for batch_index, batch in enumerate(batched(docs, batch_size), start=1):
            current_batch = batch
            current_batch_index = batch_index
            result.embed_requests += 1
            vectors = embedder.embed_batch([doc.text for doc in batch])
            if len(vectors) != len(batch):
                raise IndexFailure(
                    stage,
                    "unexpected_embedding_count",
                    documents=batch,
                    batch_index=batch_index,
                )
            for doc, vector in zip(batch, vectors, strict=True):
                rows.append(EmbeddedDocument(doc, vector))
            result.embedded += len(batch)
        current_batch = ()
        current_batch_index = None

        stage = "store"
        store.replace(rows)
        result.replacement = "replaced"
    except IndexFailure as error:
        result.replacement = error.replacement
        if not error.documents and current_batch:
            error.documents = current_batch
        if error.batch_index is None and current_batch_index is not None:
            error.batch_index = current_batch_index
        result.failure = error
    except postgres.StorageError as error:
        result.failure = IndexFailure(error.stage, error.code)
    except KeyboardInterrupt:
        replacement: FailureReplacement = "unknown" if stage == "store" else "unchanged"
        result.replacement = replacement
        result.failure = IndexFailure(
            stage,
            "interrupted",
            kind="interrupted",
            documents=current_batch,
            batch_index=current_batch_index,
            replacement=replacement,
        )
    except Exception as error:  # noqa: BLE001
        replacement = "unknown" if stage == "store" else "unchanged"
        result.replacement = replacement
        result.failure = IndexFailure(
            stage,
            type(error).__name__,
            kind="internal",
            documents=current_batch,
            batch_index=current_batch_index,
            replacement=replacement,
        )
    return result
