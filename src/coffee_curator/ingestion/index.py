"""Build the search index from PostgreSQL products via Embedder and SearchIndex ports."""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from . import documents
from .adapters import postgres
from .documents import Document
from .ports import EmbeddedDocument, Embedder, IndexFailure, SearchIndex

ERROR_FILE = Path("data/unspecialty/index-errors.jsonl")
logger = logging.getLogger(__name__)


@dataclass
class IndexResult:
    run_id: str = field(default_factory=lambda: uuid4().hex)
    snapshot_id: str | None = None
    total: int = 0
    prepared: int = 0
    embedded: int = 0
    replaced: bool = False
    failure: IndexFailure | None = None


def write_error(result: IndexResult, path: Path = ERROR_FILE) -> Path:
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
        "replaced": result.replaced,
    }
    if failure.document:
        record.update(
            product_no=failure.document.product_no,
            code=failure.document.code,
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def run(embedder: Embedder, store: SearchIndex) -> IndexResult:
    result = IndexResult()
    stage = "read"
    current: Document | None = None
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
                docs.append(documents.build(product))
            except Exception as error:
                source = product.source
                raise IndexFailure(
                    stage,
                    type(error).__name__,
                    kind="internal",
                    document=Document(
                        source.product_no, source.code, source.snapshot_id, ""
                    ),
                ) from error
            result.prepared += 1

        stage = "prepare"
        store.check_ready()

        stage = "embed"
        rows: list[EmbeddedDocument] = []
        for current in docs:
            vector = embedder.embed(current.text)
            rows.append(EmbeddedDocument(current, vector))
            result.embedded += 1
        current = None

        stage = "store"
        store.replace(rows)
        result.replaced = True
    except IndexFailure as error:
        if error.document is None:
            error.document = current
        result.failure = error
    except postgres.StorageError as error:
        result.failure = IndexFailure(error.stage, error.code)
    except KeyboardInterrupt:
        result.failure = IndexFailure(
            stage, "interrupted", kind="interrupted", document=current
        )
    except Exception as error:  # noqa: BLE001
        result.failure = IndexFailure(
            stage, type(error).__name__, kind="internal", document=current
        )
    return result
