"""Build a complete search index from the current PostgreSQL catalog."""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from . import documents, postgres
from .diagnostics import safe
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
    replacement: str = "unchanged"
    warning: str | None = None
    failure: IndexFailure | None = None

    def context(self) -> dict[str, object]:
        return {
            "snapshot_id": safe(self.snapshot_id),
            "total": self.total,
            "prepared": self.prepared,
            "embedded": self.embedded,
            "replacement": self.replacement,
        }

    def event(self, event: str, level: int = logging.INFO, **fields: object) -> None:
        logger.log(
            level,
            event,
            extra={"run_id": self.run_id, "context": {**self.context(), **fields}},
        )


def run(embedder: Embedder, store: SearchIndex) -> IndexResult:
    result = IndexResult()
    stage = "read"
    current: Document | None = None
    result.event("index_started")
    try:
        with postgres.index_input() as products:
            result.total = len(products)
            if not products:
                raise IndexFailure(stage, "empty_catalog", kind="data")
            result.snapshot_id = products[0].source.snapshot_id
            stage = "document"
            documents_to_embed = []
            for product in products:
                source = product.source
                if source.snapshot_id != result.snapshot_id:
                    raise IndexFailure(stage, "inconsistent_snapshot", kind="data")
                try:
                    document = documents.build(product)
                except Exception as error:
                    raise IndexFailure(
                        stage,
                        type(error).__name__,
                        kind="internal",
                        document=Document(
                            source.product_no, source.code, source.snapshot_id, ""
                        ),
                    ) from error
                documents_to_embed.append(document)
                result.prepared += 1
            result.event("documents_ready")
            stage = "prepare"
            store.check_ready()
            stage = "embed"
            rows = []
            for current in documents_to_embed:
                vector = embedder.embed(current.text)
                rows.append(EmbeddedDocument(current, vector))
                result.embedded += 1
                result.event(
                    "product_embedded",
                    logging.DEBUG,
                    product_no=current.product_no,
                    code=safe(current.code),
                )
            current = None
            stage = "store"
            result.event("vectors_ready")
            result.warning = store.replace(rows)
            result.replacement = "replaced"
    except IndexFailure as error:
        result.replacement = error.replacement
        if error.document is None:
            error.document = current
        result.failure = error
    except postgres.StorageError as error:
        result.failure = IndexFailure(error.stage, error.code)
    except KeyboardInterrupt:
        result.failure = IndexFailure(
            stage,
            "interrupted",
            kind="interrupted",
            document=current,
            replacement="unknown" if stage == "store" else "unchanged",
        )
    except Exception as error:  # noqa: BLE001 - sanitize unexpected exceptions at the CLI boundary
        result.failure = IndexFailure(
            stage,
            type(error).__name__,
            kind="internal",
            document=current,
            replacement="unknown" if stage == "store" else "unchanged",
        )
    return result
