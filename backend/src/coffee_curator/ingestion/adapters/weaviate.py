"""Weaviate search index adapter using atomic alias replacement."""

import logging
import os
from uuid import uuid4

from weaviate import WeaviateClient, connect_to_local
from weaviate.classes.config import Configure, DataType, Property, VectorDistances

from ..documents import Document
from ..ports import EmbeddedDocument, FailureReplacement, IndexFailure

ALIAS = "CoffeeProducts"
_PREFIX = "CoffeeCuratorBuild_"
logger = logging.getLogger(__name__)


def _properties(doc: Document) -> dict[str, str | int]:
    return {
        "text": doc.text,
        "productNo": doc.product_no,
        "code": doc.code,
        "snapshotId": doc.snapshot_id,
        "pageUrl": doc.page_url,
    }


def _create_collection(client: WeaviateClient, name: str) -> None:
    client.collections.create(
        name=name,
        vector_config=Configure.Vectors.self_provided(
            vector_index_config=Configure.VectorIndex.flat(
                distance_metric=VectorDistances.COSINE
            )
        ),
        properties=[
            Property(
                name=field,
                data_type=kind,
                index_filterable=False,
                index_searchable=False,
            )
            for field, kind in (
                ("text", DataType.TEXT),
                ("productNo", DataType.INT),
                ("code", DataType.TEXT),
                ("snapshotId", DataType.TEXT),
                ("pageUrl", DataType.TEXT),
            )
        ],
    )


class WeaviateIndex:
    def __init__(self, host: str, http_port: int, grpc_port: int) -> None:
        self.host = host
        self.http_port = http_port
        self.grpc_port = grpc_port

    @classmethod
    def from_environment(cls) -> WeaviateIndex:
        try:
            http_port = int(os.getenv("WEAVIATE_HTTP_PORT", "8081"))
            grpc_port = int(os.getenv("WEAVIATE_GRPC_PORT", "50051"))
        except ValueError as error:
            raise IndexFailure(
                "configure", "invalid_weaviate_ports", kind="input"
            ) from error
        host = os.getenv("WEAVIATE_HOST", "127.0.0.1")
        if not host or not (0 < http_port < 65536 and 0 < grpc_port < 65536):
            raise IndexFailure("configure", "invalid_weaviate_address", kind="input")
        return cls(host, http_port, grpc_port)

    def _connect(self) -> WeaviateClient:
        try:
            return connect_to_local(
                host=self.host, port=self.http_port, grpc_port=self.grpc_port
            )
        except Exception as error:
            raise IndexFailure("connect_weaviate", type(error).__name__) from error

    def check_ready(self) -> None:
        with self._connect() as client:
            try:
                alias = client.alias.get(alias_name=ALIAS)
                if alias is None and client.collections.exists(ALIAS):
                    raise IndexFailure(
                        "prepare", "collection_blocks_alias", kind="input"
                    )
            except IndexFailure:
                raise
            except Exception as error:
                raise IndexFailure("prepare", type(error).__name__) from error

    def replace(self, documents: list[EmbeddedDocument]) -> None:
        if not documents or len({row.document.id for row in documents}) != len(
            documents
        ):
            raise IndexFailure("validate", "empty_or_duplicate_documents", kind="data")

        candidate = _PREFIX + uuid4().hex
        stage = "prepare"
        current: Document | None = None
        with self._connect() as client:
            try:
                existing = client.alias.get(alias_name=ALIAS)
                previous = existing.collection if existing else None

                stage = "create"
                _create_collection(client, candidate)

                stage = "insert"
                collection = client.collections.use(candidate)
                for row in documents:
                    current = row.document
                    collection.data.insert(
                        uuid=current.id,
                        properties=_properties(current),
                        vector=row.vector,
                    )
                current = None

                stage = "publish"
                if previous is None:
                    client.alias.create(alias_name=ALIAS, target_collection=candidate)
                else:
                    client.alias.update(
                        alias_name=ALIAS, new_target_collection=candidate
                    )
            except Exception as error:
                if stage == "insert":
                    try:
                        client.collections.delete(candidate)
                    except Exception:  # noqa: BLE001
                        logger.warning(
                            "cleanup_failed_candidate",
                            extra={"context": {"collection": candidate}},
                        )
                if isinstance(error, IndexFailure):
                    raise
                replacement: FailureReplacement = (
                    "unknown" if stage == "publish" else "unchanged"
                )
                raise IndexFailure(
                    stage,
                    type(error).__name__,
                    documents=(current,) if current else (),
                    replacement=replacement,
                ) from error

            if previous and previous != candidate:
                try:
                    client.collections.delete(previous)
                except Exception:  # noqa: BLE001
                    logger.warning(
                        "cleanup_previous_failed",
                        extra={"context": {"collection": previous}},
                    )
