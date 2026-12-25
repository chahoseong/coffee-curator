"""Publish only verified, complete product collections via one Weaviate alias."""

import os
import re
from math import isclose
from uuid import uuid4

from weaviate import WeaviateClient, connect_to_local
from weaviate.classes.config import Configure, DataType, Property, VectorDistances

from .documents import Document
from .ports import EmbeddedDocument, IndexFailure

ALIAS = "CoffeeProducts"
_PREFIX = "CoffeeCuratorBuild_"
_OWNER = "Coffee Curator: disposable product search index"


def _properties(doc: Document) -> dict[str, str | int]:
    return {
        "text": doc.text,
        "productNo": doc.product_no,
        "code": doc.code,
        "snapshotId": doc.snapshot_id,
    }


def _create(client: WeaviateClient, name: str) -> None:
    client.collections.create(
        name=name,
        description=_OWNER,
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
            )
        ],
    )


def _verify(client: WeaviateClient, name: str, rows: list[EmbeddedDocument]) -> None:
    expected = {row.document.id: row for row in rows}
    collection = client.collections.use(name)
    for obj in collection.iterator(include_vector=True):
        row = expected.pop(obj.uuid, None)
        if row is None:
            raise IndexFailure("verify", "unexpected_object")
        if obj.properties != _properties(row.document):
            raise IndexFailure("verify", "document_mismatch", document=row.document)
        vector = obj.vector.get("default", [])
        if (
            not any(vector)
            or len(vector) != len(row.vector)
            or not all(
                isinstance(actual, float)
                and isclose(actual, sent, rel_tol=1e-6, abs_tol=1e-8)
                for actual, sent in zip(vector, row.vector, strict=True)
            )
        ):
            raise IndexFailure("verify", "vector_mismatch", document=row.document)
    if expected:
        raise IndexFailure(
            "verify",
            "missing_document",
            document=next(iter(expected.values())).document,
        )


def _target(client: WeaviateClient) -> str | None:
    alias = client.alias.get(alias_name=ALIAS)
    return alias.collection if alias else None


def _publish(client: WeaviateClient, previous: str | None, candidate: str) -> None:
    # A lost HTTP acknowledgement can mean the change was already committed.
    failure: Exception | None = None
    try:
        if previous is None:
            client.alias.create(alias_name=ALIAS, target_collection=candidate)
        else:
            client.alias.update(alias_name=ALIAS, new_target_collection=candidate)
    except Exception as error:  # noqa: BLE001 - confirm the remote outcome before reporting failure
        failure = error
    try:
        current = _target(client)
    except Exception as error:
        raise IndexFailure(
            "publish", "alias_unconfirmed", replacement="unknown", collection=candidate
        ) from error
    if current == candidate:
        return
    if current != previous:
        raise IndexFailure(
            "publish",
            "alias_changed_externally",
            replacement="unknown",
            collection=candidate,
        ) from failure
    raise IndexFailure(
        "publish", "alias_not_switched", collection=candidate
    ) from failure


def _cleanup(client: WeaviateClient, active: str) -> str | None:
    try:
        protected = {alias.collection for alias in client.alias.list_all().values()}
        if active not in protected:
            return "cleanup_skipped"
        for name in client.collections.list_all(simple=True):
            if name in protected or not re.fullmatch(_PREFIX + r"[a-f0-9]{32}", name):
                continue
            if client.collections.use(name).config.get().description == _OWNER:
                client.collections.delete(name)
    except Exception:  # noqa: BLE001 - a confirmed publication must stay successful
        return "cleanup_failed"
    return None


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
        # Detect an unavailable local DB before spending the Hub request budget.
        with self._connect() as client:
            try:
                if _target(client) is None and client.collections.exists(ALIAS):
                    raise IndexFailure(
                        "prepare", "collection_blocks_alias", kind="input"
                    )
            except IndexFailure:
                raise
            except Exception as error:
                raise IndexFailure("prepare", type(error).__name__) from error

    def replace(self, documents: list[EmbeddedDocument]) -> str | None:
        if not documents or len({row.document.id for row in documents}) != len(
            documents
        ):
            raise IndexFailure("validate", "empty_or_duplicate_documents", kind="data")
        client = self._connect()
        try:
            return self._build(client, documents)
        finally:
            client.close()

    def _build(
        self, client: WeaviateClient, documents: list[EmbeddedDocument]
    ) -> str | None:
        name = _PREFIX + uuid4().hex
        stage = "prepare"
        current = None
        try:
            previous = _target(client)
            stage = "create"
            _create(client, name)
            stage = "insert"
            collection = client.collections.use(name)
            for row in documents:
                current = row.document
                collection.data.insert(
                    uuid=current.id, properties=_properties(current), vector=row.vector
                )
            current = None
            stage = "verify"
            _verify(client, name, documents)
            stage = "publish"
            _publish(client, previous, name)
        except Exception as error:
            if stage in {"insert", "verify"}:
                try:
                    client.collections.delete(name)
                except Exception:  # noqa: BLE001 - keep the original failure for diagnosis
                    # This run-specific name identifies the orphan for cleanup.
                    stage += "_cleanup_pending"
            if isinstance(error, IndexFailure):
                error.collection = name
                raise
            raise IndexFailure(
                stage, type(error).__name__, document=current, collection=name
            ) from error
        return _cleanup(client, name)
