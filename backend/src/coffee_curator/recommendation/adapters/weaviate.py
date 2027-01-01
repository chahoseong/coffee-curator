"""Weaviate vector search adapter for coffee bean recommendation."""

import os

from weaviate import WeaviateClient, connect_to_local
from weaviate.classes.query import MetadataQuery

from ..models import RecommendationError, RetrievedBean

ALIAS = "CoffeeProducts"


class WeaviateRetriever:
    def __init__(self, host: str, http_port: int, grpc_port: int) -> None:
        self.host = host
        self.build_id: str | None = None
        self.http_port = http_port
        self.grpc_port = grpc_port

    @classmethod
    def from_environment(cls) -> WeaviateRetriever:
        try:
            http_port = int(os.getenv("WEAVIATE_HTTP_PORT", "8081"))
            grpc_port = int(os.getenv("WEAVIATE_GRPC_PORT", "50051"))
        except ValueError as error:
            raise RecommendationError(
                "configure", "invalid_weaviate_ports", kind="input"
            ) from error
        host = os.getenv("WEAVIATE_HOST", "127.0.0.1")
        if not host or not (0 < http_port < 65536 and 0 < grpc_port < 65536):
            raise RecommendationError(
                "configure", "invalid_weaviate_address", kind="input"
            )
        return cls(host, http_port, grpc_port)

    def _connect(self) -> WeaviateClient:
        try:
            return connect_to_local(
                host=self.host, port=self.http_port, grpc_port=self.grpc_port
            )
        except Exception as error:
            raise RecommendationError(
                "connect_weaviate", type(error).__name__
            ) from error

    def indexed_snapshot_ids(self) -> set[str]:
        with self._connect() as client:
            try:
                if (alias := client.alias.get(alias_name=ALIAS)) is None:
                    raise RecommendationError("retrieve", "index_not_found")
                collection = client.collections.use(alias.collection)
                snapshots: set[str] = set()
                for obj in collection.iterator(return_properties=["snapshotId"]):
                    snapshot_id = obj.properties.get("snapshotId")
                    if not isinstance(snapshot_id, str) or not snapshot_id:
                        raise RecommendationError(
                            "retrieve", "invalid_indexed_document", kind="data"
                        )
                    snapshots.add(snapshot_id)
                return snapshots
            except RecommendationError:
                raise
            except Exception as error:
                raise RecommendationError("retrieve", type(error).__name__) from error

    def search(self, vector: list[float], *, limit: int) -> list[RetrievedBean]:
        with self._connect() as client:
            try:
                if (alias := client.alias.get(alias_name=ALIAS)) is None:
                    raise RecommendationError("retrieve", "index_not_found")
                self.build_id = alias.collection
                response = client.collections.use(alias.collection).query.near_vector(
                    near_vector=vector,
                    limit=limit,
                    return_metadata=MetadataQuery(distance=True),
                )
            except RecommendationError:
                raise
            except Exception as error:
                raise RecommendationError("retrieve", type(error).__name__) from error

        beans: list[RetrievedBean] = []
        for obj in response.objects:
            props = obj.properties
            product_no = props.get("productNo")
            code = props.get("code")
            snapshot_id = props.get("snapshotId")
            page_url = props.get("pageUrl")
            text = props.get("text")
            if not (
                type(product_no) is int
                and isinstance(code, str)
                and isinstance(snapshot_id, str)
                and isinstance(page_url, str)
                and isinstance(text, str)
            ):
                raise RecommendationError(
                    "retrieve", "invalid_indexed_document", kind="data"
                )
            beans.append(
                RetrievedBean(
                    product_no=product_no,
                    code=code,
                    snapshot_id=snapshot_id,
                    page_url=page_url,
                    text=text,
                    distance=obj.metadata.distance,
                )
            )
        return beans
