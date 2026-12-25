"""Index depends on dense embeddings and complete replacement, independent of vendors."""

from dataclasses import dataclass
from typing import Protocol

from .documents import Document


@dataclass(frozen=True)
class EmbeddedDocument:
    document: Document
    vector: list[float]


class Embedder(Protocol):
    def embed(self, text: str) -> list[float]: ...


class SearchIndex(Protocol):
    def check_ready(self) -> None: ...

    def replace(self, documents: list[EmbeddedDocument]) -> str | None:
        """Publish a verified set and optionally report a post-publication cleanup warning."""
        ...


class IndexFailure(Exception):
    """Only controlled codes and source identifiers cross the CLI boundary."""

    def __init__(
        self,
        stage: str,
        reason: str,
        *,
        kind: str = "external_dependency",
        document: Document | None = None,
        attempts: int = 1,
        status: int | None = None,
        replacement: str = "unchanged",
        collection: str | None = None,
    ) -> None:
        super().__init__(reason)
        self.stage = stage
        self.reason = reason
        self.kind = kind
        self.document = document
        self.attempts = attempts
        self.status = status
        self.replacement = replacement
        self.collection = collection
