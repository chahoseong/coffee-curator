"""Ports that decouple indexing from embedding and vector store vendors."""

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

    def replace(self, documents: list[EmbeddedDocument]) -> None: ...


class IndexFailure(Exception):
    """Structured failure raised across the Index boundary."""

    def __init__(
        self,
        stage: str,
        reason: str,
        *,
        kind: str = "external_dependency",
        document: Document | None = None,
        status: int | None = None,
    ) -> None:
        super().__init__(reason)
        self.stage = stage
        self.reason = reason
        self.kind = kind
        self.document = document
        self.status = status
