"""Ports that decouple indexing from embedding and vector store vendors."""

from dataclasses import dataclass
from typing import Literal, Protocol

from .documents import Document

type IndexOutcome = Literal["replaced", "unchanged", "unknown"]
type FailureReplacement = Literal["unchanged", "unknown"]


@dataclass(frozen=True)
class EmbeddedDocument:
    document: Document
    vector: list[float]


class Embedder(Protocol):
    def embed_batch(self, texts: list[str]) -> list[list[float]]: ...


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
        documents: tuple[Document, ...] = (),
        batch_index: int | None = None,
        status: int | None = None,
        replacement: FailureReplacement = "unchanged",
    ) -> None:
        super().__init__(reason)
        self.stage = stage
        self.reason = reason
        self.kind = kind
        self.documents = documents
        self.batch_index = batch_index
        self.status = status
        self.replacement: FailureReplacement = replacement
