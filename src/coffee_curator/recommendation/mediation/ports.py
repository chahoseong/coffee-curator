"""Ports decoupling Curatorial Mediation stages for testing and ablation experiments."""

from collections.abc import Sequence
from typing import Protocol

from ...knowledge import KnowledgeRepository
from ...understanding.models import ModelResponse, RequestUnderstanding
from .models import (
    CuratorialMediation,
    RetrievalOutcome,
    RetrievalPlan,
)


class MediationChatModel(Protocol):
    """JSON-oriented chat completion boundary for planning and mediation stages."""

    @property
    def model_name(self) -> str: ...

    def complete_json(self, system_prompt: str, user_prompt: str) -> ModelResponse: ...


class BatchQueryEmbedder(Protocol):
    """Batch query embedding boundary for multi-track semantic search."""

    @property
    def embedding_model(self) -> str: ...

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]: ...


class RequestUnderstander(Protocol):
    """Stage 1 boundary: interpret a user's natural language request."""

    def understand(self, query: str) -> RequestUnderstanding: ...


class RetrievalPlanner(Protocol):
    """Stage 2 boundary: turn understood request into strategy, constraints, and tracks."""

    def plan(
        self,
        query: str,
        understanding: RequestUnderstanding,
        knowledge: KnowledgeRepository,
    ) -> RetrievalPlan: ...


class HybridBeanRetriever(Protocol):
    """Stage 3 boundary: execute hybrid retrieval and return traceable candidates."""

    def retrieve(self, plan: RetrievalPlan, *, top_k: int) -> RetrievalOutcome: ...


class CuratorialMediator(Protocol):
    """Stage 4 boundary: interpret candidate curations, mediate, and compose answer."""

    def mediate(
        self,
        query: str,
        understanding: RequestUnderstanding,
        plan: RetrievalPlan,
        retrieval: RetrievalOutcome,
        knowledge: KnowledgeRepository,
    ) -> CuratorialMediation: ...
