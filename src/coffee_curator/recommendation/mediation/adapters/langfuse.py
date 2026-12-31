"""Langfuse v5 observability decorators for Curatorial Mediation RAG."""

import logging
import os
from contextlib import ExitStack
from typing import TYPE_CHECKING, Self

from ....knowledge import KnowledgeRepository
from ....log_context import bind_run_id
from ....understanding.models import RequestUnderstanding, TokenUsage
from ...adapters.langfuse import (
    _connect_client,
    _observation,
    _safe_shutdown,
    _safe_trace_id,
    _warn,
)
from .. import service
from ..models import (
    CuratorialMediation,
    MediationResult,
    RetrievalOutcome,
    RetrievalPlan,
)
from ..ports import (
    CuratorialMediator,
    HybridBeanRetriever,
    RequestUnderstander,
    RetrievalPlanner,
)

if TYPE_CHECKING:
    from langfuse import Langfuse

logger = logging.getLogger(__name__)


def _usage_summary(usage: TokenUsage | None) -> dict[str, int | None] | None:
    """Use mask-safe keys (avoid 'token' substring so mask_sensitive preserves counts)."""
    if usage is None:
        return None
    return {
        "input_count": usage.prompt_tokens,
        "output_count": usage.completion_tokens,
        "total_count": usage.total_tokens,
    }


class TracingUnderstander:
    """Decorator recording Stage 1 Request Understanding claims, model, and usage."""

    def __init__(
        self,
        inner: RequestUnderstander,
        client: Langfuse,
        *,
        model: str,
        knowledge_unit_count: int,
    ) -> None:
        self._inner = inner
        self._client = client
        self._model = model
        self._knowledge_unit_count = knowledge_unit_count

    def understand(self, query: str) -> RequestUnderstanding:
        with _observation(
            self._client,
            name="request-understanding",
            as_type="generation",
            input_data={
                "query": query,
                "knowledge_unit_count": self._knowledge_unit_count,
            },
            model=self._model,
        ) as obs:
            result = self._inner.understand(query)
            obs.update(
                output={
                    "claims": [claim.to_dict() for claim in result.claims],
                    "cited_knowledge_ids": list(result.cited_knowledge_ids),
                    "unknown_knowledge_ids": list(result.unknown_knowledge_ids),
                },
                metadata={
                    "claim_count": len(result.claims),
                    "usage_summary": _usage_summary(result.usage),
                },
            )
            return result


class TracingRetrievalPlanner:
    """Decorator recording Stage 2 retrieval strategy, hard constraints, and tracks."""

    def __init__(
        self,
        inner: RetrievalPlanner,
        client: Langfuse,
        *,
        model: str,
    ) -> None:
        self._inner = inner
        self._client = client
        self._model = model

    def plan(
        self,
        query: str,
        understanding: RequestUnderstanding,
        knowledge: KnowledgeRepository,
    ) -> RetrievalPlan:
        with _observation(
            self._client,
            name="retrieval-planning",
            as_type="generation",
            input_data={
                "query": query,
                "claims_count": len(understanding.claims),
                "cited_knowledge_ids": list(understanding.cited_knowledge_ids),
            },
            model=self._model,
        ) as obs:
            plan = self._inner.plan(query, understanding, knowledge)
            obs.update(
                output={
                    "mediation_strategy": plan.mediation_strategy,
                    "strategy_reason": plan.strategy_reason,
                    "hard_constraints": plan.hard_constraints.to_dict(),
                    "tracks": [t.to_dict() for t in plan.tracks],
                    "avoid_notes": list(plan.avoid_notes),
                    "reference_product_names": list(plan.reference_product_names),
                    "requested_knowledge_ids": list(plan.requested_knowledge_ids),
                },
                metadata={
                    "track_count": len(plan.tracks),
                    "usage_summary": _usage_summary(plan.usage),
                },
            )
            return plan


class TracingHybridRetriever:
    """Decorator recording Stage 3 per-path hits, hard-filter exclusions, and merged candidates."""

    def __init__(
        self,
        inner: HybridBeanRetriever,
        client: Langfuse,
        *,
        embedding_model: str,
    ) -> None:
        self._inner = inner
        self._client = client
        self._embedding_model = embedding_model

    def retrieve(self, plan: RetrievalPlan, *, top_k: int) -> RetrievalOutcome:
        with _observation(
            self._client,
            name="hybrid-retrieval",
            as_type="retriever",
            input_data={
                "strategy": plan.mediation_strategy,
                "top_k": top_k,
                "hard_constraints": plan.hard_constraints.to_dict(),
                "tracks": [t.to_dict() for t in plan.tracks],
                "embedding_model": self._embedding_model,
            },
        ) as obs:
            outcome = self._inner.retrieve(plan, top_k=top_k)
            obs.update(
                output={
                    "skipped": outcome.skipped,
                    "skip_reason": outcome.skip_reason,
                    "snapshot_id": outcome.snapshot_id,
                    "catalog_size": outcome.catalog_size,
                    "candidate_product_ids": list(outcome.candidate_product_ids),
                    "candidates": [c.to_summary_dict() for c in outcome.candidates],
                    "path_hits": [h.to_dict() for h in outcome.path_hits],
                    "hard_filter_excluded_count": len(outcome.hard_filter_excluded_ids),
                    "reference_product_ids": [
                        f"{p.source.product_no}:{p.source.code}"
                        for p in outcome.reference_products
                    ],
                },
                metadata={
                    "retrieved_count": len(outcome.candidates),
                    "path_hit_count": len(outcome.path_hits),
                },
            )
            return outcome


class TracingCuratorialMediator:
    """Decorator recording Stage 4 assessments, conflict handling, links, and final answer."""

    def __init__(
        self,
        inner: CuratorialMediator,
        client: Langfuse,
        *,
        model: str,
    ) -> None:
        self._inner = inner
        self._client = client
        self._model = model

    def mediate(
        self,
        query: str,
        understanding: RequestUnderstanding,
        plan: RetrievalPlan,
        retrieval: RetrievalOutcome,
        knowledge: KnowledgeRepository,
    ) -> CuratorialMediation:
        with _observation(
            self._client,
            name="curatorial-mediation",
            as_type="generation",
            input_data={
                "query": query,
                "strategy": plan.mediation_strategy,
                "candidate_product_ids": list(retrieval.candidate_product_ids),
                "knowledge_unit_count": len(knowledge.units),
            },
            model=self._model,
        ) as obs:
            mediation = self._inner.mediate(
                query, understanding, plan, retrieval, knowledge
            )
            obs.update(
                output={
                    "assessments": [a.to_dict() for a in mediation.assessments],
                    "recommended_product_ids": list(mediation.recommended_product_ids),
                    "alternative_product_ids": list(mediation.alternative_product_ids),
                    "comparison_product_ids": list(mediation.comparison_product_ids),
                    "used_knowledge_ids": list(mediation.used_knowledge_ids),
                    "unknown_knowledge_ids": list(mediation.unknown_knowledge_ids),
                    "constraint_conflict_note": mediation.constraint_conflict_note,
                    "missing_information_guidance": mediation.missing_information_guidance,
                    "verified_links": [
                        link.to_dict() for link in mediation.verified_links
                    ],
                    "answer": mediation.answer,
                },
                metadata={
                    "recommended_count": len(mediation.recommended_product_ids),
                    "alternative_count": len(mediation.alternative_product_ids),
                    "usage_summary": _usage_summary(mediation.usage),
                },
            )
            return mediation


class MediationLangfuseTracer:
    """Manages Langfuse lifecycle, root curatorial trace, fail-open, and run_id correlation."""

    def __init__(
        self,
        client: Langfuse | None,
        *,
        understanding_model: str = "",
        mediation_model: str = "",
        embedding_model: str = "",
        version: str = "unknown",
    ) -> None:
        self._client = client
        self._understanding_model = understanding_model
        self._mediation_model = mediation_model
        self._embedding_model = embedding_model
        self._version = version
        self._run_id_stack = ExitStack()
        self.trace_id: str | None = None

    @property
    def enabled(self) -> bool:
        return self._client is not None

    @classmethod
    def disabled(cls) -> Self:
        return cls(None)

    @classmethod
    def from_environment(
        cls,
        *,
        understanding_model: str,
        mediation_model: str,
        embedding_model: str,
        version: str | None = None,
    ) -> Self:
        if os.getenv("LANGFUSE_TRACING_ENABLED", "false").strip().lower() != "true":
            return cls.disabled()

        connected = _connect_client(version)
        if connected is None:
            return cls.disabled()
        client, app_version = connected
        return cls(
            client,
            understanding_model=understanding_model,
            mediation_model=mediation_model,
            embedding_model=embedding_model,
            version=app_version,
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        try:
            if self._client is None:
                return
            try:
                self._client.flush()
            except Exception as exc:  # noqa: BLE001
                _warn("langfuse_flush_failed", reason=type(exc).__name__)
            _safe_shutdown(self._client)
        finally:
            self._run_id_stack.close()

    def recommend(
        self,
        query: str,
        *,
        understander: RequestUnderstander,
        planner: RetrievalPlanner,
        retriever: HybridBeanRetriever,
        mediator: CuratorialMediator,
        knowledge: KnowledgeRepository,
        top_k: int = service.DEFAULT_TOP_K,
    ) -> MediationResult:
        if self._client is None:
            return service.curate_recommend(
                query,
                understander=understander,
                planner=planner,
                retriever=retriever,
                mediator=mediator,
                knowledge=knowledge,
                top_k=top_k,
            )

        client = self._client
        with _observation(
            client,
            name="curatorial-recommendation",
            as_type="span",
            input_data={"query": query.strip()},
            version=self._version,
        ) as obs:
            if not obs.active:
                return service.curate_recommend(
                    query,
                    understander=understander,
                    planner=planner,
                    retriever=retriever,
                    mediator=mediator,
                    knowledge=knowledge,
                    top_k=top_k,
                )

            trace_id = _safe_trace_id(client)
            self.trace_id = trace_id
            if trace_id:
                self._run_id_stack.enter_context(bind_run_id(trace_id))
                logger.info(
                    "curatorial_recommendation_traced",
                    extra={
                        "context": {
                            "trace_id": trace_id,
                            "version": self._version,
                        }
                    },
                )

            result = service.curate_recommend(
                query,
                understander=TracingUnderstander(
                    understander,
                    client,
                    model=self._understanding_model,
                    knowledge_unit_count=len(knowledge.units),
                ),
                planner=TracingRetrievalPlanner(
                    planner,
                    client,
                    model=self._mediation_model,
                ),
                retriever=TracingHybridRetriever(
                    retriever,
                    client,
                    embedding_model=self._embedding_model,
                ),
                mediator=TracingCuratorialMediator(
                    mediator,
                    client,
                    model=self._mediation_model,
                ),
                knowledge=knowledge,
                top_k=top_k,
            )
            obs.update(
                output={
                    "answer": result.answer,
                    "strategy": result.plan.mediation_strategy,
                    "recommended_product_ids": list(
                        result.mediation.recommended_product_ids
                    ),
                    "alternative_product_ids": list(
                        result.mediation.alternative_product_ids
                    ),
                    "comparison_product_ids": list(
                        result.mediation.comparison_product_ids
                    ),
                    "verified_links": [
                        link.to_dict() for link in result.mediation.verified_links
                    ],
                },
                metadata={
                    "version": self._version,
                    "snapshot_id": result.snapshot_id,
                    "knowledge_sha256": knowledge.content_sha256,
                    "understanding_model": self._understanding_model,
                    "mediation_model": self._mediation_model,
                    "embedding_model": self._embedding_model,
                    "top_k": top_k,
                    "retrieved_count": len(result.retrieval.candidates),
                    "retrieval_skipped": result.retrieval.skipped,
                    "elapsed_ms": result.elapsed_ms,
                    "usage_summary": _usage_summary(result.total_usage),
                },
            )
            return result
