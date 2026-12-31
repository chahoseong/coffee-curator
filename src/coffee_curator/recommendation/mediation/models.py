"""Domain models and structured errors for Curatorial Mediation RAG."""

from dataclasses import dataclass
from typing import Literal

from ...ingestion.documents import Document
from ...ingestion.models import CoffeeProduct
from ...understanding.models import RequestUnderstanding, TokenUsage
from ..models import RetrievedBean

type ErrorKind = Literal["input", "data", "external_dependency", "internal"]
type MediationStrategy = Literal[
    "direct_recommend",
    "recommend_with_alternatives",
    "advise_and_compare",
    "clarify_only",
]
type TrackRole = Literal[
    "direct_match",
    "constraint_match",
    "experience_alternative",
    "comparison_example",
    "reference_lookup",
]
type RetrievalPath = Literal["semantic", "structured", "lexical", "reference"]
type AssessmentDecision = Literal[
    "recommended",
    "alternative",
    "comparison_reference",
    "excluded",
]

VALID_MEDIATION_STRATEGIES: frozenset[str] = frozenset(
    {
        "direct_recommend",
        "recommend_with_alternatives",
        "advise_and_compare",
        "clarify_only",
    }
)
VALID_TRACK_ROLES: frozenset[str] = frozenset(
    {
        "direct_match",
        "constraint_match",
        "experience_alternative",
        "comparison_example",
        "reference_lookup",
    }
)
VALID_ASSESSMENT_DECISIONS: frozenset[str] = frozenset(
    {"recommended", "alternative", "comparison_reference", "excluded"}
)
VALID_ROAST_LEVELS: frozenset[str] = frozenset(
    {"Light", "Medium Light", "Medium", "Medium Dark", "Dark"}
)
VALID_CATEGORIES: frozenset[str] = frozenset(
    {"single-origin", "special-single", "blend", "unspecialty-blend"}
)


@dataclass(frozen=True)
class ProductConstraints:
    """Structured product attribute constraints (hard or soft)."""

    roast_levels: tuple[str, ...] = ()
    is_decaffeinated: bool | None = None
    categories: tuple[str, ...] = ()
    acidity_min: int | None = None
    acidity_max: int | None = None
    body_min: int | None = None
    body_max: int | None = None
    fermentation_min: int | None = None
    fermentation_max: int | None = None
    roasteries: tuple[str, ...] = ()

    def is_empty(self) -> bool:
        return (
            not self.roast_levels
            and self.is_decaffeinated is None
            and not self.categories
            and self.acidity_min is None
            and self.acidity_max is None
            and self.body_min is None
            and self.body_max is None
            and self.fermentation_min is None
            and self.fermentation_max is None
            and not self.roasteries
        )

    def to_dict(self) -> dict[str, object]:
        data: dict[str, object] = {}
        if self.roast_levels:
            data["roast_levels"] = list(self.roast_levels)
        if self.is_decaffeinated is not None:
            data["is_decaffeinated"] = self.is_decaffeinated
        if self.categories:
            data["categories"] = list(self.categories)
        if self.acidity_min is not None:
            data["acidity_min"] = self.acidity_min
        if self.acidity_max is not None:
            data["acidity_max"] = self.acidity_max
        if self.body_min is not None:
            data["body_min"] = self.body_min
        if self.body_max is not None:
            data["body_max"] = self.body_max
        if self.fermentation_min is not None:
            data["fermentation_min"] = self.fermentation_min
        if self.fermentation_max is not None:
            data["fermentation_max"] = self.fermentation_max
        if self.roasteries:
            data["roasteries"] = list(self.roasteries)
        return data


@dataclass(frozen=True)
class SearchTrack:
    """Single purpose-built retrieval track (e.g. constraint_match or experience_alternative)."""

    role: TrackRole
    semantic_query: str
    soft_preferences: ProductConstraints = ProductConstraints()
    lexical_keywords: tuple[str, ...] = ()
    rationale: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "role": self.role,
            "semantic_query": self.semantic_query,
            "soft_preferences": self.soft_preferences.to_dict(),
            "lexical_keywords": list(self.lexical_keywords),
            "rationale": self.rationale,
        }


@dataclass(frozen=True)
class RetrievalPlan:
    """Structured retrieval plan separating hard constraints from recommendation strategy."""

    mediation_strategy: MediationStrategy
    hard_constraints: ProductConstraints
    tracks: tuple[SearchTrack, ...]
    avoid_notes: tuple[str, ...] = ()
    reference_product_names: tuple[str, ...] = ()
    requested_knowledge_ids: tuple[str, ...] = ()
    strategy_reason: str = ""
    model_name: str = ""
    usage: TokenUsage | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "mediation_strategy": self.mediation_strategy,
            "hard_constraints": self.hard_constraints.to_dict(),
            "tracks": [track.to_dict() for track in self.tracks],
            "avoid_notes": list(self.avoid_notes),
            "reference_product_names": list(self.reference_product_names),
            "requested_knowledge_ids": list(self.requested_knowledge_ids),
            "strategy_reason": self.strategy_reason,
            "model_name": self.model_name,
            "usage": self.usage.to_dict() if self.usage is not None else None,
        }


@dataclass(frozen=True)
class PathHit:
    """Individual retrieval hit recorded per search path before merging."""

    path: RetrievalPath
    track_role: TrackRole
    product_id: str
    rank: int
    distance: float | None = None
    detail: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "path": self.path,
            "track_role": self.track_role,
            "product_id": self.product_id,
            "rank": self.rank,
            "distance": self.distance,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class RetrievedCandidate:
    """Single merged candidate product with provenance and lossless Naive RAG bridge."""

    rank: int
    product_id: str
    product: CoffeeProduct
    document: Document
    role: TrackRole
    matched_paths: tuple[RetrievalPath, ...]
    selection_rationale: str
    semantic_distance: float | None = None

    def to_retrieved_bean(self) -> RetrievedBean:
        """Convert to Naive RAG RetrievedBean for ablation comparison on identical candidates."""
        return RetrievedBean(
            product_no=self.product.source.product_no,
            code=self.product.source.code,
            snapshot_id=self.product.source.snapshot_id,
            page_url=self.product.source.page_url,
            text=self.document.text,
            distance=self.semantic_distance,
        )

    def to_summary_dict(self) -> dict[str, object]:
        return {
            "rank": self.rank,
            "product_id": self.product_id,
            "name": self.product.name,
            "roastery": self.product.roastery.name,
            "role": self.role,
            "matched_paths": list(self.matched_paths),
            "selection_rationale": self.selection_rationale,
            "semantic_distance": self.semantic_distance,
            "page_url": self.product.source.page_url,
            "snapshot_id": self.product.source.snapshot_id,
        }


@dataclass(frozen=True)
class RetrievalOutcome:
    """Full hybrid retrieval output including per-path hits and hard-filter exclusions."""

    skipped: bool
    skip_reason: str | None
    top_k: int
    snapshot_id: str | None
    catalog_size: int
    path_hits: tuple[PathHit, ...]
    hard_filter_excluded_ids: tuple[str, ...]
    candidates: tuple[RetrievedCandidate, ...]
    reference_products: tuple[CoffeeProduct, ...] = ()

    @property
    def candidate_product_ids(self) -> tuple[str, ...]:
        return tuple(candidate.product_id for candidate in self.candidates)

    def to_dict(self) -> dict[str, object]:
        return {
            "skipped": self.skipped,
            "skip_reason": self.skip_reason,
            "top_k": self.top_k,
            "snapshot_id": self.snapshot_id,
            "catalog_size": self.catalog_size,
            "candidate_product_ids": list(self.candidate_product_ids),
            "hard_filter_excluded_count": len(self.hard_filter_excluded_ids),
            "hard_filter_excluded_ids": list(self.hard_filter_excluded_ids),
            "reference_product_ids": [
                f"{p.source.product_no}:{p.source.code}"
                for p in self.reference_products
            ],
            "path_hits": [hit.to_dict() for hit in self.path_hits],
            "candidates": [
                candidate.to_summary_dict() for candidate in self.candidates
            ],
        }


@dataclass(frozen=True)
class CandidateAssessment:
    """Structured Curatorial Mediation assessment for one retrieved candidate."""

    product_id: str
    curation_understanding: str
    fit_points: tuple[str, ...]
    mismatches_or_gaps: tuple[str, ...]
    decision: AssessmentDecision
    priority: int | None
    decision_reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "product_id": self.product_id,
            "curation_understanding": self.curation_understanding,
            "fit_points": list(self.fit_points),
            "mismatches_or_gaps": list(self.mismatches_or_gaps),
            "decision": self.decision,
            "priority": self.priority,
            "decision_reason": self.decision_reason,
        }


@dataclass(frozen=True)
class VerifiedProductLink:
    """Programmatically bound product page link derived from verified CoffeeProduct."""

    product_id: str
    name: str
    roastery: str
    decision: AssessmentDecision
    page_url: str

    def to_dict(self) -> dict[str, object]:
        return {
            "product_id": self.product_id,
            "name": self.name,
            "roastery": self.roastery,
            "decision": self.decision,
            "page_url": self.page_url,
        }


@dataclass(frozen=True)
class CuratorialMediation:
    """Structured mediation judgment plus final answer with verified product links."""

    assessments: tuple[CandidateAssessment, ...]
    recommended_product_ids: tuple[str, ...]
    alternative_product_ids: tuple[str, ...]
    comparison_product_ids: tuple[str, ...]
    used_knowledge_ids: tuple[str, ...]
    unknown_knowledge_ids: tuple[str, ...]
    constraint_conflict_note: str | None
    missing_information_guidance: str | None
    answer_body: str
    verified_links: tuple[VerifiedProductLink, ...]
    answer: str
    model_name: str = ""
    usage: TokenUsage | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "assessments": [a.to_dict() for a in self.assessments],
            "recommended_product_ids": list(self.recommended_product_ids),
            "alternative_product_ids": list(self.alternative_product_ids),
            "comparison_product_ids": list(self.comparison_product_ids),
            "used_knowledge_ids": list(self.used_knowledge_ids),
            "unknown_knowledge_ids": list(self.unknown_knowledge_ids),
            "constraint_conflict_note": self.constraint_conflict_note,
            "missing_information_guidance": self.missing_information_guidance,
            "verified_links": [link.to_dict() for link in self.verified_links],
            "answer_body": self.answer_body,
            "answer": self.answer,
            "model_name": self.model_name,
            "usage": self.usage.to_dict() if self.usage is not None else None,
        }


@dataclass(frozen=True)
class MediationResult:
    """End-to-end result of Curatorial Mediation recommendation."""

    query: str
    snapshot_id: str | None
    understanding: RequestUnderstanding
    plan: RetrievalPlan
    retrieval: RetrievalOutcome
    mediation: CuratorialMediation
    total_usage: TokenUsage
    elapsed_ms: int

    @property
    def answer(self) -> str:
        return self.mediation.answer

    def to_dict(self) -> dict[str, object]:
        return {
            "query": self.query,
            "snapshot_id": self.snapshot_id,
            "elapsed_ms": self.elapsed_ms,
            "total_usage": self.total_usage.to_dict(),
            "understanding": self.understanding.to_dict(),
            "plan": self.plan.to_dict(),
            "retrieval": self.retrieval.to_dict(),
            "mediation": self.mediation.to_dict(),
        }


class MediationError(Exception):
    """Structured failure raised across the Curatorial Mediation boundary."""

    def __init__(
        self,
        stage: str,
        reason: str,
        *,
        kind: ErrorKind = "external_dependency",
        detail: str | None = None,
        status: int | None = None,
    ) -> None:
        super().__init__(reason if detail is None else f"{reason}: {detail}")
        self.stage = stage
        self.reason = reason
        self.kind = kind
        self.detail = detail
        self.status = status
