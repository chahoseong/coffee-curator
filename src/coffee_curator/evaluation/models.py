"""Domain models and structured errors for RAG retrieval evaluation."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

type ErrorKind = Literal["input", "data", "external_dependency", "internal"]
type EvaluationStatus = Literal["active", "deferred"]
type ItemOutcomeStatus = Literal["ok", "generation_failed", "retrieval_failed"]

DEFAULT_DATASET_PATH = Path("evals/datasets/coffee-recommendation-v1.json")


@dataclass(frozen=True)
class EvalEvidence:
    product_id: str
    reason: str
    excerpts: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "product_id": self.product_id,
            "reason": self.reason,
            "excerpts": list(self.excerpts),
        }


@dataclass(frozen=True)
class EvalItem:
    id: str
    query: str
    reference_context_ids: tuple[str, ...]
    comparison_product_ids: tuple[str, ...]
    question_types: tuple[str, ...]
    expression_tags: tuple[str, ...]
    source_product_ids: tuple[str, ...]
    domain_knowledge_level: str
    evaluation_status: EvaluationStatus
    deferral_reason: str | None
    evidence: tuple[EvalEvidence, ...]
    raw_metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_active(self) -> bool:
        return self.evaluation_status == "active"

    @property
    def is_comparison(self) -> bool:
        return bool(self.comparison_product_ids)


@dataclass(frozen=True)
class EvalDataset:
    name: str
    version: str
    snapshot_id: str
    source_path: Path
    content_sha256: str
    items: tuple[EvalItem, ...]

    @property
    def langfuse_name(self) -> str:
        return f"{self.name}-{self.version}"

    @property
    def active_items(self) -> tuple[EvalItem, ...]:
        return tuple(item for item in self.items if item.is_active)

    @property
    def deferred_items(self) -> tuple[EvalItem, ...]:
        return tuple(item for item in self.items if not item.is_active)

    @property
    def active_reference_count(self) -> int:
        return sum(len(item.reference_context_ids) for item in self.active_items)

    def langfuse_item_id(self, question_id: str) -> str:
        return f"{self.langfuse_name}:{question_id}"


@dataclass(frozen=True)
class RetrievalScores:
    success: float | None
    precision: float | None
    recall: float | None
    metric_errors: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ItemOutcome:
    question_id: str
    query: str
    status: ItemOutcomeStatus
    retrieved_product_ids: tuple[str, ...]
    reference_context_ids: tuple[str, ...]
    comparison_product_ids: tuple[str, ...]
    answer: str | None = None
    trace_id: str | None = None
    scores: RetrievalScores | None = None
    error_stage: str | None = None
    error_kind: str | None = None
    error_reason: str | None = None
    error_status: int | None = None


@dataclass(frozen=True)
class AggregateScores:
    retrieval_success_rate: float | None
    precision_macro: float | None
    recall_macro: float | None
    success_valid_count: int
    precision_valid_count: int
    recall_valid_count: int


@dataclass(frozen=True)
class DatasetSyncSummary:
    dataset_name: str
    dataset_version: str
    snapshot_id: str
    content_sha256: str
    total_items: int
    active_items: int
    deferred_items: int
    active_reference_count: int


@dataclass(frozen=True)
class EvaluationSummary:
    experiment_name: str
    run_name: str
    experiment_id: str | None
    experiment_url: str | None
    dataset_name: str
    dataset_version: str
    dataset_sha256: str
    snapshot_id: str
    git_commit: str
    top_k: int
    embedding_model: str
    chat_model: str
    ragas_version: str
    langfuse_sdk_version: str
    total_items: int
    deferred_count: int
    target_count: int
    succeeded_count: int
    generation_failed_count: int
    retrieval_failed_count: int
    metric_error_count: int
    aggregates: AggregateScores
    outcomes: tuple[ItemOutcome, ...]


class EvaluationError(Exception):
    """Structured failure raised across the Evaluation boundary."""

    def __init__(
        self,
        stage: str,
        reason: str,
        *,
        kind: ErrorKind = "internal",
        detail: str | None = None,
    ) -> None:
        super().__init__(reason if detail is None else f"{reason}: {detail}")
        self.stage = stage
        self.reason = reason
        self.kind = kind
        self.detail = detail
