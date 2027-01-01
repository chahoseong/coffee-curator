"""Domain models and structured errors for RAG retrieval evaluation."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from coffee_curator.paths import ROOT

type ErrorKind = Literal["input", "data", "external_dependency", "internal"]
type EvaluationStatus = Literal["active", "deferred"]
type ItemOutcomeStatus = Literal["ok", "generation_failed", "retrieval_failed"]
type FaithfulnessStatus = Literal["scored", "unscoreable", "missing_input", "failed"]

DEFAULT_DATASET_PATH = ROOT / "evals/datasets/coffee-recommendation-v1.json"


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
        status: int | None = None,
    ) -> None:
        super().__init__(reason if detail is None else f"{reason}: {detail}")
        self.stage = stage
        self.reason = reason
        self.kind = kind
        self.detail = detail
        self.status = status


@dataclass(frozen=True)
class ExperimentAnswerItem:
    """Inputs extracted from an existing Langfuse experiment trace for answer evaluation."""

    question_id: str
    experiment_item_id: str
    trace_id: str
    root_observation_id: str | None
    task_observation_id: str | None
    user_input: str | None
    retrieved_contexts: tuple[str, ...]
    response: str | None


@dataclass(frozen=True)
class ExperimentSnapshot:
    """Metadata and answer items loaded from an existing Langfuse experiment."""

    experiment_id: str
    experiment_name: str
    dataset_id: str | None
    items: tuple[ExperimentAnswerItem, ...]


@dataclass(frozen=True)
class StatementVerdict:
    """Single atomic claim and NLI faithfulness verdict extracted by Ragas."""

    statement: str
    verdict: int
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "statement": self.statement,
            "verdict": self.verdict,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class FaithfulnessEvalOutput:
    """Result returned by a single Faithfulness evaluation call."""

    score: float | None
    statements: tuple[str, ...]
    verdicts: tuple[StatementVerdict, ...]
    llm_calls: int
    unscoreable_reason: str | None = None
    error_stage: str | None = None
    error_reason: str | None = None
    error_status: int | None = None


@dataclass(frozen=True)
class FaithfulnessAttempt:
    """Single Faithfulness evaluation attempt (initial or 1st retry) for one item."""

    attempt: int
    is_retry: bool
    status: FaithfulnessStatus
    score: float | None = None
    statements: tuple[str, ...] = ()
    verdicts: tuple[StatementVerdict, ...] = ()
    missing_statements: tuple[str, ...] = ()
    unexpected_statements: tuple[str, ...] = ()
    llm_calls: int = 0
    error_stage: str | None = None
    error_reason: str | None = None
    error_status: int | None = None


@dataclass(frozen=True)
class FaithfulnessItemOutcome:
    """Recorded outcome of evaluating one experiment item's answer faithfulness."""

    question_id: str
    experiment_item_id: str
    trace_id: str
    task_observation_id: str | None
    status: FaithfulnessStatus
    score: float | None = None
    statements: tuple[str, ...] = ()
    verdicts: tuple[StatementVerdict, ...] = ()
    missing_statements: tuple[str, ...] = ()
    unexpected_statements: tuple[str, ...] = ()
    llm_calls: int = 0
    attempts: tuple[FaithfulnessAttempt, ...] = ()
    retried: bool = False
    final_attempt: int = 0
    error_stage: str | None = None
    error_reason: str | None = None
    error_status: int | None = None
    score_recorded: bool = False
    record_error_stage: str | None = None
    record_error_reason: str | None = None


@dataclass(frozen=True)
class FaithfulnessSummary:
    """Run-level summary of an answer faithfulness evaluation run."""

    eval_run_id: str
    eval_label: str
    item_score_name: str
    run_score_name: str
    experiment_id: str
    experiment_name: str
    judge_model: str
    reasoning_effort: str
    max_tokens: int | None
    ragas_version: str
    langfuse_sdk_version: str
    evaluated_at: str
    duration_seconds: float
    total_llm_calls: int
    target_count: int
    initial_valid_count: int
    initial_failed_count: int
    retry_eligible_count: int
    retried_count: int
    retry_succeeded_count: int
    retry_failed_count: int
    valid_count: int
    failed_count: int
    unscoreable_count: int
    missing_input_count: int
    item_record_error_count: int
    record_error_count: int
    faithfulness_macro: float | None
    run_score_published: bool
    run_score_withheld_reason: str | None
    experiment_url: str | None
    outcomes: tuple[FaithfulnessItemOutcome, ...]
