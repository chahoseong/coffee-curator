"""Domain models for user request understanding evaluation."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ...paths import ROOT
from ...understanding.models import RequestUnderstanding, TokenUsage

DEFAULT_UNDERSTANDING_DATASET_PATH = (
    ROOT / "evals/datasets/coffee-request-understanding-v1.json"
)
DEFAULT_UNDERSTANDING_JUDGE_PATH = (
    ROOT / "evals/judges/coffee-request-understanding-v1.json"
)

type MetricEvalStatus = Literal["scored", "unscoreable", "failed"]
type UnderstandingSystemStatus = Literal["ok", "failed"]


@dataclass(frozen=True)
class UnderstandingRubric:
    input: str
    completeness: str
    validity: str

    def to_dict(self) -> dict[str, str]:
        return {
            "input": self.input,
            "completeness": self.completeness,
            "validity": self.validity,
        }


@dataclass(frozen=True)
class UnderstandingDatasetItem:
    id: str
    query: str
    required: tuple[str, ...]
    allowed: str
    unsupported: str
    knowledge_ids: tuple[str, ...]
    source_url: str
    generation_context: str


@dataclass(frozen=True)
class UnderstandingDataset:
    name: str
    version: str
    status: str
    language: str
    knowledge_commit: str
    rubric: UnderstandingRubric
    source_path: Path
    content_sha256: str
    items: tuple[UnderstandingDatasetItem, ...]

    @property
    def langfuse_name(self) -> str:
        return f"{self.name}-{self.version}"

    def langfuse_item_id(self, question_id: str) -> str:
        return f"{self.langfuse_name}:{question_id}"


@dataclass(frozen=True)
class UnderstandingDatasetSyncSummary:
    dataset_name: str
    dataset_version: str
    knowledge_commit: str
    content_sha256: str
    total_items: int


@dataclass(frozen=True)
class JudgeCriterionConfig:
    input_fields: tuple[str, ...]
    instructions: str


@dataclass(frozen=True)
class UnderstandingJudgeConfig:
    model: str
    reasoning_effort: str
    temperature: float
    max_tokens: int
    completeness: JudgeCriterionConfig
    validity: JudgeCriterionConfig
    template: str
    source_path: Path
    content_sha256: str


@dataclass(frozen=True)
class JudgeRowVerdict:
    id: int
    verdict: int
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "verdict": self.verdict,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class MetricEvaluationResult:
    """Result of evaluating one criterion (completeness or validity) on one item."""

    status: MetricEvalStatus
    score: float | None
    verdicts: tuple[JudgeRowVerdict, ...]
    expected_count: int
    llm_calls: int
    usage: TokenUsage | None = None
    error_stage: str | None = None
    error_reason: str | None = None
    error_status: int | None = None
    detail: str | None = None


@dataclass(frozen=True)
class UnderstandingItemOutcome:
    """Recorded execution and evaluation result for a single dataset item."""

    question_id: str
    query: str
    system_status: UnderstandingSystemStatus
    understanding: RequestUnderstanding | None = None
    completeness: MetricEvaluationResult | None = None
    validity: MetricEvaluationResult | None = None
    trace_id: str | None = None
    system_error_stage: str | None = None
    system_error_kind: str | None = None
    system_error_reason: str | None = None
    system_error_status: int | None = None


@dataclass(frozen=True)
class UnderstandingEvalSummary:
    """Run-level summary of a user request understanding evaluation experiment."""

    experiment_name: str
    run_name: str
    experiment_id: str | None
    experiment_url: str | None
    dataset_name: str
    dataset_version: str
    dataset_sha256: str
    knowledge_commit: str
    knowledge_sha256: str
    judge_config_sha256: str
    understanding_model: str
    judge_model: str
    judge_reasoning_effort: str
    judge_temperature: float
    judge_max_tokens: int
    git_commit: str
    langfuse_sdk_version: str
    evaluated_at: str
    duration_seconds: float
    target_count: int
    system_succeeded_count: int
    system_failed_count: int
    completeness_valid_count: int
    completeness_failed_count: int
    completeness_macro: float | None
    validity_valid_count: int
    validity_unscoreable_count: int
    validity_failed_count: int
    validity_macro: float | None
    understanding_llm_calls: int
    completeness_llm_calls: int
    validity_llm_calls: int
    understanding_usage: TokenUsage
    judge_usage: TokenUsage
    outcomes: tuple[UnderstandingItemOutcome, ...]
