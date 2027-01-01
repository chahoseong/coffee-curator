"""Deterministic Top-K retrieval quality metrics using custom rules and Ragas."""

import math
import os
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from .models import AggregateScores, ItemOutcome


@dataclass(frozen=True)
class MetricNames:
    """Metric names parameterized by the configured retrieval Top-K."""

    success: str
    precision: str
    recall: str
    success_rate: str
    precision_macro: str
    recall_macro: str


def metric_names(top_k: int) -> MetricNames:
    """Build consistent item-level and run-level metric names for Top-K."""
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    return MetricNames(
        success=f"retrieval_success_at_{top_k}",
        precision=f"context_precision_at_{top_k}",
        recall=f"context_recall_at_{top_k}",
        success_rate=f"retrieval_success_rate_at_{top_k}",
        precision_macro=f"context_precision_at_{top_k}_macro",
        recall_macro=f"context_recall_at_{top_k}_macro",
    )


@lru_cache(maxsize=1)
def _load_ragas_metrics() -> tuple[Any, Any, Any, str]:
    """Lazily import Ragas ID-based metrics so ask/index pay zero import cost."""
    os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Importing IDBasedContext.*deprecated",
            category=DeprecationWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message=r"`langchain-community` is being sunset",
            category=DeprecationWarning,
        )
        import ragas
        from ragas.dataset_schema import SingleTurnSample
        from ragas.metrics import IDBasedContextPrecision, IDBasedContextRecall

    return (
        SingleTurnSample,
        IDBasedContextPrecision(),
        IDBasedContextRecall(),
        str(getattr(ragas, "__version__", "unknown")),
    )


def ragas_version() -> str:
    """Return the installed Ragas package version string."""
    _, _, _, version = _load_ragas_metrics()
    return version


def retrieval_success(
    retrieved_ids: Sequence[str],
    reference_ids: Sequence[str],
    comparison_ids: Sequence[str] = (),
) -> float:
    """Compute binary Retrieval Success@K (1.0 or 0.0).

    - General query: >= 1 reference product retrieved.
    - Comparison query: ALL comparison baseline products AND >= 1 alternative
      reference product retrieved.
    """
    retrieved = set(retrieved_ids)
    reference = set(reference_ids)
    comparison = set(comparison_ids)

    if not retrieved or not reference:
        return 0.0

    if comparison:
        alternatives = reference - comparison
        has_baseline = comparison.issubset(retrieved)
        has_alternative = bool(alternatives & retrieved)
        return 1.0 if (has_baseline and has_alternative) else 0.0

    return 1.0 if (reference & retrieved) else 0.0


async def context_precision(
    retrieved_ids: Sequence[str],
    reference_ids: Sequence[str],
) -> float:
    """Compute Precision@K via Ragas IDBasedContextPrecision (empty retrieval -> 0.0)."""
    if not retrieved_ids:
        return 0.0

    sample_cls, precision_metric, _, _ = _load_ragas_metrics()
    sample = sample_cls(
        retrieved_context_ids=list(retrieved_ids),
        reference_context_ids=list(reference_ids),
    )
    score = float(await precision_metric.single_turn_ascore(sample))
    if math.isnan(score):
        raise ValueError("ragas returned NaN for context_precision")
    return score


async def context_recall(
    retrieved_ids: Sequence[str],
    reference_ids: Sequence[str],
) -> float:
    """Compute Recall@K via Ragas IDBasedContextRecall (empty retrieval -> 0.0)."""
    if not retrieved_ids:
        return 0.0

    sample_cls, _, recall_metric, _ = _load_ragas_metrics()
    sample = sample_cls(
        retrieved_context_ids=list(retrieved_ids),
        reference_context_ids=list(reference_ids),
    )
    score = float(await recall_metric.single_turn_ascore(sample))
    if math.isnan(score):
        raise ValueError("ragas returned NaN for context_recall")
    return score


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def aggregate_scores(outcomes: Sequence[ItemOutcome]) -> AggregateScores:
    """Aggregate valid item scores independently (excluding retrieval failures)."""
    success_values: list[float] = []
    precision_values: list[float] = []
    recall_values: list[float] = []

    for outcome in outcomes:
        if outcome.status == "retrieval_failed" or outcome.scores is None:
            continue
        if outcome.scores.success is not None:
            success_values.append(outcome.scores.success)
        if outcome.scores.precision is not None:
            precision_values.append(outcome.scores.precision)
        if outcome.scores.recall is not None:
            recall_values.append(outcome.scores.recall)

    return AggregateScores(
        retrieval_success_rate=_mean(success_values),
        precision_macro=_mean(precision_values),
        recall_macro=_mean(recall_values),
        success_valid_count=len(success_values),
        precision_valid_count=len(precision_values),
        recall_valid_count=len(recall_values),
    )
