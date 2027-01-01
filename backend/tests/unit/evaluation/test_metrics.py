"""Naive RAG success rules and denominators for partial metric failures."""

import asyncio

import pytest

from coffee_curator.evaluation.metrics import (
    aggregate_scores,
    context_precision,
    context_recall,
    metric_names,
    retrieval_success,
)
from coffee_curator.evaluation.models import ItemOutcome, RetrievalScores


@pytest.mark.parametrize(
    ("retrieved", "references", "baselines", "success"),
    [
        pytest.param(["A", "C"], ["A", "B"], [], 1.0, id="any-reference"),
        pytest.param(["C"], ["A", "B"], [], 0.0, id="no-match"),
        pytest.param(["A"], ["A", "B"], ["A"], 0.0, id="baseline-only"),
        pytest.param(["B"], ["A", "B"], ["A"], 0.0, id="alternative-only"),
        pytest.param(["A", "B"], ["A", "B"], ["A"], 1.0, id="baseline-and-alternative"),
        pytest.param(
            ["A", "C"], ["A", "B", "C"], ["A", "B"], 0.0, id="missing-one-baseline"
        ),
    ],
)
def test_comparisons_require_all_baselines_and_an_alternative(
    retrieved: list[str], references: list[str], baselines: list[str], success: float
) -> None:
    assert retrieval_success(retrieved, references, baselines) == success


@pytest.mark.parametrize("top_k", [3, 5, 10])
def test_metric_names_reflect_configured_top_k(top_k: int) -> None:
    names = metric_names(top_k)

    assert names.success == f"retrieval_success_at_{top_k}"
    assert names.precision == f"context_precision_at_{top_k}"
    assert names.recall == f"context_recall_at_{top_k}"
    assert names.success_rate == f"retrieval_success_rate_at_{top_k}"
    assert names.precision_macro == f"context_precision_at_{top_k}_macro"
    assert names.recall_macro == f"context_recall_at_{top_k}_macro"


def test_metric_names_rejects_non_positive_top_k() -> None:
    with pytest.raises(ValueError):
        metric_names(0)


def test_normal_zero_retrieval_scores_zero_without_nan() -> None:
    success = retrieval_success([], ["1245:no6"])
    precision = asyncio.run(context_precision([], ["1245:no6"]))
    recall = asyncio.run(context_recall([], ["1245:no6"]))

    assert success == 0.0
    assert precision == 0.0
    assert recall == 0.0


def test_aggregate_scores_excludes_retrieval_failures_and_keeps_generation_failures() -> (
    None
):
    outcomes = [
        ItemOutcome(
            question_id="Q002",
            query="q2",
            status="ok",
            retrieved_product_ids=("100:no1",),
            reference_context_ids=("100:no1",),
            comparison_product_ids=(),
            scores=RetrievalScores(success=1.0, precision=0.2, recall=1.0),
        ),
        ItemOutcome(
            question_id="Q003",
            query="q3",
            status="generation_failed",
            retrieved_product_ids=("100:no2",),
            reference_context_ids=("100:no2", "100:no3"),
            comparison_product_ids=(),
            scores=RetrievalScores(success=1.0, precision=None, recall=0.5),
            error_stage="generate",
            error_reason="http_error",
        ),
        ItemOutcome(
            question_id="Q004",
            query="q4",
            status="ok",
            retrieved_product_ids=(),
            reference_context_ids=("100:no4",),
            comparison_product_ids=(),
            scores=RetrievalScores(success=0.0, precision=0.0, recall=0.0),
        ),
        ItemOutcome(
            question_id="Q005",
            query="q5",
            status="retrieval_failed",
            retrieved_product_ids=(),
            reference_context_ids=("100:no5",),
            comparison_product_ids=(),
            scores=None,
            error_stage="embed",
            error_reason="http_error",
        ),
    ]

    agg = aggregate_scores(outcomes)

    assert agg.success_valid_count == 3
    assert agg.precision_valid_count == 2
    assert agg.recall_valid_count == 3
    assert agg.retrieval_success_rate == pytest.approx(2 / 3)
    assert agg.precision_macro == pytest.approx(0.1)
    assert agg.recall_macro == pytest.approx(0.5)
