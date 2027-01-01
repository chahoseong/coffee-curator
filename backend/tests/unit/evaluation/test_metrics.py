"""Executable specification for deterministic Top-5 retrieval metrics and aggregation."""

import asyncio
import math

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
    (
        "case",
        "retrieved",
        "references",
        "comparisons",
        "expected_success",
        "expected_precision",
        "expected_recall",
    ),
    [
        (
            "1_of_1_relevant_retrieved",
            ["100:no1", "200:no1", "200:no2", "200:no3", "200:no4"],
            ["100:no1"],
            [],
            1.0,
            0.2,
            1.0,
        ),
        (
            "3_of_9_relevant_retrieved",
            ["100:no1", "100:no2", "100:no3", "200:no1", "200:no2"],
            [f"100:no{i}" for i in range(1, 10)],
            [],
            1.0,
            0.6,
            3 / 9,
        ),
        (
            "5_of_7_relevant_retrieved_no_recall_cap",
            [f"100:no{i}" for i in range(1, 6)],
            [f"100:no{i}" for i in range(1, 8)],
            [],
            1.0,
            1.0,
            5 / 7,
        ),
        (
            "0_relevant_retrieved",
            [f"200:no{i}" for i in range(1, 6)],
            ["100:no1", "100:no2"],
            [],
            0.0,
            0.0,
            0.0,
        ),
        (
            "comparison_only_baseline_retrieved_fails_success",
            ["1245:no6", "200:no1", "200:no2", "200:no3", "200:no4"],
            ["1245:no6", "1148:no14"],
            ["1245:no6"],
            0.0,
            0.2,
            0.5,
        ),
        (
            "comparison_both_baseline_and_alternative_retrieved",
            ["1245:no6", "1148:no14", "200:no1", "200:no2", "200:no3"],
            ["1245:no6", "1148:no14"],
            ["1245:no6"],
            1.0,
            0.4,
            1.0,
        ),
        (
            "comparison_only_alternative_missing_baseline_fails_success",
            ["1148:no14", "200:no1", "200:no2", "200:no3", "200:no4"],
            ["1245:no6", "1148:no14"],
            ["1245:no6"],
            0.0,
            0.2,
            0.5,
        ),
    ],
)
def test_retrieval_metrics_match_truth_table(
    case: str,
    retrieved: list[str],
    references: list[str],
    comparisons: list[str],
    expected_success: float,
    expected_precision: float,
    expected_recall: float,
) -> None:
    del case
    success = retrieval_success(retrieved, references, comparisons)
    precision = asyncio.run(context_precision(retrieved, references))
    recall = asyncio.run(context_recall(retrieved, references))

    assert success == expected_success
    assert precision == pytest.approx(expected_precision, abs=1e-4)
    assert recall == pytest.approx(expected_recall, abs=1e-4)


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
    assert not math.isnan(precision)
    assert not math.isnan(recall)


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
