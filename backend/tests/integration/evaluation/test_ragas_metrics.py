"""Verify the ID-based Ragas boundary using fixed retrieval results."""

import asyncio

import pytest

from coffee_curator.evaluation.metrics import context_precision, context_recall


@pytest.mark.parametrize(
    ("retrieved", "reference_count", "precision", "recall"),
    [
        ([1, 6, 7, 8, 9], 1, 1 / 5, 1.0),
        ([1, 2, 3, 10, 11], 9, 3 / 5, 3 / 9),
        ([1, 2, 3, 4, 5], 7, 1.0, 5 / 7),
        ([3, 4, 5, 6, 7], 2, 0.0, 0.0),
        ([1, 3, 4, 5, 6], 2, 1 / 5, 1 / 2),
        ([1, 2, 4, 5, 6], 2, 2 / 5, 1.0),
    ],
)
def test_precision_uses_retrieved_count_and_recall_uses_all_reference_ids(
    retrieved: list[int], reference_count: int, precision: float, recall: float
) -> None:
    found = [f"100:no{i}" for i in retrieved]
    expected = [f"100:no{i}" for i in range(1, reference_count + 1)]
    assert asyncio.run(context_precision(found, expected)) == pytest.approx(
        precision, abs=1e-4
    )
    assert asyncio.run(context_recall(found, expected)) == pytest.approx(
        recall, abs=1e-4
    )
