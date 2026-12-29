"""Executable specification for evaluation dataset loading and snapshot alignment."""

import json
from pathlib import Path

import pytest

from coffee_curator.evaluation.dataset import load_dataset, validate_snapshot_match
from coffee_curator.evaluation.models import DEFAULT_DATASET_PATH, EvaluationError


def test_real_evaluation_dataset_satisfies_expected_counts_and_structure() -> None:
    dataset = load_dataset(DEFAULT_DATASET_PATH)

    assert dataset.langfuse_name == "coffee-recommendation-v1"
    assert dataset.version == "v1"
    assert dataset.snapshot_id == "20261224T081323Z-6d8c92a8d1ff4636a0c05e92df0545ad"
    assert len(dataset.items) == 25
    assert len(dataset.active_items) == 23
    assert [item.id for item in dataset.deferred_items] == ["Q001", "Q015"]
    assert dataset.active_reference_count == 77
    assert [item.id for item in dataset.active_items if item.is_comparison] == [
        "Q021",
        "Q022",
        "Q023",
        "Q024",
        "Q025",
    ]
    assert dataset.langfuse_item_id("Q021") == "coffee-recommendation-v1:Q021"


def test_dataset_rejects_url_as_product_identifier(tmp_path: Path) -> None:
    payload = {
        "name": "coffee-recommendation",
        "version": "v1",
        "snapshot_id": "snap-1",
        "items": [
            {
                "id": "Q001",
                "input": {"query": "고소한 원두"},
                "expected_output": {
                    "reference_context_ids": [
                        "https://unspecialty.com/product/detail.html?product_no=1245"
                    ]
                },
                "metadata": {
                    "question_types": ["taste"],
                    "expression_tags": ["everyday_language"],
                    "source_product_ids": [],
                    "comparison_product_ids": [],
                    "domain_knowledge_level": "beginner",
                },
                "evidence": [],
            }
        ],
    }
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(EvaluationError) as caught:
        load_dataset(path)

    assert caught.value.stage == "load_dataset"
    assert caught.value.reason == "invalid_product_id"
    assert caught.value.kind == "data"


def test_dataset_rejects_comparison_item_missing_alternative_reference(
    tmp_path: Path,
) -> None:
    payload = {
        "name": "coffee-recommendation",
        "version": "v1",
        "snapshot_id": "snap-1",
        "items": [
            {
                "id": "Q021",
                "input": {"query": "올드네이버랑 비슷한 원두"},
                "expected_output": {"reference_context_ids": ["1245:no6"]},
                "metadata": {
                    "question_types": ["comparison"],
                    "expression_tags": ["everyday_language"],
                    "source_product_ids": ["1245:no6"],
                    "comparison_product_ids": ["1245:no6"],
                    "domain_knowledge_level": "beginner",
                },
                "evidence": [],
            }
        ],
    }
    path = tmp_path / "bad_comp.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(EvaluationError) as caught:
        load_dataset(path)

    assert caught.value.reason == "comparison_missing_alternative"


def test_validate_snapshot_match_accepts_exact_match_and_rejects_mismatch() -> None:
    dataset = load_dataset(DEFAULT_DATASET_PATH)

    validate_snapshot_match(dataset, {dataset.snapshot_id})

    with pytest.raises(EvaluationError) as empty_err:
        validate_snapshot_match(dataset, set())
    assert empty_err.value.stage == "snapshot_check"
    assert empty_err.value.reason == "empty_index"

    with pytest.raises(EvaluationError) as mismatch_err:
        validate_snapshot_match(dataset, {"other-snapshot"})
    assert mismatch_err.value.stage == "snapshot_check"
    assert mismatch_err.value.reason == "snapshot_mismatch"

    with pytest.raises(EvaluationError) as mixed_err:
        validate_snapshot_match(dataset, {dataset.snapshot_id, "other-snapshot"})
    assert mixed_err.value.reason == "snapshot_mismatch"
