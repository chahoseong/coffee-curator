"""Unit tests for request understanding dataset & judge config loading and Langfuse sync."""

import json
from pathlib import Path

import pytest

from coffee_curator.evaluation.models import EvaluationError
from coffee_curator.evaluation.understanding.dataset import (
    load_judge_config,
    load_understanding_dataset,
)
from coffee_curator.evaluation.understanding.models import (
    DEFAULT_UNDERSTANDING_DATASET_PATH,
    DEFAULT_UNDERSTANDING_JUDGE_PATH,
)
from coffee_curator.evaluation.understanding.reevaluate import (
    DEFAULT_REEVAL_DATASET_PATH,
    DEFAULT_REEVAL_JUDGE_PATH,
)
from coffee_curator.knowledge import DEFAULT_KNOWLEDGE_DIR, load_knowledge


def test_v1_item_ids_and_allowed_inputs_for_each_judge() -> None:
    knowledge = load_knowledge(DEFAULT_KNOWLEDGE_DIR)
    dataset = load_understanding_dataset(
        DEFAULT_UNDERSTANDING_DATASET_PATH, knowledge=knowledge
    )
    judge_cfg = load_judge_config(DEFAULT_UNDERSTANDING_JUDGE_PATH)

    assert dataset.langfuse_name == "coffee-request-understanding-v1"
    assert len(dataset.items) == 10
    assert [it.id for it in dataset.items] == [f"U{i:03d}" for i in range(1, 11)]
    assert dataset.items[-1].knowledge_ids == ()

    assert set(judge_cfg.completeness.input_fields) == {"claims", "required"}
    assert set(judge_cfg.validity.input_fields) == {"query", "claims", "knowledge"}


def test_load_dataset_rejects_unknown_knowledge_id(tmp_path: Path) -> None:
    knowledge = load_knowledge(DEFAULT_KNOWLEDGE_DIR)
    raw = json.loads(DEFAULT_UNDERSTANDING_DATASET_PATH.read_text(encoding="utf-8"))
    raw["items"][0]["expected_output"]["knowledge_ids"] = ["SEN-07", "BAD-99"]
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")

    with pytest.raises(EvaluationError) as exc_info:
        load_understanding_dataset(bad_path, knowledge=knowledge)

    assert exc_info.value.reason == "unknown_dataset_knowledge_id"


def test_load_judge_config_forbids_query_in_completeness_inputs(tmp_path: Path) -> None:
    raw = json.loads(DEFAULT_UNDERSTANDING_JUDGE_PATH.read_text(encoding="utf-8"))
    raw["completeness"]["input_fields"] = ["query", "claims", "required"]
    bad_path = tmp_path / "bad_judge.json"
    bad_path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")

    with pytest.raises(EvaluationError) as exc_info:
        load_judge_config(bad_path)

    assert exc_info.value.reason == "completeness_must_exclude_query"


def test_v2_dataset_and_judge_preserve_scope_and_differ_from_v1() -> None:
    knowledge = load_knowledge(DEFAULT_KNOWLEDGE_DIR)
    v1_ds = load_understanding_dataset(
        DEFAULT_UNDERSTANDING_DATASET_PATH, knowledge=knowledge
    )
    v2_ds = load_understanding_dataset(DEFAULT_REEVAL_DATASET_PATH, knowledge=knowledge)

    assert v1_ds.version == "v1"
    assert v2_ds.version == "v2"
    assert v1_ds.langfuse_name == "coffee-request-understanding-v1"
    assert v2_ds.langfuse_name == "coffee-request-understanding-v2"
    assert v1_ds.content_sha256 != v2_ds.content_sha256
    assert v1_ds.rubric.validity == v2_ds.rubric.validity
    assert len(v2_ds.items) == 10
    assert sum(len(it.required) for it in v2_ds.items) == 40

    for item_v1, item_v2 in zip(v1_ds.items, v2_ds.items, strict=True):
        assert item_v1.id == item_v2.id
        assert item_v1.query == item_v2.query
        assert len(item_v1.required) == len(item_v2.required)
        assert item_v1.source_url == item_v2.source_url
        assert item_v1.generation_context == item_v2.generation_context
        assert item_v1.allowed == item_v2.allowed
        assert item_v1.unsupported == item_v2.unsupported
        assert item_v1.knowledge_ids == item_v2.knowledge_ids

    v1_judge = load_judge_config(DEFAULT_UNDERSTANDING_JUDGE_PATH)
    v2_judge = load_judge_config(DEFAULT_REEVAL_JUDGE_PATH)
    assert v1_judge.model == v2_judge.model == "deepseek-v4-flash"
    assert v1_judge.reasoning_effort == v2_judge.reasoning_effort == "low"
    assert v1_judge.temperature == v2_judge.temperature == 0.0
    assert v1_judge.max_tokens == v2_judge.max_tokens == 8192
    assert v1_judge.validity == v2_judge.validity
    assert "query" not in v2_judge.completeness.input_fields
    assert v1_judge.content_sha256 != v2_judge.content_sha256
