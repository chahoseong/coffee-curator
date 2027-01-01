"""Unit tests for request understanding dataset & judge config loading and Langfuse sync."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from coffee_curator.evaluation.models import EvaluationError
from coffee_curator.evaluation.understanding.dataset import (
    fetch_understanding_dataset_items,
    load_judge_config,
    load_understanding_dataset,
    sync_understanding_dataset,
)
from coffee_curator.evaluation.understanding.models import (
    DEFAULT_UNDERSTANDING_DATASET_PATH,
    DEFAULT_UNDERSTANDING_JUDGE_PATH,
)
from coffee_curator.knowledge import DEFAULT_KNOWLEDGE_DIR, load_knowledge


def test_load_real_dataset_and_judge_config_pass_all_validations() -> None:
    knowledge = load_knowledge(DEFAULT_KNOWLEDGE_DIR)
    dataset = load_understanding_dataset(
        DEFAULT_UNDERSTANDING_DATASET_PATH, knowledge=knowledge
    )
    judge_cfg = load_judge_config(DEFAULT_UNDERSTANDING_JUDGE_PATH)

    assert dataset.langfuse_name == "coffee-request-understanding-v1"
    assert len(dataset.items) == 10
    assert [it.id for it in dataset.items] == [f"U{i:03d}" for i in range(1, 11)]
    assert dataset.items[-1].knowledge_ids == ()

    assert judge_cfg.model == "deepseek-v4-flash"
    assert judge_cfg.reasoning_effort == "low"
    assert judge_cfg.temperature == 0.0
    assert judge_cfg.max_tokens == 8192
    assert "query" not in judge_cfg.completeness.input_fields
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


class _FakeLangfuse:
    def __init__(self) -> None:
        self.datasets: dict[str, dict[str, Any]] = {}
        self.items: dict[str, dict[str, Any]] = {}

    def create_dataset(self, **kwargs: Any) -> None:
        self.datasets[kwargs["name"]] = kwargs

    def create_dataset_item(self, **kwargs: Any) -> None:
        self.items[kwargs["id"]] = kwargs

    def get_dataset(self, name: str) -> Any:
        remote_items = [
            SimpleNamespace(
                id=item_id,
                input=entry["input"],
                expected_output=entry["expected_output"],
                metadata=entry["metadata"],
                status="ACTIVE",
            )
            for item_id, entry in self.items.items()
            if entry["dataset_name"] == name
        ]
        return SimpleNamespace(items=remote_items, version=None)


def test_sync_is_idempotent_and_detects_remote_drift() -> None:
    knowledge = load_knowledge(DEFAULT_KNOWLEDGE_DIR)
    dataset = load_understanding_dataset(
        DEFAULT_UNDERSTANDING_DATASET_PATH, knowledge=knowledge
    )
    client = _FakeLangfuse()

    summary1 = sync_understanding_dataset(client, dataset)  # type: ignore[arg-type]
    summary2 = sync_understanding_dataset(client, dataset)  # type: ignore[arg-type]
    assert summary1.total_items == 10
    assert summary2.total_items == 10
    assert len(client.items) == 10

    ordered, _ = fetch_understanding_dataset_items(client, dataset)  # type: ignore[arg-type]
    assert [it.id for it in ordered] == [
        dataset.langfuse_item_id(it.id) for it in dataset.items
    ]

    # Mutate remote required item to simulate drift.
    client.items[dataset.langfuse_item_id("U001")]["expected_output"]["required"] = [
        "changed"
    ]
    with pytest.raises(EvaluationError) as exc_info:
        fetch_understanding_dataset_items(client, dataset)  # type: ignore[arg-type]
    assert exc_info.value.reason == "dataset_content_mismatch"
