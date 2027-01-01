"""Loading, validating, and Langfuse-syncing request understanding datasets & judge specs."""

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from langfuse import Langfuse
from langfuse.api.commons.types.dataset_item import DatasetItem
from langfuse.api.commons.types.dataset_status import DatasetStatus

from ...knowledge import KnowledgeRepository
from ..models import EvaluationError
from .models import (
    DEFAULT_UNDERSTANDING_DATASET_PATH,
    DEFAULT_UNDERSTANDING_JUDGE_PATH,
    JudgeCriterionConfig,
    UnderstandingDataset,
    UnderstandingDatasetItem,
    UnderstandingDatasetSyncSummary,
    UnderstandingJudgeConfig,
    UnderstandingRubric,
)


def _non_empty_str(value: Any, *, stage: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise EvaluationError(
            stage, f"invalid_{field_name}", kind="data", detail=field_name
        )
    return value.strip()


def _str_list(
    value: Any, *, stage: str, field_name: str, allow_empty: bool = True
) -> tuple[str, ...]:
    if not isinstance(value, list) or any(
        not isinstance(entry, str) or not entry.strip() for entry in value
    ):
        raise EvaluationError(
            stage, f"invalid_{field_name}", kind="data", detail=field_name
        )
    cleaned = tuple(entry.strip() for entry in value)
    if not allow_empty and not cleaned:
        raise EvaluationError(
            stage, f"empty_{field_name}", kind="data", detail=field_name
        )
    return cleaned


def _parse_item(raw: Any) -> UnderstandingDatasetItem:
    stage = "load_dataset"
    if not isinstance(raw, dict):
        raise EvaluationError(stage, "invalid_item", kind="data")

    question_id = _non_empty_str(raw.get("id"), stage=stage, field_name="item.id")
    source_url = _non_empty_str(
        raw.get("source_url"), stage=stage, field_name=f"{question_id}.source_url"
    )
    generation_context = _non_empty_str(
        raw.get("generation_context"),
        stage=stage,
        field_name=f"{question_id}.generation_context",
    )

    input_obj = raw.get("input")
    expected_obj = raw.get("expected_output")
    if not isinstance(input_obj, dict) or not isinstance(expected_obj, dict):
        raise EvaluationError(
            stage, "invalid_item_structure", kind="data", detail=question_id
        )

    query = _non_empty_str(
        input_obj.get("query"), stage=stage, field_name=f"{question_id}.query"
    )
    required = _str_list(
        expected_obj.get("required"),
        stage=stage,
        field_name=f"{question_id}.required",
        allow_empty=False,
    )
    allowed = _non_empty_str(
        expected_obj.get("allowed"),
        stage=stage,
        field_name=f"{question_id}.allowed",
    )
    unsupported = _non_empty_str(
        expected_obj.get("unsupported"),
        stage=stage,
        field_name=f"{question_id}.unsupported",
    )
    knowledge_ids = _str_list(
        expected_obj.get("knowledge_ids", []),
        stage=stage,
        field_name=f"{question_id}.knowledge_ids",
        allow_empty=True,
    )
    if len(set(knowledge_ids)) != len(knowledge_ids):
        raise EvaluationError(
            stage,
            "duplicate_knowledge_id",
            kind="data",
            detail=f"{question_id}.knowledge_ids",
        )

    return UnderstandingDatasetItem(
        id=question_id,
        query=query,
        required=required,
        allowed=allowed,
        unsupported=unsupported,
        knowledge_ids=knowledge_ids,
        source_url=source_url,
        generation_context=generation_context,
    )


def load_understanding_dataset(
    path: Path = DEFAULT_UNDERSTANDING_DATASET_PATH,
    *,
    knowledge: KnowledgeRepository | None = None,
) -> UnderstandingDataset:
    """Load and validate a Git-managed request understanding evaluation dataset."""
    stage = "load_dataset"
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise EvaluationError(
            stage, "dataset_file_unreadable", kind="input", detail=str(path)
        ) from exc

    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EvaluationError(
            stage, "invalid_dataset_json", kind="data", detail=str(path)
        ) from exc

    if not isinstance(payload, dict):
        raise EvaluationError(stage, "invalid_dataset_root", kind="data")

    name = _non_empty_str(payload.get("name"), stage=stage, field_name="name")
    version = _non_empty_str(payload.get("version"), stage=stage, field_name="version")
    status = _non_empty_str(payload.get("status"), stage=stage, field_name="status")
    language = _non_empty_str(
        payload.get("language"), stage=stage, field_name="language"
    )
    knowledge_commit = _non_empty_str(
        payload.get("knowledge_commit"), stage=stage, field_name="knowledge_commit"
    )

    raw_rubric = payload.get("rubric")
    if not isinstance(raw_rubric, dict):
        raise EvaluationError(stage, "invalid_rubric", kind="data")
    rubric = UnderstandingRubric(
        input=_non_empty_str(
            raw_rubric.get("input"), stage=stage, field_name="rubric.input"
        ),
        completeness=_non_empty_str(
            raw_rubric.get("completeness"),
            stage=stage,
            field_name="rubric.completeness",
        ),
        validity=_non_empty_str(
            raw_rubric.get("validity"), stage=stage, field_name="rubric.validity"
        ),
    )

    raw_items = payload.get("items")
    if not isinstance(raw_items, list) or not raw_items:
        raise EvaluationError(stage, "empty_or_invalid_items", kind="data")

    items: list[UnderstandingDatasetItem] = []
    seen_ids: set[str] = set()
    for raw_item in raw_items:
        item = _parse_item(raw_item)
        if item.id in seen_ids:
            raise EvaluationError(
                stage, "duplicate_question_id", kind="data", detail=item.id
            )
        seen_ids.add(item.id)
        if knowledge is not None:
            missing = knowledge.missing_ids(item.knowledge_ids)
            if missing:
                raise EvaluationError(
                    stage,
                    "unknown_dataset_knowledge_id",
                    kind="data",
                    detail=f"{item.id}: {', '.join(missing)}",
                )
        items.append(item)

    return UnderstandingDataset(
        name=name,
        version=version,
        status=status,
        language=language,
        knowledge_commit=knowledge_commit,
        rubric=rubric,
        source_path=path,
        content_sha256=hashlib.sha256(raw_bytes).hexdigest(),
        items=tuple(items),
    )


def _parse_criterion(raw: Any, *, name: str) -> JudgeCriterionConfig:
    stage = "load_judge_config"
    if not isinstance(raw, dict):
        raise EvaluationError(stage, f"invalid_{name}", kind="data", detail=name)
    input_fields = _str_list(
        raw.get("input_fields"),
        stage=stage,
        field_name=f"{name}.input_fields",
        allow_empty=False,
    )
    instructions = _non_empty_str(
        raw.get("instructions"), stage=stage, field_name=f"{name}.instructions"
    )
    return JudgeCriterionConfig(input_fields=input_fields, instructions=instructions)


def load_judge_config(
    path: Path = DEFAULT_UNDERSTANDING_JUDGE_PATH,
) -> UnderstandingJudgeConfig:
    """Load and validate the fixed request understanding Judge configuration JSON."""
    stage = "load_judge_config"
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise EvaluationError(
            stage, "judge_config_unreadable", kind="input", detail=str(path)
        ) from exc

    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EvaluationError(
            stage, "invalid_judge_config_json", kind="data", detail=str(path)
        ) from exc

    if not isinstance(payload, dict):
        raise EvaluationError(stage, "invalid_judge_config_root", kind="data")

    model = _non_empty_str(payload.get("model"), stage=stage, field_name="model")
    reasoning_effort = _non_empty_str(
        payload.get("reasoning_effort"), stage=stage, field_name="reasoning_effort"
    )

    raw_temp = payload.get("temperature")
    if not isinstance(raw_temp, (int, float)) or isinstance(raw_temp, bool):
        raise EvaluationError(stage, "invalid_temperature", kind="data")
    temperature = float(raw_temp)

    raw_max_tokens = payload.get("max_tokens")
    if (
        not isinstance(raw_max_tokens, int)
        or isinstance(raw_max_tokens, bool)
        or raw_max_tokens < 1
    ):
        raise EvaluationError(stage, "invalid_max_tokens", kind="data")

    template = _non_empty_str(
        payload.get("template"), stage=stage, field_name="template"
    )
    completeness = _parse_criterion(payload.get("completeness"), name="completeness")
    validity = _parse_criterion(payload.get("validity"), name="validity")

    if "query" in completeness.input_fields:
        raise EvaluationError(
            stage,
            "completeness_must_exclude_query",
            kind="data",
            detail="query is forbidden in completeness input_fields",
        )
    if set(completeness.input_fields) != {"claims", "required"}:
        raise EvaluationError(
            stage,
            "unexpected_completeness_input_fields",
            kind="data",
            detail=", ".join(completeness.input_fields),
        )
    if set(validity.input_fields) != {"query", "claims", "knowledge"}:
        raise EvaluationError(
            stage,
            "unexpected_validity_input_fields",
            kind="data",
            detail=", ".join(validity.input_fields),
        )

    return UnderstandingJudgeConfig(
        model=model,
        reasoning_effort=reasoning_effort,
        temperature=temperature,
        max_tokens=raw_max_tokens,
        completeness=completeness,
        validity=validity,
        template=template,
        source_path=path,
        content_sha256=hashlib.sha256(raw_bytes).hexdigest(),
    )


def sync_understanding_dataset(
    client: Langfuse, dataset: UnderstandingDataset
) -> UnderstandingDatasetSyncSummary:
    """Idempotently register or update the request understanding dataset in Langfuse."""
    dataset_metadata: dict[str, Any] = {
        "dataset_type": "request_understanding",
        "dataset_name": dataset.name,
        "version": dataset.version,
        "status": dataset.status,
        "language": dataset.language,
        "knowledge_commit": dataset.knowledge_commit,
        "source_file": dataset.source_path.as_posix(),
        "content_sha256": dataset.content_sha256,
        "total_items": len(dataset.items),
        "rubric": dataset.rubric.to_dict(),
    }
    try:
        client.create_dataset(
            name=dataset.langfuse_name,
            description=(
                f"Coffee Curator request understanding dataset "
                f"({dataset.name} {dataset.version}, knowledge {dataset.knowledge_commit[:7]})"
            ),
            metadata=dataset_metadata,
        )
        for item in dataset.items:
            client.create_dataset_item(
                dataset_name=dataset.langfuse_name,
                id=dataset.langfuse_item_id(item.id),
                input={"question_id": item.id, "query": item.query},
                expected_output={
                    "required": list(item.required),
                    "knowledge_ids": list(item.knowledge_ids),
                },
                metadata={
                    "question_id": item.id,
                    "allowed": item.allowed,
                    "unsupported": item.unsupported,
                    "source_url": item.source_url,
                    "generation_context": item.generation_context,
                },
                status=DatasetStatus("ACTIVE"),
            )
    except Exception as exc:
        raise EvaluationError(
            "sync_dataset",
            type(exc).__name__,
            kind="external_dependency",
            detail=dataset.langfuse_name,
        ) from exc

    return UnderstandingDatasetSyncSummary(
        dataset_name=dataset.langfuse_name,
        dataset_version=dataset.version,
        knowledge_commit=dataset.knowledge_commit,
        content_sha256=dataset.content_sha256,
        total_items=len(dataset.items),
    )


def _matches_local_item(
    remote_item: DatasetItem, local_item: UnderstandingDatasetItem
) -> bool:
    remote_input = remote_item.input if isinstance(remote_item.input, dict) else {}
    remote_expected = (
        remote_item.expected_output
        if isinstance(remote_item.expected_output, dict)
        else {}
    )
    return (
        remote_input.get("query") == local_item.query
        and remote_expected.get("required") == list(local_item.required)
        and remote_expected.get("knowledge_ids") == list(local_item.knowledge_ids)
    )


def fetch_understanding_dataset_items(
    client: Langfuse, dataset: UnderstandingDataset
) -> tuple[list[DatasetItem], datetime | None]:
    """Fetch active items from Langfuse and verify exact alignment with the local JSON."""
    try:
        remote = client.get_dataset(dataset.langfuse_name)
    except Exception as exc:
        raise EvaluationError(
            "load_langfuse_dataset",
            type(exc).__name__,
            kind="external_dependency",
            detail=dataset.langfuse_name,
        ) from exc

    by_id: dict[str, DatasetItem] = {
        item.id: item
        for item in remote.items
        if getattr(item, "status", None) in (DatasetStatus.ACTIVE, "ACTIVE")
    }
    ordered: list[DatasetItem] = []
    missing: list[str] = []
    mismatched: list[str] = []
    for local_item in dataset.items:
        remote_item = by_id.get(dataset.langfuse_item_id(local_item.id))
        if remote_item is None:
            missing.append(local_item.id)
        elif not _matches_local_item(remote_item, local_item):
            mismatched.append(local_item.id)
        else:
            ordered.append(remote_item)

    if missing:
        raise EvaluationError(
            "load_langfuse_dataset",
            "dataset_out_of_sync",
            kind="data",
            detail=f"missing active items in Langfuse: {', '.join(missing)}",
        )
    if mismatched:
        raise EvaluationError(
            "load_langfuse_dataset",
            "dataset_content_mismatch",
            kind="data",
            detail=f"Langfuse items differ from local dataset: {', '.join(mismatched)}",
        )
    return ordered, remote.version
