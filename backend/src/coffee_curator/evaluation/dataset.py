"""Loading and validating Git-managed evaluation datasets and snapshot alignment."""

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from .models import (
    DEFAULT_DATASET_PATH,
    EvalDataset,
    EvalEvidence,
    EvalItem,
    EvaluationError,
    EvaluationStatus,
)

_PRODUCT_ID_PATTERN = re.compile(r"^\d+:[A-Za-z0-9_-]+$")


def _non_empty_str(value: Any, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise EvaluationError(
            "load_dataset", f"invalid_{field_name}", kind="data", detail=field_name
        )
    return value.strip()


def _str_list(value: Any, *, field_name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(
        not isinstance(entry, str) or not entry.strip() for entry in value
    ):
        raise EvaluationError(
            "load_dataset", f"invalid_{field_name}", kind="data", detail=field_name
        )
    return tuple(entry.strip() for entry in value)


def _product_id_list(
    value: Any, *, field_name: str, question_id: str
) -> tuple[str, ...]:
    ids = _str_list(value, field_name=field_name)
    for product_id in ids:
        if not _PRODUCT_ID_PATTERN.match(product_id):
            raise EvaluationError(
                "load_dataset",
                "invalid_product_id",
                kind="data",
                detail=f"{question_id}.{field_name}={product_id}",
            )
    if len(set(ids)) != len(ids):
        raise EvaluationError(
            "load_dataset",
            "duplicate_product_id",
            kind="data",
            detail=f"{question_id}.{field_name}",
        )
    return ids


def _parse_evidence(raw: Any, *, question_id: str) -> tuple[EvalEvidence, ...]:
    if not isinstance(raw, list):
        raise EvaluationError(
            "load_dataset", "invalid_evidence", kind="data", detail=question_id
        )
    items: list[EvalEvidence] = []
    for entry in raw:
        if not isinstance(entry, dict):
            raise EvaluationError(
                "load_dataset",
                "invalid_evidence_entry",
                kind="data",
                detail=question_id,
            )
        product_id = _non_empty_str(
            entry.get("product_id"), field_name=f"{question_id}.evidence.product_id"
        )
        if not _PRODUCT_ID_PATTERN.match(product_id):
            raise EvaluationError(
                "load_dataset",
                "invalid_product_id",
                kind="data",
                detail=f"{question_id}.evidence={product_id}",
            )
        reason = _non_empty_str(
            entry.get("reason"), field_name=f"{question_id}.evidence.reason"
        )
        excerpts = _str_list(
            entry.get("excerpts", []), field_name=f"{question_id}.evidence.excerpts"
        )
        items.append(
            EvalEvidence(product_id=product_id, reason=reason, excerpts=excerpts)
        )
    return tuple(items)


def _parse_item(raw: Any) -> EvalItem:
    if not isinstance(raw, dict):
        raise EvaluationError("load_dataset", "invalid_item", kind="data")

    question_id = _non_empty_str(raw.get("id"), field_name="item.id")
    input_obj = raw.get("input")
    expected_obj = raw.get("expected_output")
    metadata_obj = raw.get("metadata")
    if (
        not isinstance(input_obj, dict)
        or not isinstance(expected_obj, dict)
        or not isinstance(metadata_obj, dict)
    ):
        raise EvaluationError(
            "load_dataset", "invalid_item_structure", kind="data", detail=question_id
        )

    query = _non_empty_str(input_obj.get("query"), field_name=f"{question_id}.query")
    reference_ids = _product_id_list(
        expected_obj.get("reference_context_ids"),
        field_name="reference_context_ids",
        question_id=question_id,
    )
    comparison_ids = _product_id_list(
        metadata_obj.get("comparison_product_ids", []),
        field_name="comparison_product_ids",
        question_id=question_id,
    )
    question_types = _str_list(
        metadata_obj.get("question_types", []),
        field_name=f"{question_id}.question_types",
    )
    expression_tags = _str_list(
        metadata_obj.get("expression_tags", []),
        field_name=f"{question_id}.expression_tags",
    )
    source_product_ids = _product_id_list(
        metadata_obj.get("source_product_ids", []),
        field_name="source_product_ids",
        question_id=question_id,
    )
    domain_knowledge_level = _non_empty_str(
        metadata_obj.get("domain_knowledge_level"),
        field_name=f"{question_id}.domain_knowledge_level",
    )

    raw_status = metadata_obj.get("evaluation_status")
    status: EvaluationStatus
    if raw_status is None or raw_status == "active":
        status = "active"
    elif raw_status == "deferred":
        status = "deferred"
    else:
        raise EvaluationError(
            "load_dataset",
            "invalid_evaluation_status",
            kind="data",
            detail=f"{question_id}={raw_status}",
        )

    deferral_raw = metadata_obj.get("deferral_reason")
    if deferral_raw is not None and (
        not isinstance(deferral_raw, str) or not deferral_raw.strip()
    ):
        raise EvaluationError(
            "load_dataset",
            "invalid_deferral_reason",
            kind="data",
            detail=question_id,
        )
    deferral_reason = deferral_raw.strip() if isinstance(deferral_raw, str) else None

    if status == "active":
        if not reference_ids:
            raise EvaluationError(
                "load_dataset",
                "empty_reference_context_ids",
                kind="data",
                detail=question_id,
            )
        if comparison_ids:
            if not set(comparison_ids).issubset(set(reference_ids)):
                raise EvaluationError(
                    "load_dataset",
                    "comparison_id_not_in_references",
                    kind="data",
                    detail=question_id,
                )
            if not (set(reference_ids) - set(comparison_ids)):
                raise EvaluationError(
                    "load_dataset",
                    "comparison_missing_alternative",
                    kind="data",
                    detail=question_id,
                )

    evidence = _parse_evidence(raw.get("evidence", []), question_id=question_id)
    return EvalItem(
        id=question_id,
        query=query,
        reference_context_ids=reference_ids,
        comparison_product_ids=comparison_ids,
        question_types=question_types,
        expression_tags=expression_tags,
        source_product_ids=source_product_ids,
        domain_knowledge_level=domain_knowledge_level,
        evaluation_status=status,
        deferral_reason=deferral_reason,
        evidence=evidence,
        raw_metadata=dict(metadata_obj),
    )


def load_dataset(path: Path = DEFAULT_DATASET_PATH) -> EvalDataset:
    """Load and validate a Git-managed evaluation dataset JSON file."""
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise EvaluationError(
            "load_dataset", "dataset_file_unreadable", kind="input", detail=str(path)
        ) from exc

    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EvaluationError(
            "load_dataset", "invalid_dataset_json", kind="data", detail=str(path)
        ) from exc

    if not isinstance(payload, dict):
        raise EvaluationError("load_dataset", "invalid_dataset_root", kind="data")

    name = _non_empty_str(payload.get("name"), field_name="name")
    version = _non_empty_str(payload.get("version"), field_name="version")
    snapshot_id = _non_empty_str(payload.get("snapshot_id"), field_name="snapshot_id")
    raw_items = payload.get("items")
    if not isinstance(raw_items, list) or not raw_items:
        raise EvaluationError("load_dataset", "empty_or_invalid_items", kind="data")

    items: list[EvalItem] = []
    seen_ids: set[str] = set()
    for raw_item in raw_items:
        item = _parse_item(raw_item)
        if item.id in seen_ids:
            raise EvaluationError(
                "load_dataset", "duplicate_question_id", kind="data", detail=item.id
            )
        seen_ids.add(item.id)
        items.append(item)

    return EvalDataset(
        name=name,
        version=version,
        snapshot_id=snapshot_id,
        source_path=path,
        content_sha256=hashlib.sha256(raw_bytes).hexdigest(),
        items=tuple(items),
    )


def validate_snapshot_match(dataset: EvalDataset, indexed_snapshots: set[str]) -> None:
    """Abort evaluation unless Weaviate holds exactly the dataset's snapshot_id."""
    if not indexed_snapshots:
        raise EvaluationError(
            "snapshot_check",
            "empty_index",
            kind="data",
            detail=f"expected={dataset.snapshot_id}",
        )
    if indexed_snapshots != {dataset.snapshot_id}:
        found = ", ".join(sorted(indexed_snapshots))
        raise EvaluationError(
            "snapshot_check",
            "snapshot_mismatch",
            kind="data",
            detail=f"expected={dataset.snapshot_id}, indexed=[{found}]",
        )
