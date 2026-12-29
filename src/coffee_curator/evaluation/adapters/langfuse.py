"""Langfuse adapter for evaluation dataset synchronization and experiment tracking."""

import logging
import os
from datetime import datetime
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version
from typing import Any

from langfuse import Langfuse
from langfuse.api.commons.types.dataset_item import DatasetItem
from langfuse.api.commons.types.dataset_status import DatasetStatus

from ...recommendation.adapters.langfuse import git_commit, mask_sensitive
from ..models import DatasetSyncSummary, EvalDataset, EvaluationError

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT_SECONDS = 10


def langfuse_sdk_version() -> str:
    """Return the installed Langfuse Python SDK version."""
    try:
        return pkg_version("langfuse")
    except PackageNotFoundError:
        return "unknown"


def safe_shutdown(client: Langfuse) -> None:
    try:
        client.flush()
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "langfuse_eval_flush_failed",
            extra={"context": {"reason": type(exc).__name__}},
        )
    try:
        client.shutdown()
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "langfuse_eval_shutdown_failed",
            extra={"context": {"reason": type(exc).__name__}},
        )


def connect_langfuse(*, version: str | None = None) -> tuple[Langfuse, str]:
    """Connect and authenticate to Langfuse; abort clearly if unavailable."""
    base_url = os.getenv("LANGFUSE_BASE_URL", "").strip()
    public_key = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
    secret_key = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    missing = [
        name
        for name, value in (
            ("LANGFUSE_BASE_URL", base_url),
            ("LANGFUSE_PUBLIC_KEY", public_key),
            ("LANGFUSE_SECRET_KEY", secret_key),
        )
        if not value
    ]
    if missing:
        raise EvaluationError(
            "connect_langfuse",
            "missing_langfuse_config",
            kind="input",
            detail=", ".join(missing),
        )

    app_version = version if version is not None else git_commit()
    client: Langfuse | None = None
    previous_tracing_env = os.environ.get("LANGFUSE_TRACING_ENABLED")
    try:
        # Langfuse SDK v5 ANDs tracing_enabled with LANGFUSE_TRACING_ENABLED != "false".
        # Evaluation always records experiments to Langfuse regardless of ask's toggle.
        os.environ["LANGFUSE_TRACING_ENABLED"] = "true"
        try:
            client = Langfuse(
                public_key=public_key,
                secret_key=secret_key,
                base_url=base_url,
                release=app_version,
                mask=mask_sensitive,
                timeout=_DEFAULT_TIMEOUT_SECONDS,
                tracing_enabled=True,
            )
        finally:
            if previous_tracing_env is None:
                os.environ.pop("LANGFUSE_TRACING_ENABLED", None)
            else:
                os.environ["LANGFUSE_TRACING_ENABLED"] = previous_tracing_env
        if not client.auth_check():
            safe_shutdown(client)
            raise EvaluationError(
                "connect_langfuse",
                "langfuse_auth_failed",
                kind="external_dependency",
                detail=base_url,
            )
        return client, app_version
    except EvaluationError:
        raise
    except Exception as exc:
        if client is not None:
            safe_shutdown(client)
        raise EvaluationError(
            "connect_langfuse",
            type(exc).__name__,
            kind="external_dependency",
            detail=base_url,
        ) from exc


def sync_dataset(client: Langfuse, dataset: EvalDataset) -> DatasetSyncSummary:
    """Idempotently register or update an evaluation dataset and its items in Langfuse."""
    dataset_metadata: dict[str, Any] = {
        "dataset_name": dataset.name,
        "version": dataset.version,
        "snapshot_id": dataset.snapshot_id,
        "source_file": dataset.source_path.as_posix(),
        "content_sha256": dataset.content_sha256,
        "total_items": len(dataset.items),
        "active_items": len(dataset.active_items),
        "deferred_items": len(dataset.deferred_items),
        "active_reference_count": dataset.active_reference_count,
    }
    try:
        client.create_dataset(
            name=dataset.langfuse_name,
            description=(
                f"Coffee Curator evaluation dataset ({dataset.name} {dataset.version}, "
                f"snapshot {dataset.snapshot_id})"
            ),
            metadata=dataset_metadata,
        )
        for item in dataset.items:
            status = DatasetStatus("ACTIVE" if item.is_active else "ARCHIVED")
            item_metadata: dict[str, Any] = {
                **item.raw_metadata,
                "question_id": item.id,
                "evaluation_status": item.evaluation_status,
                "evidence": [ev.to_dict() for ev in item.evidence],
            }
            client.create_dataset_item(
                dataset_name=dataset.langfuse_name,
                id=dataset.langfuse_item_id(item.id),
                input={"question_id": item.id, "query": item.query},
                expected_output={
                    "reference_context_ids": list(item.reference_context_ids)
                },
                metadata=item_metadata,
                status=status,
            )
    except Exception as exc:
        raise EvaluationError(
            "sync_dataset",
            type(exc).__name__,
            kind="external_dependency",
            detail=dataset.langfuse_name,
        ) from exc

    return DatasetSyncSummary(
        dataset_name=dataset.langfuse_name,
        dataset_version=dataset.version,
        snapshot_id=dataset.snapshot_id,
        content_sha256=dataset.content_sha256,
        total_items=len(dataset.items),
        active_items=len(dataset.active_items),
        deferred_items=len(dataset.deferred_items),
        active_reference_count=dataset.active_reference_count,
    )


def _is_active_remote_item(item: DatasetItem) -> bool:
    status = getattr(item, "status", None)
    if status != DatasetStatus.ACTIVE and str(status) != "ACTIVE":
        return False
    metadata = item.metadata if isinstance(item.metadata, dict) else {}
    return metadata.get("evaluation_status") != "deferred"


def _matches_local_item(remote_item: DatasetItem, local_item: Any) -> bool:
    remote_input = remote_item.input if isinstance(remote_item.input, dict) else {}
    remote_expected = (
        remote_item.expected_output
        if isinstance(remote_item.expected_output, dict)
        else {}
    )
    remote_meta = remote_item.metadata if isinstance(remote_item.metadata, dict) else {}
    return (
        remote_input.get("query") == local_item.query
        and remote_expected.get("reference_context_ids")
        == list(local_item.reference_context_ids)
        and remote_meta.get("comparison_product_ids", [])
        == list(local_item.comparison_product_ids)
    )


def fetch_active_dataset_items(
    client: Langfuse, dataset: EvalDataset
) -> tuple[list[DatasetItem], datetime | None]:
    """Fetch active items from Langfuse and verify their content matches the local dataset."""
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
        item.id: item for item in remote.items if _is_active_remote_item(item)
    }
    ordered: list[DatasetItem] = []
    missing: list[str] = []
    mismatched: list[str] = []
    for local_item in dataset.active_items:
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
