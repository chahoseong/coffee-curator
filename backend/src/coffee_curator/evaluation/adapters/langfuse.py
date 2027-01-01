"""Langfuse adapter for evaluation dataset synchronization and experiment tracking."""

import json
import logging
import os
import urllib.parse
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version
from typing import Any, Literal

from langfuse import Langfuse
from langfuse.api.commons.types.dataset_item import DatasetItem
from langfuse.api.commons.types.dataset_status import DatasetStatus
from langfuse.api.commons.types.score_data_type import ScoreDataType
from langfuse.api.scores.types.create_score_batch_results import (
    CreateScoreBatchResults,
)
from langfuse.api.scores.types.create_score_request import CreateScoreRequest
from langfuse.types import TraceContext

from ...recommendation.adapters.langfuse import git_commit, mask_sensitive
from ..models import (
    DatasetSyncSummary,
    EvalDataset,
    EvaluationError,
    ExperimentAnswerItem,
    ExperimentSnapshot,
    FaithfulnessAttempt,
    FaithfulnessItemOutcome,
)

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT_SECONDS = 10
_EXPERIMENT_EPOCH = datetime(2020, 1, 1, tzinfo=UTC)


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


def _parse_json_maybe(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def _question_id_from_item(
    task_input: Any, task_output: Any, experiment_item_id: str
) -> str:
    if isinstance(task_input, dict):
        qid = task_input.get("question_id")
        if isinstance(qid, str) and qid.strip():
            return qid.strip()
    if isinstance(task_output, dict):
        qid = task_output.get("question_id")
        if isinstance(qid, str) and qid.strip():
            return qid.strip()
    if ":" in experiment_item_id:
        return experiment_item_id.rsplit(":", maxsplit=1)[-1]
    return experiment_item_id


def _extract_contexts_from_retriever(ret_obs: Any) -> tuple[str, ...]:
    if ret_obs is None:
        return ()
    output = _parse_json_maybe(getattr(ret_obs, "output", None))
    if not isinstance(output, dict):
        return ()
    candidates = output.get("candidates")
    if not isinstance(candidates, list):
        return ()
    ranked = sorted(
        (c for c in candidates if isinstance(c, dict)),
        key=lambda c: c.get("rank", 0) if isinstance(c.get("rank"), int) else 0,
    )
    texts: list[str] = []
    for candidate in ranked:
        text = candidate.get("text")
        if isinstance(text, str) and text.strip():
            texts.append(text)
    return tuple(texts)


def _extract_response(gen_obs: Any, task_output: Any) -> str | None:
    if gen_obs is not None:
        gen_out = _parse_json_maybe(getattr(gen_obs, "output", None))
        if isinstance(gen_out, str) and gen_out.strip():
            return gen_out.strip()
    if isinstance(task_output, dict):
        if task_output.get("status") == "generation_failed":
            return None
        answer = task_output.get("answer")
        if isinstance(answer, str) and answer.strip():
            return answer.strip()
    return None


def resolve_experiment_url(client: Langfuse, experiment_id: str) -> str | None:
    """Build the Langfuse Web UI URL for an experiment if project ID is resolvable."""
    try:
        project_id = client._get_project_id()
    except Exception:  # noqa: BLE001
        return None
    if not project_id:
        return None
    base_url = getattr(client, "_base_url", "").rstrip("/")
    if not base_url:
        return None
    encoded = urllib.parse.quote(experiment_id, safe="")
    return f"{base_url}/project/{project_id}/experiments/results?baseline={encoded}"


def load_experiment_snapshot(
    client: Langfuse, experiment_id: str
) -> ExperimentSnapshot:
    """Load an existing Langfuse experiment's inputs (query, retrieved contexts, answer)."""
    if not experiment_id.strip():
        raise EvaluationError("load_experiment", "empty_experiment_id", kind="input")

    exp_meta: Any | None = None
    try:
        cursor: str | None = None
        while True:
            page = client.api.experiments.list(
                from_start_time=_EXPERIMENT_EPOCH,
                limit=100,
                cursor=cursor,
            )
            for candidate in page.data:
                if candidate.id == experiment_id:
                    exp_meta = candidate
                    break
            if exp_meta is not None:
                break
            cursor = getattr(page.meta, "cursor", None)
            if not cursor:
                break
    except Exception as exc:
        raise EvaluationError(
            "load_experiment",
            type(exc).__name__,
            kind="external_dependency",
            detail=experiment_id,
        ) from exc

    if exp_meta is None:
        raise EvaluationError(
            "load_experiment",
            "experiment_not_found",
            kind="input",
            detail=experiment_id,
        )

    raw_items: list[Any] = []
    try:
        item_cursor: str | None = None
        while True:
            item_page = client.api.experiments.list_items(
                experiment_id=experiment_id,
                from_start_time=_EXPERIMENT_EPOCH,
                limit=100,
                cursor=item_cursor,
            )
            raw_items.extend(item_page.data)
            item_cursor = getattr(item_page.meta, "cursor", None)
            if not item_cursor:
                break
    except Exception as exc:
        raise EvaluationError(
            "load_experiment",
            type(exc).__name__,
            kind="external_dependency",
            detail=experiment_id,
        ) from exc

    if not raw_items:
        raise EvaluationError(
            "load_experiment",
            "empty_experiment",
            kind="data",
            detail=experiment_id,
        )

    answer_items: list[ExperimentAnswerItem] = []
    for raw_item in raw_items:
        trace_id = str(raw_item.trace_id)
        exp_item_id = str(getattr(raw_item, "experiment_item_id", "") or raw_item.id)
        try:
            obs_page = client.api.observations.get_many(
                trace_id=trace_id,
                fields="core,basic,io,metadata",
                limit=50,
            )
        except Exception as exc:
            raise EvaluationError(
                "load_experiment",
                type(exc).__name__,
                kind="external_dependency",
                detail=f"trace_id={trace_id}",
            ) from exc

        by_name: dict[str, Any] = {}
        for obs in obs_page.data:
            obs_name = getattr(obs, "name", None)
            if isinstance(obs_name, str) and obs_name not in by_name:
                by_name[obs_name] = obs

        root_obs = by_name.get("experiment-item-run")
        task_obs = by_name.get("experiment-item-task")
        ret_obs = by_name.get("weaviate-vector-search")
        gen_obs = by_name.get("answer-generation")

        task_input = (
            _parse_json_maybe(getattr(task_obs, "input", None))
            if task_obs is not None
            else None
        )
        task_output = (
            _parse_json_maybe(getattr(task_obs, "output", None))
            if task_obs is not None
            else None
        )

        question_id = _question_id_from_item(task_input, task_output, exp_item_id)
        raw_query = task_input.get("query") if isinstance(task_input, dict) else None
        user_input = (
            raw_query.strip()
            if isinstance(raw_query, str) and raw_query.strip()
            else None
        )
        contexts = _extract_contexts_from_retriever(ret_obs)
        response = _extract_response(gen_obs, task_output)

        answer_items.append(
            ExperimentAnswerItem(
                question_id=question_id,
                experiment_item_id=exp_item_id,
                trace_id=trace_id,
                root_observation_id=(
                    str(root_obs.id) if root_obs is not None else None
                ),
                task_observation_id=(
                    str(task_obs.id)
                    if task_obs is not None
                    else str(getattr(raw_item, "id", "")) or None
                ),
                user_input=user_input,
                retrieved_contexts=contexts,
                response=response,
            )
        )

    answer_items.sort(key=lambda entry: entry.question_id)
    return ExperimentSnapshot(
        experiment_id=experiment_id,
        experiment_name=str(getattr(exp_meta, "name", experiment_id)),
        dataset_id=getattr(exp_meta, "dataset_id", None),
        items=tuple(answer_items),
    )


def _create_score_sync(
    client: Langfuse, request: CreateScoreRequest, *, stage: str
) -> None:
    try:
        result = client.api.scores.create(request=[request])
    except Exception as exc:
        raise EvaluationError(
            stage,
            type(exc).__name__,
            kind="external_dependency",
            detail=request.name,
        ) from exc

    if isinstance(result, CreateScoreBatchResults) and (
        result.rejected > 0 or result.errors or result.accepted < 1
    ):
        error_msg = (
            "; ".join(str(err.message) for err in result.errors)
            if result.errors
            else f"accepted={result.accepted}, rejected={result.rejected}"
        )
        raise EvaluationError(
            stage,
            "langfuse_score_rejected",
            kind="external_dependency",
            detail=f"{request.name}: {error_msg}",
        )


def _attempt_obs_output(attempt: FaithfulnessAttempt) -> dict[str, Any]:
    faithful_count = sum(1 for v in attempt.verdicts if v.verdict == 1)
    obs_output: dict[str, Any] = {
        "status": attempt.status,
        "attempt": attempt.attempt,
        "is_retry": attempt.is_retry,
        "extracted_statement_count": len(attempt.statements),
        "verdict_count": len(attempt.verdicts),
        "extracted_statements": list(attempt.statements),
        "verdicts": [v.to_dict() for v in attempt.verdicts],
    }
    if attempt.status == "scored":
        obs_output["score"] = attempt.score
        obs_output["faithful_count"] = faithful_count
    else:
        obs_output["stage"] = attempt.error_stage
        obs_output["reason"] = attempt.error_reason
        if attempt.error_status is not None:
            obs_output["http_status"] = attempt.error_status
        if attempt.missing_statements:
            obs_output["missing_statements"] = list(attempt.missing_statements)
        if attempt.unexpected_statements:
            obs_output["unexpected_statements"] = list(attempt.unexpected_statements)
    return obs_output


def record_faithfulness_item(
    client: Langfuse,
    *,
    experiment_id: str,
    item: ExperimentAnswerItem,
    outcome: FaithfulnessItemOutcome,
    eval_run_id: str,
    eval_label: str,
    item_score_name: str,
    judge_model: str,
    reasoning_effort: str,
    max_tokens: int | None,
    ragas_version: str,
    evaluated_at: str,
) -> None:
    """Attach per-attempt evaluator observations and (when scored) one synchronous Score."""
    trace_ctx: TraceContext = (
        {"trace_id": item.trace_id, "parent_span_id": item.root_observation_id}
        if item.root_observation_id
        else {"trace_id": item.trace_id}
    )
    obs_input: dict[str, Any] = {
        "question_id": item.question_id,
        "user_input": item.user_input,
        "retrieved_context_count": len(item.retrieved_contexts),
        "response_length": len(item.response or ""),
    }
    base_meta: dict[str, Any] = {
        "eval_run_id": eval_run_id,
        "eval_label": eval_label,
        "experiment_id": experiment_id,
        "question_id": item.question_id,
        "judge_model": judge_model,
        "reasoning_effort": reasoning_effort,
        "ragas_version": ragas_version,
        "evaluated_at": evaluated_at,
    }
    if max_tokens is not None:
        base_meta["max_tokens"] = max_tokens

    final_obs_id: str | None = None
    try:
        if outcome.attempts:
            total_attempts = len(outcome.attempts)
            for attempt_rec in outcome.attempts:
                is_final = attempt_rec.attempt == outcome.final_attempt
                level: Literal["DEFAULT", "WARNING", "ERROR"] = (
                    "DEFAULT"
                    if attempt_rec.status == "scored"
                    else "WARNING"
                    if attempt_rec.status in ("unscoreable", "missing_input")
                    else "ERROR"
                )
                obs_meta = {
                    **base_meta,
                    "attempt": attempt_rec.attempt,
                    "total_attempts": total_attempts,
                    "is_retry": attempt_rec.is_retry,
                    "is_final_attempt": is_final,
                    "llm_calls": attempt_rec.llm_calls,
                    "status": attempt_rec.status,
                }
                with client.start_as_current_observation(
                    trace_context=trace_ctx,
                    name="faithfulness-evaluation",
                    as_type="evaluator",
                    input=obs_input,
                    output=_attempt_obs_output(attempt_rec),
                    metadata=obs_meta,
                    level=level,
                    status_message=attempt_rec.error_reason,
                ) as eval_obs:
                    if is_final:
                        final_obs_id = getattr(eval_obs, "id", None)
        else:
            obs_output: dict[str, Any] = {
                "status": outcome.status,
                "attempt": 0,
                "is_retry": False,
                "extracted_statement_count": 0,
                "verdict_count": 0,
                "extracted_statements": [],
                "verdicts": [],
                "stage": outcome.error_stage,
                "reason": outcome.error_reason,
            }
            obs_meta = {
                **base_meta,
                "attempt": 0,
                "total_attempts": 0,
                "is_retry": False,
                "is_final_attempt": True,
                "llm_calls": 0,
                "status": outcome.status,
            }
            with client.start_as_current_observation(
                trace_context=trace_ctx,
                name="faithfulness-evaluation",
                as_type="evaluator",
                input=obs_input,
                output=obs_output,
                metadata=obs_meta,
                level="WARNING",
                status_message=outcome.error_reason,
            ) as eval_obs:
                final_obs_id = getattr(eval_obs, "id", None)
    except Exception as exc:
        raise EvaluationError(
            "record_observation",
            type(exc).__name__,
            kind="external_dependency",
            detail=f"{item.question_id} ({item.trace_id})",
        ) from exc

    if outcome.status == "scored" and outcome.score is not None:
        faithful_count = sum(1 for v in outcome.verdicts if v.verdict == 1)
        score_meta: dict[str, Any] = {
            **base_meta,
            "extracted_statement_count": len(outcome.statements),
            "verdict_count": len(outcome.verdicts),
            "faithful_count": faithful_count,
            "attempts": len(outcome.attempts),
            "final_attempt": outcome.final_attempt,
            "retried": outcome.retried,
            "llm_calls": outcome.llm_calls,
        }
        if final_obs_id:
            score_meta["evaluator_observation_id"] = final_obs_id
        score_req = CreateScoreRequest(
            id=f"faith-{eval_run_id}-{item.question_id}",
            trace_id=item.trace_id,
            observation_id=item.task_observation_id,
            name=item_score_name,
            value=outcome.score,
            data_type=ScoreDataType("NUMERIC"),
            environment="sdk-experiment",
            comment=(
                f"eval_run_id={eval_run_id}, model={judge_model}, "
                f"attempt={outcome.final_attempt}/{len(outcome.attempts)}, "
                f"faithful={faithful_count}/{len(outcome.verdicts)}"
            ),
            metadata=score_meta,
        )
        _create_score_sync(client, score_req, stage="record_score")


def record_faithfulness_run_aggregate(
    client: Langfuse,
    *,
    experiment_id: str,
    eval_run_id: str,
    eval_label: str,
    run_score_name: str,
    faithfulness_macro: float,
    judge_model: str,
    reasoning_effort: str,
    max_tokens: int | None,
    ragas_version: str,
    sdk_version: str,
    evaluated_at: str,
    target_count: int,
    initial_valid_count: int,
    initial_failed_count: int,
    retry_eligible_count: int,
    retried_count: int,
    retry_succeeded_count: int,
    retry_failed_count: int,
    valid_count: int,
    failed_count: int,
    unscoreable_count: int,
    missing_input_count: int,
    total_llm_calls: int,
    duration_seconds: float,
) -> None:
    """Synchronously record the run-level Faithfulness Macro Average on the existing experiment."""
    meta: dict[str, Any] = {
        "eval_run_id": eval_run_id,
        "eval_label": eval_label,
        "experiment_id": experiment_id,
        "judge_model": judge_model,
        "reasoning_effort": reasoning_effort,
        "ragas_version": ragas_version,
        "langfuse_sdk_version": sdk_version,
        "evaluated_at": evaluated_at,
        "target_count": target_count,
        "initial_valid_count": initial_valid_count,
        "initial_failed_count": initial_failed_count,
        "retry_eligible_count": retry_eligible_count,
        "retried_count": retried_count,
        "retry_succeeded_count": retry_succeeded_count,
        "retry_failed_count": retry_failed_count,
        "valid_count": valid_count,
        "failed_count": failed_count,
        "unscoreable_count": unscoreable_count,
        "missing_input_count": missing_input_count,
        "total_llm_calls": total_llm_calls,
        "duration_seconds": round(duration_seconds, 2),
    }
    if max_tokens is not None:
        meta["max_tokens"] = max_tokens
    score_req = CreateScoreRequest(
        id=f"faith-run-{eval_run_id}",
        dataset_run_id=experiment_id,
        name=run_score_name,
        value=faithfulness_macro,
        data_type=ScoreDataType("NUMERIC"),
        environment="sdk-experiment",
        comment=(
            f"eval_run_id={eval_run_id}, model={judge_model}, "
            f"macro avg, valid={valid_count}/{target_count}, retried={retried_count}"
        ),
        metadata=meta,
    )
    _create_score_sync(client, score_req, stage="record_run_score")
