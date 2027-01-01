"""Completeness-only re-evaluation reusing saved request-understanding outputs from Langfuse."""

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal, cast
from uuid import uuid4

from langfuse import Langfuse
from langfuse.api.commons.types.score_data_type import ScoreDataType
from langfuse.api.scores.types.create_score_request import CreateScoreRequest
from langfuse.types import TraceContext

from coffee_curator.paths import ROOT

from ...understanding.models import (
    VALID_CLAIM_ASPECTS,
    VALID_EPISTEMIC_TYPES,
    VALID_MISSING_INFO_CAUSES,
    ClaimAspect,
    EpistemicType,
    MissingInfoCause,
    TokenUsage,
    UnderstandingClaim,
)
from ..adapters.langfuse import (
    _create_score_sync,
    langfuse_sdk_version,
    resolve_experiment_url,
)
from ..models import EvaluationError
from .models import MetricEvaluationResult, UnderstandingDataset
from .ports import UnderstandingJudge

logger = logging.getLogger(__name__)

DEFAULT_REEVAL_DATASET_PATH = (
    ROOT / "evals/datasets/coffee-request-understanding-v2.json"
)
DEFAULT_REEVAL_JUDGE_PATH = ROOT / "evals/judges/coffee-request-understanding-v2.json"

_EXPERIMENT_EPOCH = datetime(2020, 1, 1, tzinfo=UTC)

type ReevalItemStatus = Literal[
    "scored",
    "unscoreable",
    "failed",
    "skipped_system_failed",
    "missing_dataset_item",
]
type ReevalProgressCallback = Callable[
    [int, int, "CompletenessReevalItemOutcome"], None
]


@dataclass(frozen=True)
class UnderstandingExperimentItem:
    """Saved request-understanding output extracted from an existing Langfuse experiment."""

    question_id: str
    experiment_item_id: str
    trace_id: str
    root_observation_id: str | None
    task_observation_id: str | None
    understanding_observation_id: str | None
    system_status: Literal["ok", "failed"]
    claims: tuple[UnderstandingClaim, ...]
    system_error_reason: str | None = None


@dataclass(frozen=True)
class UnderstandingExperimentSnapshot:
    """Metadata and saved system outputs loaded from an existing Langfuse experiment."""

    experiment_id: str
    experiment_name: str
    items: tuple[UnderstandingExperimentItem, ...]


@dataclass(frozen=True)
class CompletenessReevalItemOutcome:
    """Result of re-evaluating Completeness for one saved experiment item."""

    question_id: str
    experiment_item_id: str
    trace_id: str
    understanding_observation_id: str | None
    status: ReevalItemStatus
    claim_count: int
    result: MetricEvaluationResult | None = None
    recorded: bool = False
    record_error_stage: str | None = None
    record_error_reason: str | None = None


@dataclass(frozen=True)
class CompletenessReevalSummary:
    """Run-level summary of a Completeness re-evaluation run."""

    eval_run_id: str
    eval_label: str
    item_score_name: str
    run_score_name: str
    source_experiment_id: str
    source_experiment_name: str
    experiment_url: str | None
    dataset_name: str
    dataset_version: str
    dataset_sha256: str
    judge_config_sha256: str
    judge_model: str
    judge_reasoning_effort: str
    judge_temperature: float
    judge_max_tokens: int
    langfuse_sdk_version: str
    evaluated_at: str
    duration_seconds: float
    total_experiment_items: int
    target_count: int
    skipped_system_failed_count: int
    valid_count: int
    failed_count: int
    unscoreable_count: int
    item_record_error_count: int
    record_error_count: int
    completeness_macro: float | None
    run_score_published: bool
    run_score_withheld_reason: str | None
    llm_calls: int
    usage: TokenUsage
    outcomes: tuple[CompletenessReevalItemOutcome, ...]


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


def _reconstruct_claims(
    raw_claims: Any, *, question_id: str
) -> tuple[UnderstandingClaim, ...]:
    if not isinstance(raw_claims, list):
        raise EvaluationError(
            "load_experiment",
            "invalid_saved_claims",
            kind="data",
            detail=question_id,
        )
    claims: list[UnderstandingClaim] = []
    for idx, entry in enumerate(raw_claims, start=1):
        if not isinstance(entry, dict):
            raise EvaluationError(
                "load_experiment",
                "invalid_saved_claim_entry",
                kind="data",
                detail=f"{question_id}#{idx}",
            )
        if "unit" in entry:
            try:
                claims.append(UnderstandingClaim.model_validate_json(json.dumps(entry)))
            except ValueError as exc:
                raise EvaluationError(
                    "load_experiment",
                    "invalid_saved_claim_entry",
                    kind="data",
                    detail=f"{question_id}#{idx}",
                ) from exc
            continue
        raw_id = entry.get("id", idx)
        claim_id = (
            raw_id if isinstance(raw_id, int) and not isinstance(raw_id, bool) else idx
        )
        raw_epistemic = str(entry.get("epistemic_type", "")).strip()
        if raw_epistemic not in VALID_EPISTEMIC_TYPES:
            raise EvaluationError(
                "load_experiment",
                "invalid_saved_epistemic_type",
                kind="data",
                detail=f"{question_id}#{idx}",
            )
        raw_aspect = str(entry.get("aspect", "")).strip()
        if raw_aspect not in VALID_CLAIM_ASPECTS:
            raise EvaluationError(
                "load_experiment",
                "invalid_saved_aspect",
                kind="data",
                detail=f"{question_id}#{idx}",
            )
        statement = str(entry.get("statement", "")).strip()
        reasoning = str(entry.get("reasoning", "")).strip()
        raw_quotes = entry.get("evidence_quotes") or []
        raw_kids = entry.get("knowledge_ids") or []
        raw_cause = entry.get("missing_info_cause")
        cause: MissingInfoCause | None = None
        if (
            isinstance(raw_cause, str)
            and raw_cause.strip() in VALID_MISSING_INFO_CAUSES
        ):
            cause = cast(MissingInfoCause, raw_cause.strip())
        claims.append(
            UnderstandingClaim(
                id=claim_id,
                epistemic_type=cast(EpistemicType, raw_epistemic),
                aspect=cast(ClaimAspect, raw_aspect),
                statement=statement,
                evidence_quotes=tuple(str(q) for q in raw_quotes if isinstance(q, str)),
                knowledge_ids=tuple(str(k) for k in raw_kids if isinstance(k, str)),
                reasoning=reasoning,
                missing_info_cause=cause,
            )
        )
    return tuple(claims)


def load_understanding_experiment_snapshot(
    client: Langfuse, experiment_id: str
) -> UnderstandingExperimentSnapshot:
    """Load saved request-understanding outputs from an existing Langfuse experiment."""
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

    items: list[UnderstandingExperimentItem] = []
    for raw_item in raw_items:
        trace_id = str(raw_item.trace_id)
        exp_item_id = str(getattr(raw_item, "experiment_item_id", "") or raw_item.id)
        try:
            obs_page = client.api.observations.get_many(
                trace_id=trace_id,
                fields="core,basic,io,metadata",
                limit=100,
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
        u_obs = by_name.get("request-understanding")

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
        u_output = (
            _parse_json_maybe(getattr(u_obs, "output", None))
            if u_obs is not None
            else None
        )

        question_id = _question_id_from_item(task_input, task_output, exp_item_id)
        if not isinstance(u_output, dict) or u_output.get("status") == "failed":
            reason = (
                str(u_output.get("reason"))
                if isinstance(u_output, dict) and u_output.get("reason")
                else "missing_understanding_output"
            )
            items.append(
                UnderstandingExperimentItem(
                    question_id=question_id,
                    experiment_item_id=exp_item_id,
                    trace_id=trace_id,
                    root_observation_id=str(root_obs.id)
                    if root_obs is not None
                    else None,
                    task_observation_id=str(task_obs.id)
                    if task_obs is not None
                    else None,
                    understanding_observation_id=str(u_obs.id)
                    if u_obs is not None
                    else None,
                    system_status="failed",
                    claims=(),
                    system_error_reason=reason,
                )
            )
            continue

        claims = _reconstruct_claims(u_output.get("claims"), question_id=question_id)
        items.append(
            UnderstandingExperimentItem(
                question_id=question_id,
                experiment_item_id=exp_item_id,
                trace_id=trace_id,
                root_observation_id=str(root_obs.id) if root_obs is not None else None,
                task_observation_id=str(task_obs.id) if task_obs is not None else None,
                understanding_observation_id=str(u_obs.id)
                if u_obs is not None
                else None,
                system_status="ok",
                claims=claims,
            )
        )

    items.sort(key=lambda entry: entry.question_id)
    return UnderstandingExperimentSnapshot(
        experiment_id=experiment_id,
        experiment_name=str(getattr(exp_meta, "name", experiment_id)),
        items=tuple(items),
    )


def completeness_reeval_score_names(eval_label: str) -> tuple[str, str]:
    """Build version-isolated item and aggregate Completeness score names."""
    label = eval_label.strip()
    if not label:
        raise EvaluationError("configure", "empty_eval_label", kind="input")
    return f"completeness:{label}", f"completeness_macro:{label}"


def _make_eval_run_id() -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{uuid4().hex[:6]}"


def _sum_usage(usages: list[TokenUsage | None]) -> TokenUsage:
    prompts = [u.prompt_tokens for u in usages if u and u.prompt_tokens is not None]
    completions = [
        u.completion_tokens for u in usages if u and u.completion_tokens is not None
    ]
    totals = [u.total_tokens for u in usages if u and u.total_tokens is not None]
    return TokenUsage(
        prompt_tokens=sum(prompts) if prompts else None,
        completion_tokens=sum(completions) if completions else None,
        total_tokens=sum(totals) if totals else None,
    )


def _record_reeval_item(
    client: Langfuse,
    *,
    source_experiment_id: str,
    item: UnderstandingExperimentItem,
    required: tuple[str, ...],
    result: MetricEvaluationResult,
    dataset: UnderstandingDataset,
    judge: UnderstandingJudge,
    eval_run_id: str,
    eval_label: str,
    item_score_name: str,
    evaluated_at: str,
) -> None:
    trace_ctx: TraceContext = (
        {"trace_id": item.trace_id, "parent_span_id": item.root_observation_id}
        if item.root_observation_id
        else {"trace_id": item.trace_id}
    )
    obs_input: dict[str, Any] = {
        "question_id": item.question_id,
        "required": [
            {"id": idx, "text": text} for idx, text in enumerate(required, start=1)
        ],
        "claims": [c.to_completeness_claim() for c in item.claims],
    }
    obs_output: dict[str, Any] = {
        "status": result.status,
        "score": result.score,
        "expected_count": result.expected_count,
        "verdicts": [v.to_dict() for v in result.verdicts],
        "error_stage": result.error_stage,
        "error_reason": result.error_reason,
        "http_status": result.error_status,
        "detail": result.detail,
    }
    base_meta: dict[str, Any] = {
        "eval_run_id": eval_run_id,
        "eval_label": eval_label,
        "source_experiment_id": source_experiment_id,
        "understanding_observation_id": item.understanding_observation_id,
        "question_id": item.question_id,
        "dataset_name": dataset.langfuse_name,
        "dataset_version": dataset.version,
        "dataset_sha256": dataset.content_sha256,
        "judge_config_sha256": judge.config.content_sha256,
        "judge_model": judge.config.model,
        "reasoning_effort": judge.config.reasoning_effort,
        "temperature": judge.config.temperature,
        "completion_limit": judge.config.max_tokens,
        "evaluated_at": evaluated_at,
    }
    level: Literal["DEFAULT", "WARNING", "ERROR"] = (
        "DEFAULT"
        if result.status == "scored"
        else "WARNING"
        if result.status == "unscoreable"
        else "ERROR"
    )
    evaluator_obs_id: str | None = None
    try:
        with client.start_as_current_observation(
            trace_context=trace_ctx,
            name="completeness-reevaluation",
            as_type="evaluator",
            input=obs_input,
            output=obs_output,
            metadata={
                **base_meta,
                "llm_calls": result.llm_calls,
                "usage": result.usage.to_dict() if result.usage else None,
            },
            level=level,
            status_message=result.error_reason,
        ) as eval_obs:
            evaluator_obs_id = getattr(eval_obs, "id", None)
    except Exception as exc:
        raise EvaluationError(
            "record_observation",
            type(exc).__name__,
            kind="external_dependency",
            detail=f"{item.question_id} ({item.trace_id})",
        ) from exc

    if result.status == "scored" and result.score is not None:
        satisfied = sum(v.verdict for v in result.verdicts)
        score_meta: dict[str, Any] = {
            **base_meta,
            "satisfied_count": satisfied,
            "required_count": result.expected_count,
            "claim_count": len(item.claims),
            "llm_calls": result.llm_calls,
        }
        if evaluator_obs_id:
            score_meta["evaluator_observation_id"] = evaluator_obs_id
        score_req = CreateScoreRequest(
            id=f"comp-{eval_run_id}-{item.question_id}",
            trace_id=item.trace_id,
            observation_id=item.task_observation_id,
            name=item_score_name,
            value=result.score,
            data_type=ScoreDataType("NUMERIC"),
            environment="sdk-experiment",
            comment=(
                f"eval_run_id={eval_run_id}, dataset={dataset.version}, "
                f"judge={judge.config.model}, satisfied={satisfied}/{result.expected_count}"
            ),
            metadata=score_meta,
        )
        _create_score_sync(client, score_req, stage="record_score")


def reevaluate_experiment_completeness(
    experiment_id: str,
    *,
    dataset: UnderstandingDataset,
    client: Langfuse,
    judge: UnderstandingJudge,
    eval_run_id: str | None = None,
    eval_label: str | None = None,
    limit: int | None = None,
    on_progress: ReevalProgressCallback | None = None,
) -> CompletenessReevalSummary:
    """Re-evaluate Completeness on saved system outputs without calling the system or Validity Judge."""
    if limit is not None and limit < 1:
        raise EvaluationError("configure", "invalid_limit", kind="input")

    run_id = (
        eval_run_id.strip()
        if eval_run_id and eval_run_id.strip()
        else _make_eval_run_id()
    )
    label = (
        eval_label.strip()
        if eval_label and eval_label.strip()
        else f"{dataset.version}-{run_id}"
    )
    item_score_name, run_score_name = completeness_reeval_score_names(label)

    started_at = datetime.now(UTC).isoformat()
    t0 = time.monotonic()

    snapshot = load_understanding_experiment_snapshot(client, experiment_id)
    selected_items = snapshot.items[:limit] if limit is not None else snapshot.items
    dataset_by_id = {it.id: it for it in dataset.items}
    sdk_ver = langfuse_sdk_version()

    outcomes: list[CompletenessReevalItemOutcome] = []
    item_record_error_count = 0
    record_error_count = 0

    for idx, item in enumerate(selected_items, start=1):
        if item.system_status != "ok":
            outcome = CompletenessReevalItemOutcome(
                question_id=item.question_id,
                experiment_item_id=item.experiment_item_id,
                trace_id=item.trace_id,
                understanding_observation_id=item.understanding_observation_id,
                status="skipped_system_failed",
                claim_count=0,
                recorded=True,
            )
            outcomes.append(outcome)
            if on_progress is not None:
                on_progress(idx, len(selected_items), outcome)
            continue

        local_item = dataset_by_id.get(item.question_id)
        if local_item is None:
            outcome = CompletenessReevalItemOutcome(
                question_id=item.question_id,
                experiment_item_id=item.experiment_item_id,
                trace_id=item.trace_id,
                understanding_observation_id=item.understanding_observation_id,
                status="missing_dataset_item",
                claim_count=len(item.claims),
                recorded=False,
            )
            outcomes.append(outcome)
            if on_progress is not None:
                on_progress(idx, len(selected_items), outcome)
            continue

        # Completeness Judge strictly receives required + claims (never raw query).
        result = judge.evaluate_completeness(
            rubric=dataset.rubric.completeness,
            required=local_item.required,
            claims=item.claims,
        )

        recorded = False
        rec_err_stage: str | None = None
        rec_err_reason: str | None = None
        try:
            _record_reeval_item(
                client,
                source_experiment_id=experiment_id,
                item=item,
                required=local_item.required,
                result=result,
                dataset=dataset,
                judge=judge,
                eval_run_id=run_id,
                eval_label=label,
                item_score_name=item_score_name,
                evaluated_at=started_at,
            )
            recorded = True
        except EvaluationError as exc:
            item_record_error_count += 1
            record_error_count += 1
            rec_err_stage = exc.stage
            rec_err_reason = exc.reason
            logger.error(
                "completeness_reeval_record_failed",
                extra={
                    "run_id": item.trace_id,
                    "context": {
                        "eval_run_id": run_id,
                        "experiment_id": experiment_id,
                        "question_id": item.question_id,
                        "stage": exc.stage,
                        "reason": exc.reason,
                    },
                },
            )

        outcome = CompletenessReevalItemOutcome(
            question_id=item.question_id,
            experiment_item_id=item.experiment_item_id,
            trace_id=item.trace_id,
            understanding_observation_id=item.understanding_observation_id,
            status=result.status,
            claim_count=len(item.claims),
            result=result,
            recorded=recorded,
            record_error_stage=rec_err_stage,
            record_error_reason=rec_err_reason,
        )
        outcomes.append(outcome)
        if on_progress is not None:
            on_progress(idx, len(selected_items), outcome)

    flush_failed = False
    try:
        client.flush()
    except Exception as exc:  # noqa: BLE001
        flush_failed = True
        record_error_count += 1
        logger.error(
            "completeness_reeval_flush_failed",
            extra={
                "context": {
                    "eval_run_id": run_id,
                    "experiment_id": experiment_id,
                    "reason": type(exc).__name__,
                }
            },
        )

    duration = time.monotonic() - t0
    valid_scores = [
        o.result.score
        for o in outcomes
        if o.status == "scored" and o.result is not None and o.result.score is not None
    ]
    macro = sum(valid_scores) / len(valid_scores) if valid_scores else None
    skipped_count = sum(1 for o in outcomes if o.status == "skipped_system_failed")
    target_count = len(outcomes) - skipped_count
    valid_count = len(valid_scores)
    failed_count = sum(
        1 for o in outcomes if o.status in ("failed", "missing_dataset_item")
    )
    unscoreable_count = sum(1 for o in outcomes if o.status == "unscoreable")
    total_calls = sum(o.result.llm_calls for o in outcomes if o.result is not None)
    total_usage = _sum_usage([o.result.usage for o in outcomes if o.result is not None])

    run_score_published = False
    run_score_withheld_reason: str | None = None
    if macro is None:
        run_score_withheld_reason = "no_valid_evaluations"
    elif item_record_error_count > 0:
        run_score_withheld_reason = "item_record_failed"
    elif flush_failed:
        run_score_withheld_reason = "detail_flush_failed"
    else:
        run_meta: dict[str, Any] = {
            "eval_run_id": run_id,
            "eval_label": label,
            "source_experiment_id": experiment_id,
            "dataset_name": dataset.langfuse_name,
            "dataset_version": dataset.version,
            "dataset_sha256": dataset.content_sha256,
            "judge_config_sha256": judge.config.content_sha256,
            "judge_model": judge.config.model,
            "reasoning_effort": judge.config.reasoning_effort,
            "temperature": judge.config.temperature,
            "completion_limit": judge.config.max_tokens,
            "langfuse_sdk_version": sdk_ver,
            "evaluated_at": started_at,
            "total_experiment_items": len(outcomes),
            "target_count": target_count,
            "skipped_system_failed_count": skipped_count,
            "valid_count": valid_count,
            "failed_count": failed_count,
            "unscoreable_count": unscoreable_count,
            "llm_calls": total_calls,
            "duration_seconds": round(duration, 2),
        }
        run_req = CreateScoreRequest(
            id=f"comp-run-{run_id}",
            dataset_run_id=experiment_id,
            name=run_score_name,
            value=macro,
            data_type=ScoreDataType("NUMERIC"),
            environment="sdk-experiment",
            comment=(
                f"eval_run_id={run_id}, dataset={dataset.version}, "
                f"judge={judge.config.model}, macro avg, valid={valid_count}/{target_count}"
            ),
            metadata=run_meta,
        )
        try:
            _create_score_sync(client, run_req, stage="record_run_score")
            run_score_published = True
        except EvaluationError as exc:
            record_error_count += 1
            run_score_withheld_reason = "run_score_record_failed"
            logger.error(
                "completeness_reeval_run_record_failed",
                extra={
                    "context": {
                        "eval_run_id": run_id,
                        "experiment_id": experiment_id,
                        "stage": exc.stage,
                        "reason": exc.reason,
                    }
                },
            )

    return CompletenessReevalSummary(
        eval_run_id=run_id,
        eval_label=label,
        item_score_name=item_score_name,
        run_score_name=run_score_name,
        source_experiment_id=snapshot.experiment_id,
        source_experiment_name=snapshot.experiment_name,
        experiment_url=resolve_experiment_url(client, snapshot.experiment_id),
        dataset_name=dataset.langfuse_name,
        dataset_version=dataset.version,
        dataset_sha256=dataset.content_sha256,
        judge_config_sha256=judge.config.content_sha256,
        judge_model=judge.config.model,
        judge_reasoning_effort=judge.config.reasoning_effort,
        judge_temperature=judge.config.temperature,
        judge_max_tokens=judge.config.max_tokens,
        langfuse_sdk_version=sdk_ver,
        evaluated_at=started_at,
        duration_seconds=duration,
        total_experiment_items=len(outcomes),
        target_count=target_count,
        skipped_system_failed_count=skipped_count,
        valid_count=valid_count,
        failed_count=failed_count,
        unscoreable_count=unscoreable_count,
        item_record_error_count=item_record_error_count,
        record_error_count=record_error_count,
        completeness_macro=macro,
        run_score_published=run_score_published,
        run_score_withheld_reason=run_score_withheld_reason,
        llm_calls=total_calls,
        usage=total_usage,
        outcomes=tuple(outcomes),
    )
