"""Langfuse Experiment runner for user request understanding evaluation."""

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from langfuse import Evaluation, Langfuse
from langfuse.experiment import ExperimentItem, ExperimentItemResult

from ...knowledge import KnowledgeRepository
from ...understanding.models import (
    SCHEMA_VERSION,
    RequestUnderstanding,
    TokenUsage,
    UnderstandingError,
)
from ...understanding.ports import RequestUnderstandingModel
from ...understanding.prompt import PROMPT_SHA256
from ...understanding.service import understand_request
from ..adapters.langfuse import langfuse_sdk_version
from ..models import EvaluationError
from .dataset import fetch_understanding_dataset_items, sync_understanding_dataset
from .models import (
    MetricEvaluationResult,
    UnderstandingDataset,
    UnderstandingDatasetItem,
    UnderstandingEvalSummary,
    UnderstandingItemOutcome,
)
from .ports import UnderstandingJudge

logger = logging.getLogger(__name__)

DEFAULT_UNDERSTANDING_EXPERIMENT_NAME = "request-understanding-units-v1"

type UnderstandingProgressCallback = Callable[
    [int, int, UnderstandingItemOutcome], None
]


def _item_question_id(item: Any) -> str:
    input_data = (
        item.get("input") if isinstance(item, dict) else getattr(item, "input", None)
    )
    if isinstance(input_data, dict):
        qid = input_data.get("question_id")
        if isinstance(qid, str) and qid.strip():
            return qid.strip()
    metadata = (
        item.get("metadata")
        if isinstance(item, dict)
        else getattr(item, "metadata", None)
    )
    if isinstance(metadata, dict):
        qid = metadata.get("question_id")
        if isinstance(qid, str) and qid.strip():
            return qid.strip()
    item_id = item.get("id") if isinstance(item, dict) else getattr(item, "id", None)
    return str(item_id or "unknown")


def _extract_query(item: Any) -> str:
    input_data = (
        item.get("input") if isinstance(item, dict) else getattr(item, "input", None)
    )
    if isinstance(input_data, dict):
        query = input_data.get("query")
        if isinstance(query, str) and query.strip():
            return query.strip()
    raise EvaluationError("run_item", "missing_item_query", kind="data")


def _sum_usage(usages: Sequence[TokenUsage | None]) -> TokenUsage:
    prompts = [
        u.prompt_tokens for u in usages if u is not None and u.prompt_tokens is not None
    ]
    completions = [
        u.completion_tokens
        for u in usages
        if u is not None and u.completion_tokens is not None
    ]
    totals = [
        u.total_tokens for u in usages if u is not None and u.total_tokens is not None
    ]
    return TokenUsage(
        prompt_tokens=sum(prompts) if prompts else None,
        completion_tokens=sum(completions) if completions else None,
        total_tokens=sum(totals) if totals else None,
    )


def _judge_result(
    expected_count: int, evaluate: Callable[[], MetricEvaluationResult | None]
) -> MetricEvaluationResult:
    try:
        result = evaluate()
    except Exception as exc:  # noqa: BLE001 - isolate each judge and record its failure
        return _failed_metric(expected_count, exc)
    if result is None or (result.status == "scored" and result.score is None):
        return _failed_metric(expected_count)
    return result


def _failed_metric(
    expected_count: int, exc: Exception | None = None
) -> MetricEvaluationResult:
    return MetricEvaluationResult(
        status="failed",
        score=None,
        verdicts=(),
        expected_count=expected_count,
        llm_calls=0,  # No confirmed calls or usage without a judge result.
        error_stage="judge" if exc is not None else "run_item",
        error_reason=type(exc).__name__
        if exc is not None
        else "missing_evaluation_result",
    )


@dataclass(frozen=True)
class _MetricStats:
    macro: float | None
    valid: int
    failed: int
    unscoreable: int


def _metric_stats(results: Sequence[MetricEvaluationResult]) -> _MetricStats:
    scores = [
        res.score for res in results if res.status == "scored" and res.score is not None
    ]
    return _MetricStats(
        macro=sum(scores) / len(scores) if scores else None,
        valid=len(scores),
        failed=sum(r.status == "failed" for r in results),
        unscoreable=sum(r.status == "unscoreable" for r in results),
    )


def _obs_level(
    result: MetricEvaluationResult,
) -> Literal["DEFAULT", "WARNING", "ERROR"]:
    if result.status == "scored":
        return "DEFAULT"
    if result.status == "unscoreable":
        return "WARNING"
    return "ERROR"


def run_understanding_evaluation(
    dataset: UnderstandingDataset,
    *,
    knowledge: KnowledgeRepository,
    client: Langfuse,
    model: RequestUnderstandingModel,
    judge: UnderstandingJudge,
    version: str,
    experiment_name: str = DEFAULT_UNDERSTANDING_EXPERIMENT_NAME,
    run_name: str | None = None,
    description: str | None = None,
    limit: int | None = None,
    on_progress: UnderstandingProgressCallback | None = None,
) -> UnderstandingEvalSummary:
    """Sync dataset, run request understanding + Completeness/Validity judges, record in Langfuse."""
    if limit is not None and limit < 1:
        raise EvaluationError("configure", "invalid_limit", kind="input")

    started_at = datetime.now(UTC).isoformat()
    t0 = time.monotonic()

    sync_understanding_dataset(client, dataset)
    remote_items, dataset_version_ts = fetch_understanding_dataset_items(
        client, dataset
    )
    selected_items = remote_items[:limit] if limit is not None else remote_items
    if not selected_items:
        raise EvaluationError("load_langfuse_dataset", "no_active_items", kind="data")

    sdk_ver = langfuse_sdk_version()
    local_by_id: dict[str, UnderstandingDatasetItem] = {
        item.id: item for item in dataset.items
    }
    understanding_by_q: dict[str, RequestUnderstanding] = {}
    task_records: dict[str, dict[str, Any]] = {}
    completeness_by_q: dict[str, MetricEvaluationResult] = {}
    validity_by_q: dict[str, MetricEvaluationResult] = {}
    completed: set[str] = set()
    selected_ids = [_item_question_id(item) for item in selected_items]

    def _emit_progress(question_id: str) -> None:
        if on_progress is None or question_id in completed:
            return
        if task_records[question_id]["system_status"] == "ok" and (
            question_id not in completeness_by_q or question_id not in validity_by_q
        ):
            return
        completed.add(question_id)
        record = task_records[question_id]
        outcome = UnderstandingItemOutcome(
            question_id=question_id,
            query=record["query"],
            system_status=record["system_status"],
            understanding=understanding_by_q.get(question_id),
            completeness=completeness_by_q.get(question_id),
            validity=validity_by_q.get(question_id),
            trace_id=record.get("trace_id"),
            system_error_stage=record.get("error_stage"),
            system_error_kind=record.get("error_kind"),
            system_error_reason=record.get("error_reason"),
            system_error_status=record.get("error_status"),
        )
        on_progress(len(completed), len(selected_ids), outcome)

    def _finalize_metrics() -> tuple[int, _MetricStats, _MetricStats]:
        # Langfuse can continue after a missing evaluator. Only successful
        # system outputs require a result from each judge.
        successful = [
            qid
            for qid in selected_ids
            if task_records.get(qid, {}).get("system_status") == "ok"
        ]
        for qid in successful:
            for metric, results, expected in (
                ("completeness", completeness_by_q, len(local_by_id[qid].required)),
                ("validity", validity_by_q, len(understanding_by_q[qid].claims)),
            ):
                if results.get(qid) is None:
                    results[qid] = _failed_metric(expected)
                    logger.error(
                        "missing_evaluation_result",
                        extra={"context": {"question_id": qid, "metric": metric}},
                    )
            _emit_progress(qid)
        return (
            len(successful),
            _metric_stats([completeness_by_q[qid] for qid in successful]),
            _metric_stats([validity_by_q[qid] for qid in successful]),
        )

    def task(*, item: ExperimentItem, **kwargs: Any) -> dict[str, Any]:
        del kwargs
        question_id = _item_question_id(item)
        # Strict data separation: ONLY input.query and shared coffee knowledge enter the system.
        query = _extract_query(item)
        trace_id = client.get_current_trace_id()

        with client.start_as_current_observation(
            name="request-understanding",
            as_type="generation",
            model=model.model_name,
            input={
                "query": query,
                "knowledge_unit_count": len(knowledge.units),
                "knowledge_sha256": knowledge.content_sha256[:12],
            },
            version=version,
        ) as obs:
            try:
                record: dict[str, object] = {}
                result = understand_request(query, model, knowledge, record=record)
                understanding_by_q[question_id] = result
                task_records[question_id] = {
                    "system_status": "ok",
                    "query": query,
                    "trace_id": trace_id,
                }
                output_dict = result.to_dict()
                obs.update(
                    output=output_dict,
                    metadata={
                        "question_id": question_id,
                        "prompt_sha256": PROMPT_SHA256,
                        "claim_count": len(result.claims),
                        "explicit_count": len(result.explicit_claims),
                        "inferred_count": len(result.inferred_claims),
                        "uncertain_count": len(result.uncertain_claims),
                        "cited_knowledge_ids": list(result.cited_knowledge_ids),
                        "unknown_knowledge_ids": list(result.unknown_knowledge_ids),
                        "usage": result.usage.to_dict() if result.usage else None,
                    },
                )
                return {
                    "question_id": question_id,
                    "status": "ok",
                    **output_dict,
                }
            except UnderstandingError as exc:
                logger.error(
                    "understanding_eval_item_failed",
                    extra={
                        "run_id": trace_id,
                        "context": {
                            "question_id": question_id,
                            "stage": exc.stage,
                            "kind": exc.kind,
                            "reason": exc.reason,
                            "status": exc.status,
                        },
                    },
                )
                task_records[question_id] = {
                    "system_status": "failed",
                    "query": query,
                    "trace_id": trace_id,
                    "error_stage": exc.stage,
                    "error_kind": exc.kind,
                    "error_reason": exc.reason,
                    "error_status": exc.status,
                }
                obs.update(
                    output={
                        "status": "failed",
                        "stage": exc.stage,
                        "kind": exc.kind,
                        "reason": exc.reason,
                        "http_status": exc.status,
                        "invalid_field": record.get("invalid_field"),
                    },
                    level="ERROR",
                    status_message=exc.reason,
                )
                _emit_progress(question_id)
                raise
            except Exception as exc:
                logger.error(
                    "understanding_eval_item_failed",
                    extra={
                        "run_id": trace_id,
                        "context": {
                            "question_id": question_id,
                            "stage": "internal",
                            "kind": "internal",
                            "reason": type(exc).__name__,
                        },
                    },
                )
                task_records[question_id] = {
                    "system_status": "failed",
                    "query": query,
                    "trace_id": trace_id,
                    "error_stage": "internal",
                    "error_kind": "internal",
                    "error_reason": type(exc).__name__,
                    "error_status": None,
                }
                obs.update(
                    output={
                        "status": "failed",
                        "stage": "internal",
                        "reason": type(exc).__name__,
                    },
                    level="ERROR",
                    status_message=type(exc).__name__,
                )
                _emit_progress(question_id)
                raise

    def eval_completeness(
        *,
        input: Any,
        output: Any,
        expected_output: Any = None,
        **kwargs: Any,
    ) -> list[Evaluation]:
        del output, expected_output, kwargs
        question_id = (
            str(input.get("question_id", "unknown"))
            if isinstance(input, dict)
            else "unknown"
        )
        local_item = local_by_id[question_id]
        understanding = understanding_by_q.get(question_id)
        if understanding is None:
            return []

        result = _judge_result(
            len(local_item.required),
            lambda: judge.evaluate_completeness(
                rubric=dataset.rubric.completeness,
                required=local_item.required,
                claims=understanding.claims,
            ),
        )
        completeness_by_q[question_id] = result

        with client.start_as_current_observation(
            name="completeness-judge",
            as_type="evaluator",
            input={
                "question_id": question_id,
                "required": [
                    {"id": idx, "text": text}
                    for idx, text in enumerate(local_item.required, start=1)
                ],
                "claims": [c.to_completeness_claim() for c in understanding.claims],
            },
            output={
                "status": result.status,
                "score": result.score,
                "expected_count": result.expected_count,
                "verdicts": [v.to_dict() for v in result.verdicts],
                "error_stage": result.error_stage,
                "error_reason": result.error_reason,
                "http_status": result.error_status,
                "detail": result.detail,
            },
            metadata={
                "question_id": question_id,
                "judge_model": judge.config.model,
                "reasoning_effort": judge.config.reasoning_effort,
                "temperature": judge.config.temperature,
                "completion_limit": judge.config.max_tokens,
                "llm_calls": result.llm_calls,
                "usage": result.usage.to_dict() if result.usage else None,
            },
            level=_obs_level(result),
            status_message=result.error_reason,
        ):
            pass

        _emit_progress(question_id)

        if result.status == "scored" and result.score is not None:
            satisfied = sum(v.verdict for v in result.verdicts)
            return [
                Evaluation(
                    name="completeness",
                    value=result.score,
                    comment=(
                        f"satisfied={satisfied}/{result.expected_count}, "
                        f"judge={judge.config.model}"
                    ),
                    metadata={
                        "question_id": question_id,
                        "satisfied_count": satisfied,
                        "required_count": result.expected_count,
                        "judge_model": judge.config.model,
                    },
                )
            ]

        logger.warning(
            "understanding_completeness_not_scored",
            extra={
                "context": {
                    "question_id": question_id,
                    "status": result.status,
                    "stage": result.error_stage,
                    "reason": result.error_reason,
                    "detail": result.detail,
                }
            },
        )
        return []

    def eval_validity(
        *,
        input: Any,
        output: Any,
        expected_output: Any = None,
        **kwargs: Any,
    ) -> list[Evaluation]:
        del output, expected_output, kwargs
        question_id = (
            str(input.get("question_id", "unknown"))
            if isinstance(input, dict)
            else "unknown"
        )
        local_item = local_by_id[question_id]
        understanding = understanding_by_q.get(question_id)
        if understanding is None:
            return []

        # Include both dataset reference knowledge_ids AND any valid knowledge_ids cited by system.
        judge_knowledge_ids = list(local_item.knowledge_ids) + list(
            understanding.cited_knowledge_ids
        )
        knowledge_units = knowledge.select(judge_knowledge_ids)

        result = _judge_result(
            len(understanding.claims),
            lambda: judge.evaluate_validity(
                rubric=dataset.rubric.validity,
                query=local_item.query,
                claims=understanding.claims,
                knowledge_units=knowledge_units,
            ),
        )
        validity_by_q[question_id] = result

        with client.start_as_current_observation(
            name="validity-judge",
            as_type="evaluator",
            input={
                "question_id": question_id,
                "query": local_item.query,
                "claims": [c.to_validity_claim() for c in understanding.claims],
                "knowledge_ids": [u.id for u in knowledge_units],
                "unknown_knowledge_ids": list(understanding.unknown_knowledge_ids),
            },
            output={
                "status": result.status,
                "score": result.score,
                "expected_count": result.expected_count,
                "verdicts": [v.to_dict() for v in result.verdicts],
                "error_stage": result.error_stage,
                "error_reason": result.error_reason,
                "http_status": result.error_status,
                "detail": result.detail,
            },
            metadata={
                "question_id": question_id,
                "judge_model": judge.config.model,
                "reasoning_effort": judge.config.reasoning_effort,
                "temperature": judge.config.temperature,
                "completion_limit": judge.config.max_tokens,
                "llm_calls": result.llm_calls,
                "usage": result.usage.to_dict() if result.usage else None,
            },
            level=_obs_level(result),
            status_message=result.error_reason,
        ):
            pass

        _emit_progress(question_id)

        if result.status == "scored" and result.score is not None:
            valid_claims = sum(v.verdict for v in result.verdicts)
            return [
                Evaluation(
                    name="validity",
                    value=result.score,
                    comment=(
                        f"valid={valid_claims}/{result.expected_count}, "
                        f"judge={judge.config.model}"
                    ),
                    metadata={
                        "question_id": question_id,
                        "valid_claims": valid_claims,
                        "total_claims": result.expected_count,
                        "knowledge_ids": [u.id for u in knowledge_units],
                        "judge_model": judge.config.model,
                    },
                )
            ]

        logger.warning(
            "understanding_validity_not_scored",
            extra={
                "context": {
                    "question_id": question_id,
                    "status": result.status,
                    "stage": result.error_stage,
                    "reason": result.error_reason,
                    "detail": result.detail,
                }
            },
        )
        return []

    def eval_run_aggregates(
        *, item_results: list[ExperimentItemResult], **kwargs: Any
    ) -> list[Evaluation]:
        del item_results, kwargs
        sys_ok, comp, val = _finalize_metrics()

        sys_fail = len(selected_items) - sys_ok
        common_meta: dict[str, Any] = {
            "target_count": len(selected_items),
            "system_succeeded_count": sys_ok,
            "system_failed_count": sys_fail,
            "completeness_failed_count": comp.failed,
            "validity_failed_count": val.failed,
            "understanding_model": model.model_name,
            "judge_model": judge.config.model,
            "judge_reasoning_effort": judge.config.reasoning_effort,
            "judge_temperature": judge.config.temperature,
            "judge_completion_limit": judge.config.max_tokens,
            "dataset_sha256": dataset.content_sha256[:12],
            "knowledge_sha256": knowledge.content_sha256[:12],
        }
        evals: list[Evaluation] = []
        if comp.macro is not None:
            evals.append(
                Evaluation(
                    name="completeness_macro",
                    value=comp.macro,
                    comment=f"macro avg, valid={comp.valid}/{len(selected_items)}",
                    metadata={
                        **common_meta,
                        "valid_count": comp.valid,
                        "failed_count": comp.failed,
                    },
                )
            )
        if val.macro is not None:
            evals.append(
                Evaluation(
                    name="validity_macro",
                    value=val.macro,
                    comment=(
                        f"macro avg, valid={val.valid}/{len(selected_items)}, "
                        f"unscoreable={val.unscoreable}"
                    ),
                    metadata={
                        **common_meta,
                        "valid_count": val.valid,
                        "unscoreable_count": val.unscoreable,
                        "failed_count": val.failed,
                    },
                )
            )
        return evals

    experiment_metadata: dict[str, str] = {
        "understanding_schema": SCHEMA_VERSION,
        "understanding_prompt_sha256": PROMPT_SHA256,
        "git_commit": version,
        "dataset_name": dataset.langfuse_name,
        "dataset_version": dataset.version,
        "dataset_sha256": dataset.content_sha256,
        "knowledge_commit": dataset.knowledge_commit,
        "knowledge_sha256": knowledge.content_sha256,
        "knowledge_unit_count": str(len(knowledge.units)),
        "judge_config_sha256": judge.config.content_sha256,
        "understanding_model": model.model_name,
        "judge_model": judge.config.model,
        "judge_reasoning_effort": judge.config.reasoning_effort,
        "judge_temperature": str(judge.config.temperature),
        "judge_completion_limit": str(judge.config.max_tokens),
        "langfuse_sdk_version": sdk_ver,
        "target_items": str(len(selected_items)),
    }

    try:
        exp_result = client.run_experiment(
            name=experiment_name,
            run_name=run_name,
            description=description
            or (
                f"User request understanding evaluation on {dataset.langfuse_name} "
                f"(system={model.model_name}, judge={judge.config.model})"
            ),
            data=selected_items,
            task=task,
            evaluators=[eval_completeness, eval_validity],
            run_evaluators=[eval_run_aggregates],
            max_concurrency=1,
            metadata=experiment_metadata,
            _dataset_version=dataset_version_ts,
        )
    except Exception as exc:
        raise EvaluationError(
            "run_experiment",
            type(exc).__name__,
            kind="external_dependency",
            detail=experiment_name,
        ) from exc

    sys_ok, comp, val = _finalize_metrics()
    trace_by_q: dict[str, str | None] = {}
    for item_res in exp_result.item_results:
        trace_by_q[_item_question_id(item_res.item)] = item_res.trace_id

    outcomes: list[UnderstandingItemOutcome] = []
    for qid in selected_ids:
        local_item = local_by_id[qid]
        record = task_records.get(qid)
        if record is None:
            outcomes.append(
                UnderstandingItemOutcome(
                    question_id=qid,
                    query=local_item.query,
                    system_status="failed",
                    trace_id=trace_by_q.get(qid),
                    system_error_stage="run_item",
                    system_error_kind="internal",
                    system_error_reason="missing_task_record",
                )
            )
            continue

        outcomes.append(
            UnderstandingItemOutcome(
                question_id=qid,
                query=record["query"],
                system_status=record["system_status"],
                understanding=understanding_by_q.get(qid),
                completeness=completeness_by_q.get(qid),
                validity=validity_by_q.get(qid),
                trace_id=trace_by_q.get(qid) or record.get("trace_id"),
                system_error_stage=record.get("error_stage"),
                system_error_kind=record.get("error_kind"),
                system_error_reason=record.get("error_reason"),
                system_error_status=record.get("error_status"),
            )
        )

    duration = time.monotonic() - t0
    sys_fail = len(outcomes) - sys_ok

    understanding_calls_attr = getattr(model, "call_count", None)
    understanding_calls = (
        understanding_calls_attr
        if isinstance(understanding_calls_attr, int)
        else len(outcomes)
    )
    comp_calls = sum(
        o.completeness.llm_calls for o in outcomes if o.completeness is not None
    )
    val_calls = sum(o.validity.llm_calls for o in outcomes if o.validity is not None)

    understanding_usage = _sum_usage(
        [o.understanding.usage if o.understanding else None for o in outcomes]
    )
    judge_usage = _sum_usage(
        [o.completeness.usage if o.completeness else None for o in outcomes]
        + [o.validity.usage if o.validity else None for o in outcomes]
    )

    summary = UnderstandingEvalSummary(
        experiment_name=exp_result.name,
        run_name=exp_result.run_name,
        experiment_id=exp_result.experiment_id,
        experiment_url=exp_result.experiment_url,
        dataset_name=dataset.langfuse_name,
        dataset_version=dataset.version,
        dataset_sha256=dataset.content_sha256,
        knowledge_commit=dataset.knowledge_commit,
        knowledge_sha256=knowledge.content_sha256,
        judge_config_sha256=judge.config.content_sha256,
        understanding_model=model.model_name,
        judge_model=judge.config.model,
        judge_reasoning_effort=judge.config.reasoning_effort,
        judge_temperature=judge.config.temperature,
        judge_max_tokens=judge.config.max_tokens,
        git_commit=version,
        langfuse_sdk_version=sdk_ver,
        evaluated_at=started_at,
        duration_seconds=duration,
        target_count=len(outcomes),
        system_succeeded_count=sys_ok,
        system_failed_count=sys_fail,
        completeness_valid_count=comp.valid,
        completeness_failed_count=comp.failed,
        completeness_macro=comp.macro,
        validity_valid_count=val.valid,
        validity_unscoreable_count=val.unscoreable,
        validity_failed_count=val.failed,
        validity_macro=val.macro,
        understanding_llm_calls=understanding_calls,
        completeness_llm_calls=comp_calls,
        validity_llm_calls=val_calls,
        understanding_usage=understanding_usage,
        judge_usage=judge_usage,
        outcomes=tuple(outcomes),
    )
    logger.info(
        "understanding_evaluation_finished",
        extra={
            "context": {
                "experiment_id": summary.experiment_id,
                "run_name": summary.run_name,
                "understanding_model": summary.understanding_model,
                "judge_model": summary.judge_model,
                "target_count": summary.target_count,
                "system_succeeded": summary.system_succeeded_count,
                "system_failed": summary.system_failed_count,
                "completeness_macro": summary.completeness_macro,
                "completeness_valid": summary.completeness_valid_count,
                "completeness_failed": summary.completeness_failed_count,
                "validity_macro": summary.validity_macro,
                "validity_valid": summary.validity_valid_count,
                "validity_failed": summary.validity_failed_count,
                "validity_unscoreable": summary.validity_unscoreable_count,
                "duration_seconds": round(summary.duration_seconds, 2),
            }
        },
    )
    return summary
