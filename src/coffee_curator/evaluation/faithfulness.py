"""Answer faithfulness evaluation runner, validation, limited retry, and aggregation."""

import logging
import math
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import uuid4

from langfuse import Langfuse

from .adapters.langfuse import (
    langfuse_sdk_version,
    load_experiment_snapshot,
    record_faithfulness_item,
    record_faithfulness_run_aggregate,
    resolve_experiment_url,
)
from .metrics import ragas_version
from .models import (
    EvaluationError,
    ExperimentAnswerItem,
    FaithfulnessAttempt,
    FaithfulnessEvalOutput,
    FaithfulnessItemOutcome,
    FaithfulnessStatus,
    FaithfulnessSummary,
)
from .ports import FaithfulnessJudge

logger = logging.getLogger(__name__)

type FaithfulnessProgressCallback = Callable[[int, int, FaithfulnessItemOutcome], None]

# Only judge-model response / parsing / statement-verdict completeness defects are
# retried once at the evaluation level. Transport/HTTP failures (already retried by
# the HTTP adapter), auth/config errors, missing inputs, unscoreable 0-statement
# outputs, normal 0.0 scores, recording errors, and internal errors are NOT retried.
RETRYABLE_MODEL_RESPONSE_REASONS: frozenset[str] = frozenset(
    {
        "max_tokens_exhausted",
        "truncated_completion",
        "empty_choices",
        "empty_completion_content",
        "invalid_completion_response",
        "invalid_structured_output",
        "empty_statement",
        "missing_verdicts",
        "unexpected_verdicts",
        "statement_verdict_mismatch",
        "empty_verdict_statement",
        "empty_verdict_reason",
        "invalid_verdict_value",
        "nan_score",
    }
)


@dataclass(frozen=True)
class ValidatedFaithfulness:
    """Result of validating a single Faithfulness evaluation output."""

    status: FaithfulnessStatus
    score: float | None = None
    error_stage: str | None = None
    error_reason: str | None = None
    error_status: int | None = None
    missing_statements: tuple[str, ...] = ()
    unexpected_statements: tuple[str, ...] = ()


def _normalize_statement(text: str) -> str:
    """Normalize whitespace only (preserving Ragas's word-by-word contract)."""
    return " ".join(text.split())


def validate_faithfulness_output(
    eval_output: FaithfulnessEvalOutput,
) -> ValidatedFaithfulness:
    """Verify completeness and 1-to-1 statement-verdict correspondence."""
    if eval_output.error_reason is not None:
        return ValidatedFaithfulness(
            status="failed",
            error_stage=eval_output.error_stage or "evaluate",
            error_reason=eval_output.error_reason,
            error_status=eval_output.error_status,
        )

    statements = eval_output.statements
    verdicts = eval_output.verdicts

    if not statements:
        return ValidatedFaithfulness(
            status="unscoreable",
            error_stage="evaluate",
            error_reason=eval_output.unscoreable_reason or "no_statements_extracted",
        )

    if any(not stmt.strip() for stmt in statements):
        return ValidatedFaithfulness(
            status="failed",
            error_stage="judge_validate",
            error_reason="empty_statement",
        )

    if not verdicts:
        return ValidatedFaithfulness(
            status="failed",
            error_stage="judge_validate",
            error_reason="missing_verdicts",
            missing_statements=tuple(_normalize_statement(s) for s in statements),
        )

    if any(not v.statement.strip() for v in verdicts):
        return ValidatedFaithfulness(
            status="failed",
            error_stage="judge_validate",
            error_reason="empty_verdict_statement",
        )

    if any(not v.reason.strip() for v in verdicts):
        return ValidatedFaithfulness(
            status="failed",
            error_stage="judge_validate",
            error_reason="empty_verdict_reason",
        )

    if any(v.verdict not in (0, 1) for v in verdicts):
        return ValidatedFaithfulness(
            status="failed",
            error_stage="judge_validate",
            error_reason="invalid_verdict_value",
        )

    expected_counts = Counter(_normalize_statement(s) for s in statements)
    actual_counts = Counter(_normalize_statement(v.statement) for v in verdicts)
    if expected_counts != actual_counts:
        missing = tuple((expected_counts - actual_counts).elements())
        unexpected = tuple((actual_counts - expected_counts).elements())
        if missing and not unexpected:
            reason = "missing_verdicts"
        elif unexpected and not missing:
            reason = "unexpected_verdicts"
        else:
            reason = "statement_verdict_mismatch"
        return ValidatedFaithfulness(
            status="failed",
            error_stage="judge_validate",
            error_reason=reason,
            missing_statements=missing,
            unexpected_statements=unexpected,
        )

    if eval_output.score is None or math.isnan(eval_output.score):
        return ValidatedFaithfulness(
            status="failed",
            error_stage="judge_validate",
            error_reason="nan_score",
        )

    recomputed = sum(v.verdict for v in verdicts) / len(verdicts)
    if not math.isclose(eval_output.score, recomputed, abs_tol=1e-9):
        return ValidatedFaithfulness(
            status="failed",
            error_stage="judge_validate",
            error_reason="score_verdict_mismatch",
        )

    return ValidatedFaithfulness(status="scored", score=float(eval_output.score))


def is_retryable_attempt(attempt: FaithfulnessAttempt) -> bool:
    """Return True iff the attempt failed due to a retryable judge-model response defect."""
    return (
        attempt.status == "failed"
        and attempt.error_reason in RETRYABLE_MODEL_RESPONSE_REASONS
    )


def _run_attempt(
    judge: FaithfulnessJudge,
    item: ExperimentAnswerItem,
    *,
    attempt_no: int,
) -> FaithfulnessAttempt:
    assert item.user_input is not None
    assert item.response is not None
    is_retry = attempt_no > 1
    try:
        eval_output = judge.evaluate(
            user_input=item.user_input,
            response=item.response,
            retrieved_contexts=item.retrieved_contexts,
        )
        validated = validate_faithfulness_output(eval_output)
        return FaithfulnessAttempt(
            attempt=attempt_no,
            is_retry=is_retry,
            status=validated.status,
            score=validated.score,
            statements=eval_output.statements,
            verdicts=eval_output.verdicts,
            missing_statements=validated.missing_statements,
            unexpected_statements=validated.unexpected_statements,
            llm_calls=eval_output.llm_calls,
            error_stage=validated.error_stage,
            error_reason=validated.error_reason,
            error_status=validated.error_status,
        )
    except EvaluationError as exc:
        failed_calls = getattr(judge, "last_call_count", 0)
        return FaithfulnessAttempt(
            attempt=attempt_no,
            is_retry=is_retry,
            status="failed",
            llm_calls=failed_calls if isinstance(failed_calls, int) else 0,
            error_stage=exc.stage,
            error_reason=exc.reason,
            error_status=exc.status,
        )
    except Exception as exc:  # noqa: BLE001
        failed_calls = getattr(judge, "last_call_count", 0)
        return FaithfulnessAttempt(
            attempt=attempt_no,
            is_retry=is_retry,
            status="failed",
            llm_calls=failed_calls if isinstance(failed_calls, int) else 0,
            error_stage="evaluate",
            error_reason=type(exc).__name__,
        )


def _make_eval_run_id() -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{uuid4().hex[:6]}"


def _missing_input_reason(item: ExperimentAnswerItem) -> str | None:
    missing: list[str] = []
    if not item.user_input:
        missing.append("user_input")
    if not item.retrieved_contexts:
        missing.append("retrieved_contexts")
    if not item.response:
        missing.append("response")
    if not missing:
        return None
    return "missing_" + "_and_".join(missing)


def faithfulness_score_names(eval_label: str) -> tuple[str, str]:
    """Build run-isolated item and aggregate Faithfulness score names."""
    label = eval_label.strip()
    if not label:
        raise EvaluationError("configure", "empty_eval_label", kind="input")
    return f"faithfulness:{label}", f"faithfulness_macro:{label}"


def evaluate_experiment_answers(
    experiment_id: str,
    *,
    client: Langfuse,
    judge: FaithfulnessJudge,
    eval_run_id: str | None = None,
    eval_label: str | None = None,
    limit: int | None = None,
    on_progress: FaithfulnessProgressCallback | None = None,
) -> FaithfulnessSummary:
    """Evaluate answer faithfulness on an existing Langfuse experiment without re-running RAG."""
    if limit is not None and limit < 1:
        raise EvaluationError("configure", "invalid_limit", kind="input")

    run_id = (
        eval_run_id.strip()
        if eval_run_id and eval_run_id.strip()
        else _make_eval_run_id()
    )
    label = eval_label.strip() if eval_label and eval_label.strip() else run_id
    item_score_name, run_score_name = faithfulness_score_names(label)

    started_at = datetime.now(UTC).isoformat()
    t0 = time.monotonic()

    snapshot = load_experiment_snapshot(client, experiment_id)
    selected_items = snapshot.items[:limit] if limit is not None else snapshot.items
    total_target = len(selected_items)

    ragas_ver = ragas_version()
    sdk_ver = langfuse_sdk_version()
    judge_max_tokens_raw = getattr(judge, "max_tokens", None)
    judge_max_tokens = (
        judge_max_tokens_raw if isinstance(judge_max_tokens_raw, int) else None
    )

    outcomes: list[FaithfulnessItemOutcome] = []
    item_record_error_count = 0
    record_error_count = 0

    for index, item in enumerate(selected_items, start=1):
        missing_reason = _missing_input_reason(item)
        if missing_reason is not None:
            outcome = FaithfulnessItemOutcome(
                question_id=item.question_id,
                experiment_item_id=item.experiment_item_id,
                trace_id=item.trace_id,
                task_observation_id=item.task_observation_id,
                status="missing_input",
                error_stage="validate_input",
                error_reason=missing_reason,
            )
            logger.warning(
                "faithfulness_missing_input",
                extra={
                    "run_id": item.trace_id,
                    "context": {
                        "eval_run_id": run_id,
                        "experiment_id": experiment_id,
                        "question_id": item.question_id,
                        "reason": missing_reason,
                    },
                },
            )
        else:
            first = _run_attempt(judge, item, attempt_no=1)
            attempts: list[FaithfulnessAttempt] = [first]
            if is_retryable_attempt(first):
                logger.warning(
                    "faithfulness_retry_scheduled",
                    extra={
                        "run_id": item.trace_id,
                        "context": {
                            "eval_run_id": run_id,
                            "experiment_id": experiment_id,
                            "question_id": item.question_id,
                            "stage": first.error_stage,
                            "reason": first.error_reason,
                            "extracted_statements": len(first.statements),
                            "verdicts": len(first.verdicts),
                        },
                    },
                )
                second = _run_attempt(judge, item, attempt_no=2)
                attempts.append(second)

            final = attempts[-1]
            total_item_calls = sum(a.llm_calls for a in attempts)
            outcome = FaithfulnessItemOutcome(
                question_id=item.question_id,
                experiment_item_id=item.experiment_item_id,
                trace_id=item.trace_id,
                task_observation_id=item.task_observation_id,
                status=final.status,
                score=final.score,
                statements=final.statements,
                verdicts=final.verdicts,
                missing_statements=final.missing_statements,
                unexpected_statements=final.unexpected_statements,
                llm_calls=total_item_calls,
                attempts=tuple(attempts),
                retried=len(attempts) > 1,
                final_attempt=final.attempt,
                error_stage=final.error_stage,
                error_reason=final.error_reason,
                error_status=final.error_status,
            )
            if outcome.status == "unscoreable":
                logger.warning(
                    "faithfulness_unscoreable",
                    extra={
                        "run_id": item.trace_id,
                        "context": {
                            "eval_run_id": run_id,
                            "experiment_id": experiment_id,
                            "question_id": item.question_id,
                            "attempt": final.attempt,
                            "reason": outcome.error_reason,
                        },
                    },
                )
            elif outcome.status == "failed":
                logger.error(
                    "faithfulness_item_failed",
                    extra={
                        "run_id": item.trace_id,
                        "context": {
                            "eval_run_id": run_id,
                            "experiment_id": experiment_id,
                            "question_id": item.question_id,
                            "attempts": len(attempts),
                            "stage": outcome.error_stage,
                            "reason": outcome.error_reason,
                            "status": outcome.error_status,
                            "extracted_statements": len(outcome.statements),
                            "verdicts": len(outcome.verdicts),
                            "missing_count": len(outcome.missing_statements),
                            "unexpected_count": len(outcome.unexpected_statements),
                        },
                    },
                )

        try:
            record_faithfulness_item(
                client,
                experiment_id=experiment_id,
                item=item,
                outcome=outcome,
                eval_run_id=run_id,
                eval_label=label,
                item_score_name=item_score_name,
                judge_model=judge.model_name,
                reasoning_effort=judge.reasoning_effort,
                max_tokens=judge_max_tokens,
                ragas_version=ragas_ver,
                evaluated_at=started_at,
            )
            outcome = FaithfulnessItemOutcome(
                question_id=outcome.question_id,
                experiment_item_id=outcome.experiment_item_id,
                trace_id=outcome.trace_id,
                task_observation_id=outcome.task_observation_id,
                status=outcome.status,
                score=outcome.score,
                statements=outcome.statements,
                verdicts=outcome.verdicts,
                missing_statements=outcome.missing_statements,
                unexpected_statements=outcome.unexpected_statements,
                llm_calls=outcome.llm_calls,
                attempts=outcome.attempts,
                retried=outcome.retried,
                final_attempt=outcome.final_attempt,
                error_stage=outcome.error_stage,
                error_reason=outcome.error_reason,
                error_status=outcome.error_status,
                score_recorded=True,
            )
        except EvaluationError as exc:
            item_record_error_count += 1
            record_error_count += 1
            outcome = FaithfulnessItemOutcome(
                question_id=outcome.question_id,
                experiment_item_id=outcome.experiment_item_id,
                trace_id=outcome.trace_id,
                task_observation_id=outcome.task_observation_id,
                status=outcome.status,
                score=outcome.score,
                statements=outcome.statements,
                verdicts=outcome.verdicts,
                missing_statements=outcome.missing_statements,
                unexpected_statements=outcome.unexpected_statements,
                llm_calls=outcome.llm_calls,
                attempts=outcome.attempts,
                retried=outcome.retried,
                final_attempt=outcome.final_attempt,
                error_stage=outcome.error_stage,
                error_reason=outcome.error_reason,
                error_status=outcome.error_status,
                score_recorded=False,
                record_error_stage=exc.stage,
                record_error_reason=exc.reason,
            )
            logger.error(
                "faithfulness_record_failed",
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

        outcomes.append(outcome)
        if on_progress is not None:
            on_progress(index, total_target, outcome)

    # Flush detailed OTLP evaluator observations BEFORE deciding whether to publish
    # the run-level aggregate score so detectable flush errors withhold publication.
    flush_failed = False
    try:
        client.flush()
    except Exception as exc:  # noqa: BLE001
        flush_failed = True
        record_error_count += 1
        logger.error(
            "faithfulness_flush_failed",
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
        o.score for o in outcomes if o.status == "scored" and o.score is not None
    ]
    faithfulness_macro = sum(valid_scores) / len(valid_scores) if valid_scores else None
    initial_valid_count = sum(
        1 for o in outcomes if o.attempts and o.attempts[0].status == "scored"
    )
    initial_failed_count = sum(
        1 for o in outcomes if o.attempts and o.attempts[0].status == "failed"
    )
    retry_eligible_count = sum(
        1 for o in outcomes if o.attempts and is_retryable_attempt(o.attempts[0])
    )
    retried_count = sum(1 for o in outcomes if o.retried)
    retry_succeeded_count = sum(
        1 for o in outcomes if o.retried and o.attempts[-1].status == "scored"
    )
    retry_failed_count = sum(
        1 for o in outcomes if o.retried and o.attempts[-1].status == "failed"
    )
    valid_count = len(valid_scores)
    failed_count = sum(1 for o in outcomes if o.status == "failed")
    unscoreable_count = sum(1 for o in outcomes if o.status == "unscoreable")
    missing_input_count = sum(1 for o in outcomes if o.status == "missing_input")
    total_llm_calls = sum(o.llm_calls for o in outcomes)

    run_score_published = False
    run_score_withheld_reason: str | None = None

    if faithfulness_macro is None:
        run_score_withheld_reason = "no_valid_evaluations"
    elif item_record_error_count > 0:
        run_score_withheld_reason = "item_record_failed"
        logger.warning(
            "faithfulness_run_aggregate_withheld",
            extra={
                "context": {
                    "eval_run_id": run_id,
                    "experiment_id": experiment_id,
                    "reason": run_score_withheld_reason,
                    "item_record_error_count": item_record_error_count,
                }
            },
        )
    elif flush_failed:
        run_score_withheld_reason = "detail_flush_failed"
        logger.warning(
            "faithfulness_run_aggregate_withheld",
            extra={
                "context": {
                    "eval_run_id": run_id,
                    "experiment_id": experiment_id,
                    "reason": run_score_withheld_reason,
                }
            },
        )
    else:
        try:
            record_faithfulness_run_aggregate(
                client,
                experiment_id=experiment_id,
                eval_run_id=run_id,
                eval_label=label,
                run_score_name=run_score_name,
                faithfulness_macro=faithfulness_macro,
                judge_model=judge.model_name,
                reasoning_effort=judge.reasoning_effort,
                max_tokens=judge_max_tokens,
                ragas_version=ragas_ver,
                sdk_version=sdk_ver,
                evaluated_at=started_at,
                target_count=total_target,
                initial_valid_count=initial_valid_count,
                initial_failed_count=initial_failed_count,
                retry_eligible_count=retry_eligible_count,
                retried_count=retried_count,
                retry_succeeded_count=retry_succeeded_count,
                retry_failed_count=retry_failed_count,
                valid_count=valid_count,
                failed_count=failed_count,
                unscoreable_count=unscoreable_count,
                missing_input_count=missing_input_count,
                total_llm_calls=total_llm_calls,
                duration_seconds=duration,
            )
            run_score_published = True
        except EvaluationError as exc:
            record_error_count += 1
            run_score_withheld_reason = "run_score_record_failed"
            logger.error(
                "faithfulness_run_record_failed",
                extra={
                    "context": {
                        "eval_run_id": run_id,
                        "experiment_id": experiment_id,
                        "stage": exc.stage,
                        "reason": exc.reason,
                    }
                },
            )

    summary = FaithfulnessSummary(
        eval_run_id=run_id,
        eval_label=label,
        item_score_name=item_score_name,
        run_score_name=run_score_name,
        experiment_id=snapshot.experiment_id,
        experiment_name=snapshot.experiment_name,
        judge_model=judge.model_name,
        reasoning_effort=judge.reasoning_effort,
        max_tokens=judge_max_tokens,
        ragas_version=ragas_ver,
        langfuse_sdk_version=sdk_ver,
        evaluated_at=started_at,
        duration_seconds=duration,
        total_llm_calls=total_llm_calls,
        target_count=total_target,
        initial_valid_count=initial_valid_count,
        initial_failed_count=initial_failed_count,
        retry_eligible_count=retry_eligible_count,
        retried_count=retried_count,
        retry_succeeded_count=retry_succeeded_count,
        retry_failed_count=retry_failed_count,
        valid_count=valid_count,
        failed_count=failed_count,
        unscoreable_count=unscoreable_count,
        missing_input_count=missing_input_count,
        item_record_error_count=item_record_error_count,
        record_error_count=record_error_count,
        faithfulness_macro=faithfulness_macro,
        run_score_published=run_score_published,
        run_score_withheld_reason=run_score_withheld_reason,
        experiment_url=resolve_experiment_url(client, snapshot.experiment_id),
        outcomes=tuple(outcomes),
    )
    logger.info(
        "faithfulness_evaluation_finished",
        extra={
            "context": {
                "eval_run_id": summary.eval_run_id,
                "experiment_id": summary.experiment_id,
                "judge_model": summary.judge_model,
                "max_tokens": summary.max_tokens,
                "ragas_version": summary.ragas_version,
                "target_count": summary.target_count,
                "initial_valid_count": summary.initial_valid_count,
                "initial_failed_count": summary.initial_failed_count,
                "retry_eligible_count": summary.retry_eligible_count,
                "retried_count": summary.retried_count,
                "retry_succeeded_count": summary.retry_succeeded_count,
                "retry_failed_count": summary.retry_failed_count,
                "valid_count": summary.valid_count,
                "failed_count": summary.failed_count,
                "unscoreable_count": summary.unscoreable_count,
                "missing_input_count": summary.missing_input_count,
                "item_record_error_count": summary.item_record_error_count,
                "record_error_count": summary.record_error_count,
                "run_score_published": summary.run_score_published,
                "run_score_withheld_reason": summary.run_score_withheld_reason,
                "total_llm_calls": summary.total_llm_calls,
                "duration_seconds": round(summary.duration_seconds, 2),
            }
        },
    )
    return summary
