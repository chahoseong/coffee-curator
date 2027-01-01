"""Evaluation experiment runner reusing Recommendation and Langfuse Experiments."""

import logging
from collections.abc import Callable
from typing import Any

from langfuse import Evaluation, Langfuse
from langfuse.experiment import ExperimentItem, ExperimentItemResult

from ..recommendation import service as recommendation_service
from ..recommendation.adapters.langfuse import (
    TracingEmbedder,
    TracingGenerator,
    TracingRetriever,
)
from ..recommendation.models import RecommendationError, RetrievedBean
from ..recommendation.ports import AnswerGenerator, BeanRetriever, QueryEmbedder
from .adapters.langfuse import (
    fetch_active_dataset_items,
    langfuse_sdk_version,
    sync_dataset,
)
from .dataset import validate_snapshot_match
from .metrics import (
    MetricNames,
    aggregate_scores,
    context_precision,
    context_recall,
    metric_names,
    ragas_version,
    retrieval_success,
)
from .models import (
    EvalDataset,
    EvaluationError,
    EvaluationSummary,
    ItemOutcome,
    ItemOutcomeStatus,
    RetrievalScores,
)

logger = logging.getLogger(__name__)

DEFAULT_EXPERIMENT_NAME = "naive-rag-retrieval"

type ProgressCallback = Callable[[int, int, ItemOutcome], None]


def _product_id(bean: RetrievedBean) -> str:
    return f"{bean.product_no}:{bean.code}"


class _CapturingRetriever:
    """Decorator capturing retrieved candidates so retrieval is still scored if generation fails."""

    def __init__(self, inner: BeanRetriever) -> None:
        self._inner = inner
        self.captured: list[RetrievedBean] | None = None

    def search(self, vector: list[float], *, limit: int) -> list[RetrievedBean]:
        beans = self._inner.search(vector, limit=limit)
        self.captured = list(beans)
        return beans


def _item_question_id(item: Any) -> str:
    input_data = (
        item.get("input") if isinstance(item, dict) else getattr(item, "input", None)
    )
    if isinstance(input_data, dict):
        qid = input_data.get("question_id")
        if isinstance(qid, str):
            return qid
    metadata = (
        item.get("metadata")
        if isinstance(item, dict)
        else getattr(item, "metadata", None)
    )
    if isinstance(metadata, dict):
        qid = metadata.get("question_id")
        if isinstance(qid, str):
            return qid
    item_id = item.get("id") if isinstance(item, dict) else getattr(item, "id", None)
    return str(item_id or "unknown")


def _extract_query(item: Any) -> str:
    input_data = (
        item.get("input") if isinstance(item, dict) else getattr(item, "input", None)
    )
    if isinstance(input_data, dict):
        query = input_data.get("query")
        if isinstance(query, str):
            return query
    raise EvaluationError("run_item", "missing_item_query", kind="data")


def _extract_reference_ids(expected_output: Any) -> list[str]:
    if isinstance(expected_output, dict):
        ids = expected_output.get("reference_context_ids")
        if isinstance(ids, list):
            return [str(entry) for entry in ids]
    return []


def _extract_comparison_ids(metadata: Any) -> list[str]:
    if isinstance(metadata, dict):
        ids = metadata.get("comparison_product_ids")
        if isinstance(ids, list):
            return [str(entry) for entry in ids]
    return []


def _extract_retrieved_ids(output: Any) -> list[str]:
    if isinstance(output, dict):
        ids = output.get("retrieved_product_ids")
        if isinstance(ids, list):
            return [str(entry) for entry in ids]
    raise ValueError("missing retrieved_product_ids in task output")


def _candidate_summary(rank: int, bean: RetrievedBean) -> dict[str, object]:
    return {
        "rank": rank,
        "product_id": _product_id(bean),
        "name": bean.display_name,
        "distance": bean.distance,
        "page_url": bean.page_url,
        "snapshot_id": bean.snapshot_id,
    }


def run_evaluation(
    dataset: EvalDataset,
    *,
    client: Langfuse,
    embedder: QueryEmbedder,
    retriever: BeanRetriever,
    generator: AnswerGenerator,
    indexed_snapshots: set[str],
    embedding_model: str,
    chat_model: str,
    version: str,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    run_name: str | None = None,
    description: str | None = None,
    top_k: int = recommendation_service.DEFAULT_TOP_K,
    max_concurrency: int = 1,
    limit: int | None = None,
    on_progress: ProgressCallback | None = None,
) -> EvaluationSummary:
    """Validate snapshot, sync dataset, run a Langfuse Experiment, and return summary."""
    if top_k < 1:
        raise EvaluationError("configure", "invalid_top_k", kind="input")
    if max_concurrency < 1:
        raise EvaluationError("configure", "invalid_max_concurrency", kind="input")
    if limit is not None and limit < 1:
        raise EvaluationError("configure", "invalid_limit", kind="input")

    validate_snapshot_match(dataset, indexed_snapshots)
    sync_dataset(client, dataset)

    remote_items, dataset_version_ts = fetch_active_dataset_items(client, dataset)
    selected_items = remote_items[:limit] if limit is not None else remote_items
    if not selected_items:
        raise EvaluationError("load_langfuse_dataset", "no_active_items", kind="data")

    names = metric_names(top_k)
    ragas_ver = ragas_version()
    sdk_ver = langfuse_sdk_version()

    local_by_id = {item.id: item for item in dataset.active_items}
    task_records: dict[str, dict[str, Any]] = {}
    metric_errors_by_q: dict[str, dict[str, str]] = {}
    completed_count = 0
    total_target = len(selected_items)

    def task(*, item: ExperimentItem, **kwargs: Any) -> dict[str, Any]:
        del kwargs
        nonlocal completed_count
        question_id = _item_question_id(item)
        query = _extract_query(item)
        local_item = local_by_id.get(question_id)
        trace_id = client.get_current_trace_id()

        traced_embedder = TracingEmbedder(embedder, client, model=embedding_model)
        traced_retriever = TracingRetriever(retriever, client)
        capturing_retriever = _CapturingRetriever(traced_retriever)
        traced_generator = TracingGenerator(generator, client, model=chat_model)

        try:
            result = recommendation_service.recommend(
                query,
                traced_embedder,
                capturing_retriever,
                traced_generator,
                top_k=top_k,
            )
            candidates = list(result.candidates)
            retrieved_ids = [_product_id(bean) for bean in candidates]
            output: dict[str, Any] = {
                "question_id": question_id,
                "status": "ok",
                "answer": result.answer,
                "retrieved_product_ids": retrieved_ids,
                "retrieved_candidates": [
                    _candidate_summary(rank, bean)
                    for rank, bean in enumerate(candidates, start=1)
                ],
            }
            task_records[question_id] = {
                "status": "ok",
                "query": query,
                "retrieved_ids": tuple(retrieved_ids),
                "answer": result.answer,
                "trace_id": trace_id,
            }
            completed_count += 1
            if on_progress is not None and local_item is not None:
                on_progress(
                    completed_count,
                    total_target,
                    ItemOutcome(
                        question_id=question_id,
                        query=query,
                        status="ok",
                        retrieved_product_ids=tuple(retrieved_ids),
                        reference_context_ids=local_item.reference_context_ids,
                        comparison_product_ids=local_item.comparison_product_ids,
                        answer=result.answer,
                        trace_id=trace_id,
                    ),
                )
            return output
        except RecommendationError as exc:
            captured = capturing_retriever.captured
            if captured is not None and exc.stage == "generate":
                retrieved_ids = [_product_id(bean) for bean in captured]
                logger.warning(
                    "evaluation_generation_failed",
                    extra={
                        "run_id": trace_id,
                        "context": {
                            "question_id": question_id,
                            "stage": exc.stage,
                            "kind": exc.kind,
                            "reason": exc.reason,
                            "status": exc.status,
                            "retrieved": len(retrieved_ids),
                        },
                    },
                )
                task_records[question_id] = {
                    "status": "generation_failed",
                    "query": query,
                    "retrieved_ids": tuple(retrieved_ids),
                    "answer": None,
                    "trace_id": trace_id,
                    "error_stage": exc.stage,
                    "error_kind": exc.kind,
                    "error_reason": exc.reason,
                    "error_status": exc.status,
                }
                completed_count += 1
                if on_progress is not None and local_item is not None:
                    on_progress(
                        completed_count,
                        total_target,
                        ItemOutcome(
                            question_id=question_id,
                            query=query,
                            status="generation_failed",
                            retrieved_product_ids=tuple(retrieved_ids),
                            reference_context_ids=local_item.reference_context_ids,
                            comparison_product_ids=local_item.comparison_product_ids,
                            trace_id=trace_id,
                            error_stage=exc.stage,
                            error_kind=exc.kind,
                            error_reason=exc.reason,
                            error_status=exc.status,
                        ),
                    )
                return {
                    "question_id": question_id,
                    "status": "generation_failed",
                    "answer": None,
                    "retrieved_product_ids": retrieved_ids,
                    "retrieved_candidates": [
                        _candidate_summary(rank, bean)
                        for rank, bean in enumerate(captured, start=1)
                    ],
                    "generation_error": {
                        "stage": exc.stage,
                        "kind": exc.kind,
                        "reason": exc.reason,
                        "status": exc.status,
                    },
                }

            logger.error(
                "evaluation_item_failed",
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
                "status": "retrieval_failed",
                "query": query,
                "retrieved_ids": (),
                "answer": None,
                "trace_id": trace_id,
                "error_stage": exc.stage,
                "error_kind": exc.kind,
                "error_reason": exc.reason,
                "error_status": exc.status,
            }
            completed_count += 1
            if on_progress is not None and local_item is not None:
                on_progress(
                    completed_count,
                    total_target,
                    ItemOutcome(
                        question_id=question_id,
                        query=query,
                        status="retrieval_failed",
                        retrieved_product_ids=(),
                        reference_context_ids=local_item.reference_context_ids,
                        comparison_product_ids=local_item.comparison_product_ids,
                        trace_id=trace_id,
                        error_stage=exc.stage,
                        error_kind=exc.kind,
                        error_reason=exc.reason,
                        error_status=exc.status,
                    ),
                )
            raise
        except Exception as exc:
            logger.error(
                "evaluation_item_failed",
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
                "status": "retrieval_failed",
                "query": query,
                "retrieved_ids": (),
                "answer": None,
                "trace_id": trace_id,
                "error_stage": "internal",
                "error_kind": "internal",
                "error_reason": type(exc).__name__,
                "error_status": None,
            }
            completed_count += 1
            if on_progress is not None and local_item is not None:
                on_progress(
                    completed_count,
                    total_target,
                    ItemOutcome(
                        question_id=question_id,
                        query=query,
                        status="retrieval_failed",
                        retrieved_product_ids=(),
                        reference_context_ids=local_item.reference_context_ids,
                        comparison_product_ids=local_item.comparison_product_ids,
                        trace_id=trace_id,
                        error_stage="internal",
                        error_kind="internal",
                        error_reason=type(exc).__name__,
                    ),
                )
            raise

    def _record_metric_error(input_data: Any, metric_name: str, exc: Exception) -> None:
        question_id = (
            str(input_data.get("question_id", "unknown"))
            if isinstance(input_data, dict)
            else "unknown"
        )
        metric_errors_by_q.setdefault(question_id, {})[metric_name] = type(exc).__name__
        logger.warning(
            "evaluation_metric_failed",
            extra={
                "context": {
                    "question_id": question_id,
                    "metric": metric_name,
                    "reason": type(exc).__name__,
                }
            },
        )

    def eval_retrieval_success(
        *,
        input: Any,
        output: Any,
        expected_output: Any = None,
        metadata: Any = None,
        **kwargs: Any,
    ) -> Evaluation:
        del kwargs
        try:
            retrieved_ids = _extract_retrieved_ids(output)
            reference_ids = _extract_reference_ids(expected_output)
            comparison_ids = _extract_comparison_ids(metadata)
            score = retrieval_success(retrieved_ids, reference_ids, comparison_ids)
            mode = "comparison" if comparison_ids else "general"
            return Evaluation(
                name=names.success,
                value=score,
                comment=(
                    f"{mode} query: top_k={top_k}, retrieved={len(retrieved_ids)}, "
                    f"references={len(reference_ids)}"
                ),
            )
        except Exception as exc:
            _record_metric_error(input, names.success, exc)
            raise

    async def eval_context_precision(
        *,
        input: Any,
        output: Any,
        expected_output: Any = None,
        **kwargs: Any,
    ) -> Evaluation:
        del kwargs
        try:
            retrieved_ids = _extract_retrieved_ids(output)
            reference_ids = _extract_reference_ids(expected_output)
            score = await context_precision(retrieved_ids, reference_ids)
            return Evaluation(
                name=names.precision,
                value=score,
                comment=(
                    f"ragas IDBasedContextPrecision "
                    f"(top_k={top_k}, retrieved={len(retrieved_ids)})"
                ),
            )
        except Exception as exc:
            _record_metric_error(input, names.precision, exc)
            raise

    async def eval_context_recall(
        *,
        input: Any,
        output: Any,
        expected_output: Any = None,
        **kwargs: Any,
    ) -> Evaluation:
        del kwargs
        try:
            retrieved_ids = _extract_retrieved_ids(output)
            reference_ids = _extract_reference_ids(expected_output)
            score = await context_recall(retrieved_ids, reference_ids)
            return Evaluation(
                name=names.recall,
                value=score,
                comment=(
                    f"ragas IDBasedContextRecall "
                    f"(top_k={top_k}, references={len(reference_ids)})"
                ),
            )
        except Exception as exc:
            _record_metric_error(input, names.recall, exc)
            raise

    def eval_run_aggregates(
        *, item_results: list[ExperimentItemResult], **kwargs: Any
    ) -> list[Evaluation]:
        del kwargs
        outcomes_for_run = _build_outcomes(
            selected_items,
            local_by_id,
            task_records,
            item_results,
            metric_errors_by_q,
            names=names,
        )
        agg = aggregate_scores(outcomes_for_run)
        succeeded = sum(1 for o in outcomes_for_run if o.status == "ok")
        gen_failed = sum(1 for o in outcomes_for_run if o.status == "generation_failed")
        ret_failed = sum(1 for o in outcomes_for_run if o.status == "retrieval_failed")
        common_meta: dict[str, Any] = {
            "top_k": top_k,
            "target_count": len(selected_items),
            "succeeded_count": succeeded,
            "generation_failed_count": gen_failed,
            "retrieval_failed_count": ret_failed,
            "deferred_count": len(dataset.deferred_items),
        }
        results: list[Evaluation] = []
        if agg.retrieval_success_rate is not None:
            results.append(
                Evaluation(
                    name=names.success_rate,
                    value=agg.retrieval_success_rate,
                    comment=f"valid={agg.success_valid_count}/{len(selected_items)}",
                    metadata={**common_meta, "valid_count": agg.success_valid_count},
                )
            )
        if agg.precision_macro is not None:
            results.append(
                Evaluation(
                    name=names.precision_macro,
                    value=agg.precision_macro,
                    comment=f"macro avg, valid={agg.precision_valid_count}/{len(selected_items)}",
                    metadata={**common_meta, "valid_count": agg.precision_valid_count},
                )
            )
        if agg.recall_macro is not None:
            results.append(
                Evaluation(
                    name=names.recall_macro,
                    value=agg.recall_macro,
                    comment=f"macro avg, valid={agg.recall_valid_count}/{len(selected_items)}",
                    metadata={**common_meta, "valid_count": agg.recall_valid_count},
                )
            )
        return results

    experiment_metadata: dict[str, str] = {
        "git_commit": version,
        "dataset_name": dataset.langfuse_name,
        "dataset_version": dataset.version,
        "dataset_sha256": dataset.content_sha256,
        "snapshot_id": dataset.snapshot_id,
        "search_method": "cosine_vector",
        "top_k": str(top_k),
        "embedding_model": embedding_model,
        "chat_model": chat_model,
        "ragas_version": ragas_ver,
        "langfuse_sdk_version": sdk_ver,
        "total_items": str(len(dataset.items)),
        "target_items": str(len(selected_items)),
        "deferred_items": str(len(dataset.deferred_items)),
    }

    try:
        exp_result = client.run_experiment(
            name=experiment_name,
            run_name=run_name,
            description=description
            or f"Naive RAG retrieval evaluation on {dataset.langfuse_name} (top_k={top_k})",
            data=selected_items,
            task=task,
            evaluators=[
                eval_retrieval_success,
                eval_context_precision,
                eval_context_recall,
            ],
            run_evaluators=[eval_run_aggregates],
            max_concurrency=max_concurrency,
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

    outcomes = _build_outcomes(
        selected_items,
        local_by_id,
        task_records,
        exp_result.item_results,
        metric_errors_by_q,
        names=names,
    )
    agg = aggregate_scores(outcomes)
    succeeded_count = sum(1 for o in outcomes if o.status == "ok")
    generation_failed_count = sum(
        1 for o in outcomes if o.status == "generation_failed"
    )
    retrieval_failed_count = sum(1 for o in outcomes if o.status == "retrieval_failed")
    metric_error_count = sum(
        len(o.scores.metric_errors) for o in outcomes if o.scores is not None
    )

    summary = EvaluationSummary(
        experiment_name=exp_result.name,
        run_name=exp_result.run_name,
        experiment_id=exp_result.experiment_id,
        experiment_url=exp_result.experiment_url,
        dataset_name=dataset.langfuse_name,
        dataset_version=dataset.version,
        dataset_sha256=dataset.content_sha256,
        snapshot_id=dataset.snapshot_id,
        git_commit=version,
        top_k=top_k,
        embedding_model=embedding_model,
        chat_model=chat_model,
        ragas_version=ragas_ver,
        langfuse_sdk_version=sdk_ver,
        total_items=len(dataset.items),
        deferred_count=len(dataset.deferred_items),
        target_count=len(selected_items),
        succeeded_count=succeeded_count,
        generation_failed_count=generation_failed_count,
        retrieval_failed_count=retrieval_failed_count,
        metric_error_count=metric_error_count,
        aggregates=agg,
        outcomes=tuple(outcomes),
    )
    logger.info(
        "evaluation_finished",
        extra={
            "context": {
                "experiment_id": summary.experiment_id,
                "run_name": summary.run_name,
                "top_k": summary.top_k,
                "target_count": summary.target_count,
                "succeeded": summary.succeeded_count,
                "generation_failed": summary.generation_failed_count,
                "retrieval_failed": summary.retrieval_failed_count,
                "metric_errors": summary.metric_error_count,
                names.success_rate: agg.retrieval_success_rate,
                names.precision_macro: agg.precision_macro,
                names.recall_macro: agg.recall_macro,
            }
        },
    )
    return summary


def _build_outcomes(
    selected_items: list[Any],
    local_by_id: dict[str, Any],
    task_records: dict[str, dict[str, Any]],
    item_results: list[ExperimentItemResult],
    metric_errors_by_q: dict[str, dict[str, str]],
    *,
    names: MetricNames,
) -> list[ItemOutcome]:
    evals_by_q: dict[str, tuple[str | None, dict[str, float]]] = {}
    for res in item_results:
        qid = _item_question_id(res.item)
        score_map: dict[str, float] = {}
        for ev in res.evaluations:
            if isinstance(ev.value, (int, float)) and not isinstance(ev.value, bool):
                score_map[ev.name] = float(ev.value)
        evals_by_q[qid] = (res.trace_id, score_map)

    outcomes: list[ItemOutcome] = []
    for remote_item in selected_items:
        qid = _item_question_id(remote_item)
        local_item = local_by_id[qid]
        record = task_records.get(qid)
        if record is None:
            outcomes.append(
                ItemOutcome(
                    question_id=qid,
                    query=local_item.query,
                    status="retrieval_failed",
                    retrieved_product_ids=(),
                    reference_context_ids=local_item.reference_context_ids,
                    comparison_product_ids=local_item.comparison_product_ids,
                    error_stage="run_item",
                    error_kind="internal",
                    error_reason="missing_task_record",
                )
            )
            continue

        status: ItemOutcomeStatus = record["status"]
        trace_id: str | None = record.get("trace_id")
        scores: RetrievalScores | None = None
        if status != "retrieval_failed":
            eval_trace_id, score_map = evals_by_q.get(qid, (trace_id, {}))
            trace_id = eval_trace_id or trace_id
            scores = RetrievalScores(
                success=score_map.get(names.success),
                precision=score_map.get(names.precision),
                recall=score_map.get(names.recall),
                metric_errors=dict(metric_errors_by_q.get(qid, {})),
            )

        outcomes.append(
            ItemOutcome(
                question_id=qid,
                query=record["query"],
                status=status,
                retrieved_product_ids=record["retrieved_ids"],
                reference_context_ids=local_item.reference_context_ids,
                comparison_product_ids=local_item.comparison_product_ids,
                answer=record.get("answer"),
                trace_id=trace_id,
                scores=scores,
                error_stage=record.get("error_stage"),
                error_kind=record.get("error_kind"),
                error_reason=record.get("error_reason"),
                error_status=record.get("error_status"),
            )
        )
    return outcomes
