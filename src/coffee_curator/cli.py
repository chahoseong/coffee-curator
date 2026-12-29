"""Local CLI entrypoint for Coffee Curator ingestion and recommendation."""

import argparse
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from .ingestion import collect, index, transform
from .ingestion.adapters import snapshots
from .ingestion.adapters.openai_service_hub import (
    OpenAIServiceHub as IngestionHub,
)
from .ingestion.adapters.snapshots import Failure, Inspection
from .ingestion.adapters.weaviate import WeaviateIndex
from .ingestion.ports import IndexFailure
from .log_context import bind_run_id, current_run_id
from .recommendation import service as recommendation_service
from .recommendation.adapters.langfuse import LangfuseTracer
from .recommendation.adapters.openai_service_hub import (
    OpenAIServiceHub as RecommendationHub,
)
from .recommendation.adapters.weaviate import WeaviateRetriever
from .recommendation.models import RecommendationError


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return json.dumps(
            {
                "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
                "level": record.levelname,
                "module": record.name,
                "event": record.getMessage(),
                "run_id": getattr(record, "run_id", None) or current_run_id(),
                "context": getattr(record, "context", {}),
            },
            ensure_ascii=False,
        )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="coffee-curator",
        description="Coffee Curator CLI for ingestion and coffee bean recommendation.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    collect_parser = commands.add_parser(
        "collect", help="Collect a new raw snapshot from Unspecialty."
    )
    collect_parser.add_argument(
        "--log-level", choices=("INFO", "DEBUG"), default="INFO"
    )

    snapshot_parser = commands.add_parser(
        "snapshot", help="Inspect locally stored snapshots."
    )
    snapshot_commands = snapshot_parser.add_subparsers(
        dest="snapshot_command", required=True
    )
    inspect_parser = snapshot_commands.add_parser(
        "inspect", help="Show the status of a local snapshot."
    )
    inspect_parser.add_argument("id", help="Snapshot ID printed by collect.")

    transform_parser = commands.add_parser(
        "transform",
        help="Normalize a complete local snapshot and replace PostgreSQL products.",
    )
    transform_parser.add_argument("id", help="Snapshot ID printed by collect.")
    transform_parser.add_argument(
        "--log-level", choices=("INFO", "DEBUG"), default="INFO"
    )

    index_parser = commands.add_parser(
        "index",
        help="Rebuild the Weaviate search index from PostgreSQL.",
    )
    index_parser.add_argument("--log-level", choices=("INFO", "DEBUG"), default="INFO")

    ask_parser = commands.add_parser(
        "ask",
        help="Ask for coffee bean recommendations in natural language.",
    )
    ask_parser.add_argument(
        "query", help="Natural language question about coffee preference or drink."
    )
    ask_parser.add_argument(
        "--log-level", choices=("WARNING", "INFO", "DEBUG"), default="WARNING"
    )

    dataset_parser = commands.add_parser(
        "dataset", help="Manage evaluation datasets in Langfuse."
    )
    dataset_commands = dataset_parser.add_subparsers(
        dest="dataset_command", required=True
    )
    sync_parser = dataset_commands.add_parser(
        "sync",
        help="Register or update a local JSON evaluation dataset in Langfuse.",
    )
    sync_parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=Path("evals/datasets/coffee-recommendation-v1.json"),
        help="Evaluation dataset JSON file path.",
    )
    sync_parser.add_argument(
        "--log-level", choices=("WARNING", "INFO", "DEBUG"), default="WARNING"
    )

    eval_parser = commands.add_parser(
        "evaluate",
        help="Run a retrieval evaluation experiment against the indexed beans.",
    )
    eval_parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("evals/datasets/coffee-recommendation-v1.json"),
        help="Evaluation dataset JSON file path.",
    )
    eval_parser.add_argument(
        "--name",
        default="naive-rag-retrieval",
        help="Experiment name shown in Langfuse.",
    )
    eval_parser.add_argument(
        "--run-name",
        default=None,
        help="Optional exact experiment run name in Langfuse.",
    )
    eval_parser.add_argument(
        "--description",
        default=None,
        help="Optional description for the experiment run.",
    )
    eval_parser.add_argument(
        "--top-k",
        type=int,
        default=recommendation_service.DEFAULT_TOP_K,
        help="Number of top candidates to retrieve per query (default: 5).",
    )
    eval_parser.add_argument(
        "--max-concurrency",
        type=int,
        default=1,
        help="Maximum concurrent question evaluations (default: 1).",
    )
    eval_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on active items to evaluate.",
    )
    eval_parser.add_argument(
        "--log-level", choices=("WARNING", "INFO", "DEBUG"), default="WARNING"
    )

    eval_answers_parser = commands.add_parser(
        "evaluate-answers",
        help="Evaluate answer faithfulness (Ragas) on an existing Langfuse experiment.",
    )
    eval_answers_parser.add_argument(
        "--experiment-id",
        required=True,
        help="Langfuse Experiment ID to evaluate (reuses existing traces and answers).",
    )
    eval_answers_parser.add_argument(
        "--judge-model",
        default=None,
        help="Judge LLM model ID on Open AI Service Hub (default: HUB_JUDGE_MODEL or solar-open-100b).",
    )
    eval_answers_parser.add_argument(
        "--reasoning-effort",
        choices=("low", "medium", "high", "none"),
        default="low",
        help="Reasoning effort passed to the judge model (default: low).",
    )
    eval_answers_parser.add_argument(
        "--max-tokens",
        type=int,
        default=8192,
        help="Maximum completion tokens per judge LLM call (default: 8192).",
    )
    eval_answers_parser.add_argument(
        "--request-delay",
        type=float,
        default=0.5,
        help="Minimum delay in seconds between consecutive judge LLM calls (default: 0.5).",
    )
    eval_answers_parser.add_argument(
        "--eval-label",
        default=None,
        help="Optional score suffix label (default: unique eval_run_id to keep re-evaluations isolated).",
    )
    eval_answers_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on experiment items to evaluate.",
    )
    eval_answers_parser.add_argument(
        "--log-level", choices=("WARNING", "INFO", "DEBUG"), default="WARNING"
    )

    for cmd in (collect_parser, inspect_parser, transform_parser):
        cmd.add_argument(
            "--snapshot-root",
            type=Path,
            default=snapshots.DEFAULT_ROOT,
            help=f"Snapshot directory (default: {snapshots.DEFAULT_ROOT.as_posix()}).",
        )
    return parser


def _failure_text(failure: Failure) -> str:
    text = f"{failure.kind}/{failure.code}"
    if failure.http_status is not None:
        text += f" HTTP {failure.http_status}"
    return text


def _show_snapshot(root: Path, snapshot_id: str, result: Inspection) -> int:
    if result.problem != "invalid_snapshot_id":
        print(f"Snapshot ID: {snapshot_id}")
        print(f"Directory: {root / snapshot_id}")
    print(f"Status: {result.status}")
    print(
        f"Ready for further processing: {'yes' if result.status == 'complete' else 'no'}"
    )
    if result.problem:
        print(f"Problem: {result.problem}", file=sys.stderr)
    if result.status in ("complete", "incomplete"):
        succeeded = sum(outcome.resource is not None for outcome in result.categories)
        failed = len(result.categories) - succeeded
        print(
            f"Categories: {succeeded} saved, {failed} failed, "
            f"{len(result.catalog_issues)} invalid reference(s)"
        )
        for outcome in result.categories:
            if outcome.resource is not None:
                print(f"  SAVED {outcome.slug} ({outcome.product_count} products)")
            elif outcome.failure is not None:
                print(f"  FAILED {outcome.slug}: {_failure_text(outcome.failure)}")
        for issue in result.catalog_issues:
            print(f"  FAILED {issue.location}: data/{issue.code}")
        for warning in result.warnings:
            print(
                f"  WARNING {warning.category}: catalog count {warning.expected}, "
                f"detail count {warning.received}"
            )
    if result.status == "complete":
        return 0
    if result.status in ("incomplete", "unfinished"):
        return 3
    return 2 if result.problem == "invalid_snapshot_id" else 1


def _run_transform(root: Path, snapshot_id: str) -> int:
    result = transform.run(snapshot_id, root)
    logger = logging.getLogger(transform.__name__)
    print(f"Run ID: {result.run_id}")
    print(
        f"Total: {result.total}, excluded: {result.excluded}, "
        f"transformed: {result.transformed}, failures: {len(result.failures)}"
    )
    print(f"Database replaced: {'yes' if result.replaced else 'no'}")
    if not result.failures:
        logger.info(
            "transform_finished",
            extra={
                "run_id": result.run_id,
                "context": {
                    "snapshot_id": snapshot_id,
                    "transformed": result.transformed,
                },
            },
        )
        return 0

    report = transform.write_errors(result)
    logger.error(
        "transform_failed",
        extra={
            "run_id": result.run_id,
            "context": {
                "snapshot_id": snapshot_id,
                "failures": len(result.failures),
                "report": str(report),
            },
        },
    )
    print(f"Diagnostics: {report}")
    return 2 if result.failures[0].kind == "input" else 1


def _run_index() -> int:
    try:
        with IngestionHub.from_environment() as embedder:
            store = WeaviateIndex.from_environment()
            result = index.run(embedder, store)
    except IndexFailure as error:
        result = index.IndexResult(failure=error)

    logger = logging.getLogger(index.__name__)
    print(f"Run ID: {result.run_id}")
    print(
        f"Products: {result.total}, documents: {result.prepared}, "
        f"embeddings: {result.embedded}, batches: {result.embed_requests}"
    )
    print(f"Index: {result.replacement}")
    if result.failure is None:
        logger.info(
            "index_finished",
            extra={
                "run_id": result.run_id,
                "context": {
                    "snapshot_id": result.snapshot_id,
                    "embedded": result.embedded,
                    "embed_requests": result.embed_requests,
                    "replacement": result.replacement,
                },
            },
        )
        return 0

    report = index.write_error(result)
    logger.error(
        "index_failed",
        extra={
            "run_id": result.run_id,
            "context": {
                "stage": result.failure.stage,
                "reason": result.failure.reason,
                "replacement": result.replacement,
                "report": str(report),
            },
        },
    )
    print(
        f"Index failed at {result.failure.stage}: {result.failure.reason}",
        file=sys.stderr,
    )
    print(f"Diagnostics: {report}")
    if result.failure.kind == "interrupted":
        return 130
    return 2 if result.failure.kind == "input" else 1


def _run_ask(query: str) -> int:
    logger = logging.getLogger(recommendation_service.__name__)
    fallback_run_id = uuid4().hex
    trace_id: str | None = None
    with bind_run_id(fallback_run_id):
        try:
            if not query.strip():
                raise RecommendationError("input", "empty_query", kind="input")
            with RecommendationHub.from_environment() as hub:
                retriever = WeaviateRetriever.from_environment()
                with LangfuseTracer.from_environment(
                    embedding_model=hub.embedding_model,
                    chat_model=hub.chat_model,
                ) as tracer:
                    try:
                        result = tracer.recommend(
                            query,
                            embedder=hub,
                            retriever=retriever,
                            generator=hub,
                        )
                    finally:
                        trace_id = tracer.trace_id
        except RecommendationError as error:
            logger.error(
                "recommendation_failed",
                extra={
                    "run_id": trace_id or fallback_run_id,
                    "context": {
                        "stage": error.stage,
                        "kind": error.kind,
                        "reason": error.reason,
                        "status": error.status,
                    },
                },
            )
            print(f"Ask failed at {error.stage}: {error.reason}", file=sys.stderr)
            return 2 if error.kind == "input" else 1

    print(result.answer)
    return 0


def _format_score(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.4f}"


def _run_dataset_sync(path: Path) -> int:
    from .evaluation.adapters.langfuse import (
        connect_langfuse,
        safe_shutdown,
        sync_dataset,
    )
    from .evaluation.dataset import load_dataset
    from .evaluation.models import EvaluationError

    logger = logging.getLogger("coffee_curator.evaluation")
    with bind_run_id(uuid4().hex):
        try:
            dataset = load_dataset(path)
            client, _ = connect_langfuse()
            try:
                summary = sync_dataset(client, dataset)
            finally:
                safe_shutdown(client)
        except EvaluationError as error:
            logger.error(
                "dataset_sync_failed",
                extra={
                    "context": {
                        "stage": error.stage,
                        "kind": error.kind,
                        "reason": error.reason,
                        "detail": error.detail,
                    }
                },
            )
            detail = f" ({error.detail})" if error.detail else ""
            print(
                f"Dataset sync failed at {error.stage}: {error.reason}{detail}",
                file=sys.stderr,
            )
            return 2 if error.kind == "input" else 1

    print(f"Dataset: {summary.dataset_name} (version: {summary.dataset_version})")
    print(f"Snapshot ID: {summary.snapshot_id}")
    print(f"SHA-256: {summary.content_sha256[:12]}")
    print(
        f"Items: {summary.total_items} total "
        f"({summary.active_items} active, {summary.deferred_items} deferred)"
    )
    print(f"Active reference links: {summary.active_reference_count}")
    return 0


def _run_evaluate(args: argparse.Namespace) -> int:
    from .evaluation.adapters.langfuse import connect_langfuse, safe_shutdown
    from .evaluation.dataset import load_dataset, validate_snapshot_match
    from .evaluation.models import EvaluationError, ItemOutcome
    from .evaluation.runner import run_evaluation

    logger = logging.getLogger("coffee_curator.evaluation")

    def _print_progress(done: int, total: int, outcome: ItemOutcome) -> None:
        if outcome.status == "ok":
            print(
                f"[{done}/{total}] {outcome.question_id}: ok "
                f"(retrieved={len(outcome.retrieved_product_ids)})",
                flush=True,
            )
        elif outcome.status == "generation_failed":
            print(
                f"[{done}/{total}] {outcome.question_id}: generation_failed "
                f"(reason={outcome.error_reason}, retrieved={len(outcome.retrieved_product_ids)})",
                flush=True,
            )
        else:
            print(
                f"[{done}/{total}] {outcome.question_id}: failed "
                f"(stage={outcome.error_stage}, reason={outcome.error_reason})",
                flush=True,
            )

    with bind_run_id(uuid4().hex):
        try:
            dataset = load_dataset(args.dataset)
            retriever = WeaviateRetriever.from_environment()
            indexed_snapshots = retriever.indexed_snapshot_ids()
            validate_snapshot_match(dataset, indexed_snapshots)

            with RecommendationHub.from_environment() as hub:
                client, app_version = connect_langfuse()
                try:
                    summary = run_evaluation(
                        dataset,
                        client=client,
                        embedder=hub,
                        retriever=retriever,
                        generator=hub,
                        indexed_snapshots=indexed_snapshots,
                        embedding_model=hub.embedding_model,
                        chat_model=hub.chat_model,
                        version=app_version,
                        experiment_name=args.name,
                        run_name=args.run_name,
                        description=args.description,
                        top_k=args.top_k,
                        max_concurrency=args.max_concurrency,
                        limit=args.limit,
                        on_progress=_print_progress,
                    )
                finally:
                    safe_shutdown(client)
        except (EvaluationError, RecommendationError) as error:
            detail = getattr(error, "detail", None)
            logger.error(
                "evaluation_aborted",
                extra={
                    "context": {
                        "stage": error.stage,
                        "kind": error.kind,
                        "reason": error.reason,
                        "detail": detail,
                    }
                },
            )
            suffix = f" ({detail})" if detail else ""
            print(
                f"Evaluate failed at {error.stage}: {error.reason}{suffix}",
                file=sys.stderr,
            )
            return 2 if error.kind == "input" else 1

    agg = summary.aggregates
    print()
    print(f"Experiment: {summary.experiment_name} ({summary.run_name})")
    if summary.experiment_id:
        print(f"Experiment ID: {summary.experiment_id}")
    print(
        f"Dataset: {summary.dataset_name} "
        f"(version: {summary.dataset_version}, snapshot: {summary.snapshot_id})"
    )
    print(
        f"Config: top_k={summary.top_k}, embed={summary.embedding_model}, "
        f"chat={summary.chat_model}, commit={summary.git_commit}, "
        f"ragas={summary.ragas_version}"
    )
    print(
        f"Items: target={summary.target_count}, ok={summary.succeeded_count}, "
        f"generation_failed={summary.generation_failed_count}, "
        f"retrieval_failed={summary.retrieval_failed_count}, "
        f"deferred={summary.deferred_count}"
    )
    print("Scores:")
    k = summary.top_k
    score_rows = (
        (
            f"Retrieval Success Rate@{k}:",
            agg.retrieval_success_rate,
            agg.success_valid_count,
        ),
        (f"Precision@{k} (Macro):", agg.precision_macro, agg.precision_valid_count),
        (f"Recall@{k} (Macro):", agg.recall_macro, agg.recall_valid_count),
    )
    label_width = max(len(label) for label, _, _ in score_rows)
    for label, score, valid in score_rows:
        print(
            f"  {label:<{label_width}} {_format_score(score)} "
            f"(valid={valid}/{summary.target_count})"
        )
    if summary.experiment_url:
        print(f"Langfuse URL: {summary.experiment_url}")

    failures = [
        o
        for o in summary.outcomes
        if o.status != "ok" or (o.scores is not None and bool(o.scores.metric_errors))
    ]
    if failures:
        print("Failures:", file=sys.stderr)
        for item in failures:
            if item.status != "ok":
                print(
                    f"  {item.question_id}: status={item.status} "
                    f"stage={item.error_stage} kind={item.error_kind} "
                    f"reason={item.error_reason} trace_id={item.trace_id}",
                    file=sys.stderr,
                )
            if item.scores and item.scores.metric_errors:
                print(
                    f"  {item.question_id}: metric_errors={item.scores.metric_errors} "
                    f"trace_id={item.trace_id}",
                    file=sys.stderr,
                )
    return (
        0
        if (
            summary.retrieval_failed_count == 0
            and summary.generation_failed_count == 0
            and summary.metric_error_count == 0
        )
        else 1
    )


def _run_evaluate_answers(args: argparse.Namespace) -> int:
    from .evaluation.adapters.langfuse import connect_langfuse, safe_shutdown
    from .evaluation.adapters.openai_service_hub import RagasFaithfulnessJudge
    from .evaluation.faithfulness import evaluate_experiment_answers
    from .evaluation.models import EvaluationError, FaithfulnessItemOutcome

    logger = logging.getLogger("coffee_curator.evaluation")

    def _print_progress(
        done: int, total: int, outcome: FaithfulnessItemOutcome
    ) -> None:
        recorded_suffix = "" if outcome.score_recorded else " [RECORD_FAILED]"
        retry_suffix = (
            f", retried=yes (attempt {outcome.final_attempt}/{len(outcome.attempts)})"
            if outcome.retried
            else ""
        )
        if outcome.status == "scored":
            print(
                f"[{done}/{total}] {outcome.question_id}: scored "
                f"(extracted={len(outcome.statements)}, verdicts={len(outcome.verdicts)}, "
                f"calls={outcome.llm_calls}{retry_suffix}){recorded_suffix}",
                flush=True,
            )
        else:
            print(
                f"[{done}/{total}] {outcome.question_id}: {outcome.status} "
                f"(stage={outcome.error_stage}, reason={outcome.error_reason}, "
                f"extracted={len(outcome.statements)}, verdicts={len(outcome.verdicts)}, "
                f"calls={outcome.llm_calls}{retry_suffix}){recorded_suffix}",
                flush=True,
            )

    with bind_run_id(uuid4().hex):
        try:
            with RagasFaithfulnessJudge.from_environment(
                model=args.judge_model,
                reasoning_effort=args.reasoning_effort,
                max_tokens=args.max_tokens,
                request_delay_seconds=args.request_delay,
            ) as judge:
                client, _ = connect_langfuse()
                try:
                    summary = evaluate_experiment_answers(
                        args.experiment_id,
                        client=client,
                        judge=judge,
                        eval_label=args.eval_label,
                        limit=args.limit,
                        on_progress=_print_progress,
                    )
                finally:
                    safe_shutdown(client)
        except EvaluationError as error:
            logger.error(
                "evaluate_answers_aborted",
                extra={
                    "context": {
                        "stage": error.stage,
                        "kind": error.kind,
                        "reason": error.reason,
                        "detail": error.detail,
                        "status": error.status,
                    }
                },
            )
            suffix = f" ({error.detail})" if error.detail else ""
            print(
                f"Evaluate answers failed at {error.stage}: {error.reason}{suffix}",
                file=sys.stderr,
            )
            return 2 if error.kind == "input" else 1

    print()
    print(f"Eval Run ID: {summary.eval_run_id}")
    print(f"Evaluated At: {summary.evaluated_at}")
    print(f"Experiment: {summary.experiment_name} ({summary.experiment_id})")
    max_tokens_part = (
        f", max_tokens={summary.max_tokens}" if summary.max_tokens is not None else ""
    )
    print(
        f"Config: judge={summary.judge_model}, "
        f"reasoning_effort={summary.reasoning_effort}{max_tokens_part}, "
        f"ragas={summary.ragas_version}, "
        f"item_score={summary.item_score_name}, "
        f"run_score={summary.run_score_name}"
    )
    print(
        f"Items: target={summary.target_count}, "
        f"initial_valid={summary.initial_valid_count}, "
        f"initial_failed={summary.initial_failed_count}, "
        f"retry_eligible={summary.retry_eligible_count}, "
        f"retried={summary.retried_count}, "
        f"retry_succeeded={summary.retry_succeeded_count}, "
        f"retry_failed={summary.retry_failed_count}"
    )
    print(
        f"Final: valid={summary.valid_count}, failed={summary.failed_count}, "
        f"unscoreable={summary.unscoreable_count}, "
        f"missing_input={summary.missing_input_count}, "
        f"item_record_errors={summary.item_record_error_count}, "
        f"record_errors={summary.record_error_count}"
    )
    print(
        f"Calls: {summary.total_llm_calls} LLM calls in {summary.duration_seconds:.1f}s"
    )
    print(
        f"Faithfulness (Macro): {_format_score(summary.faithfulness_macro)} "
        f"(valid={summary.valid_count}/{summary.target_count})"
    )
    if summary.run_score_published:
        print(f"Aggregate Published: yes ({summary.run_score_name})")
    else:
        print(f"Aggregate Published: no ({summary.run_score_withheld_reason})")
    if summary.experiment_url:
        print(f"Langfuse URL: {summary.experiment_url}")

    problems = [
        o for o in summary.outcomes if o.status != "scored" or not o.score_recorded
    ]
    if problems:
        print("Issues:", file=sys.stderr)
        for item in problems:
            parts = [
                f"status={item.status}",
                f"stage={item.error_stage}",
                f"reason={item.error_reason}",
                f"extracted={len(item.statements)}",
                f"verdicts={len(item.verdicts)}",
            ]
            if item.missing_statements or item.unexpected_statements:
                parts.append(f"missing={len(item.missing_statements)}")
                parts.append(f"unexpected={len(item.unexpected_statements)}")
            if item.error_status is not None:
                parts.append(f"http_status={item.error_status}")
            parts.append(f"recorded={item.score_recorded}")
            if not item.score_recorded and item.record_error_reason:
                parts.append(
                    f"record_error={item.record_error_stage}:{item.record_error_reason}"
                )
            parts.append(f"trace_id={item.trace_id}")
            print(f"  {item.question_id}: {' '.join(parts)}", file=sys.stderr)
    return (
        0
        if (
            summary.failed_count == 0
            and summary.unscoreable_count == 0
            and summary.missing_input_count == 0
            and summary.record_error_count == 0
        )
        else 1
    )


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    root: Path = getattr(args, "snapshot_root", snapshots.DEFAULT_ROOT)
    if args.command == "snapshot":
        return _show_snapshot(root, args.id, snapshots.inspect(root, args.id))

    handler = logging.StreamHandler()
    handler.setFormatter(_JsonFormatter())
    run_logger = logging.getLogger("coffee_curator")
    previous_level = run_logger.level
    previous_propagate = run_logger.propagate
    run_logger.setLevel(args.log_level)
    run_logger.propagate = False
    run_logger.addHandler(handler)
    try:
        if args.command == "dataset":
            return _run_dataset_sync(args.path)
        if args.command == "evaluate":
            return _run_evaluate(args)
        if args.command == "evaluate-answers":
            return _run_evaluate_answers(args)
        if args.command == "ask":
            return _run_ask(args.query)
        if args.command == "index":
            return _run_index()
        if args.command == "transform":
            return _run_transform(root, args.id)
        result = collect.run(root)
    finally:
        run_logger.removeHandler(handler)
        run_logger.setLevel(previous_level)
        run_logger.propagate = previous_propagate

    if result.failure is not None:
        print(f"Snapshot ID: {result.snapshot.id}")
        print("Status: aborted")
        print("Ready for further processing: no")
        print(_failure_text(result.failure), file=sys.stderr)
        return 130 if result.failure.kind == "interrupted" else 1
    return _show_snapshot(
        root, result.snapshot.id, snapshots.inspect(root, result.snapshot.id)
    )
