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

    curate_parser = commands.add_parser(
        "curate",
        help="Recommend coffee beans via Curatorial Mediation RAG.",
    )
    curate_parser.add_argument(
        "query", help="Natural language coffee bean recommendation request."
    )
    curate_parser.add_argument(
        "--model",
        default=None,
        help="Chat model ID on Open AI Service Hub (default: HUB_CHAT_MODEL).",
    )
    curate_parser.add_argument(
        "--understanding-model",
        default=None,
        help="Optional separate model ID for Stage 1 request understanding (default: --model or HUB_CHAT_MODEL).",
    )
    curate_parser.add_argument(
        "--reasoning-effort",
        choices=("low", "medium", "high", "none"),
        default=None,
        help="Optional reasoning effort passed to chat models.",
    )
    curate_parser.add_argument(
        "--max-tokens",
        type=int,
        default=8192,
        help="Maximum completion tokens for planning and mediation calls (default: 8192).",
    )
    curate_parser.add_argument(
        "--top-k",
        type=int,
        default=8,
        help="Maximum number of merged retrieval candidates passed to mediation (default: 8).",
    )
    curate_parser.add_argument(
        "--request-delay",
        type=float,
        default=6.0,
        help="Minimum start-to-start delay in seconds shared across Hub calls (default: 6.0 for 10 RPM).",
    )
    curate_parser.add_argument(
        "--knowledge-dir",
        type=Path,
        default=Path("knowledge/coffee"),
        help="Shared coffee domain knowledge directory (default: knowledge/coffee).",
    )
    curate_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print structured Curatorial Mediation JSON output instead of plain text.",
    )
    curate_parser.add_argument(
        "--log-level", choices=("WARNING", "INFO", "DEBUG"), default="WARNING"
    )

    understand_parser = commands.add_parser(
        "understand",
        help="Interpret a user's coffee request using shared coffee domain knowledge.",
    )
    understand_parser.add_argument(
        "query", help="Natural language coffee bean request to interpret."
    )
    understand_parser.add_argument(
        "--model",
        default=None,
        help="Understanding LLM model ID on Open AI Service Hub (default: HUB_CHAT_MODEL).",
    )
    understand_parser.add_argument(
        "--reasoning-effort",
        choices=("low", "medium", "high", "none"),
        default=None,
        help="Optional reasoning effort passed to the understanding model.",
    )
    understand_parser.add_argument(
        "--max-tokens",
        type=int,
        default=4096,
        help="Maximum completion tokens for request understanding (default: 4096).",
    )
    understand_parser.add_argument(
        "--knowledge-dir",
        type=Path,
        default=Path("knowledge/coffee"),
        help="Coffee domain knowledge directory (default: knowledge/coffee).",
    )
    understand_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print structured JSON output instead of human-readable text.",
    )
    understand_parser.add_argument(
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

    eval_understanding_parser = commands.add_parser(
        "evaluate-understanding",
        help="Run user request understanding evaluation (Completeness & Validity) in Langfuse.",
    )
    eval_understanding_parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("evals/datasets/coffee-request-understanding-v1.json"),
        help="Request understanding evaluation dataset JSON path.",
    )
    eval_understanding_parser.add_argument(
        "--judge-config",
        type=Path,
        default=Path("evals/judges/coffee-request-understanding-v1.json"),
        help="Judge configuration JSON path.",
    )
    eval_understanding_parser.add_argument(
        "--knowledge-dir",
        type=Path,
        default=Path("knowledge/coffee"),
        help="Shared coffee domain knowledge directory (default: knowledge/coffee).",
    )
    eval_understanding_parser.add_argument(
        "--name",
        default="request-understanding-baseline",
        help="Experiment name shown in Langfuse.",
    )
    eval_understanding_parser.add_argument(
        "--run-name",
        default=None,
        help="Optional exact experiment run name in Langfuse.",
    )
    eval_understanding_parser.add_argument(
        "--description",
        default=None,
        help="Optional description for the experiment run.",
    )
    eval_understanding_parser.add_argument(
        "--model",
        default=None,
        help="Understanding LLM model ID (default: HUB_CHAT_MODEL).",
    )
    eval_understanding_parser.add_argument(
        "--reasoning-effort",
        choices=("low", "medium", "high", "none"),
        default=None,
        help="Optional reasoning effort passed to the understanding model.",
    )
    eval_understanding_parser.add_argument(
        "--max-tokens",
        type=int,
        default=4096,
        help="Maximum completion tokens for the understanding model (default: 4096).",
    )
    eval_understanding_parser.add_argument(
        "--request-delay",
        type=float,
        default=6.0,
        help="Minimum start-to-start delay in seconds shared across Hub calls (default: 6.0 for 10 RPM).",
    )
    eval_understanding_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on dataset items to evaluate.",
    )
    eval_understanding_parser.add_argument(
        "--log-level", choices=("WARNING", "INFO", "DEBUG"), default="WARNING"
    )

    reeval_comp_parser = commands.add_parser(
        "reevaluate-completeness",
        help="Re-evaluate Completeness on saved request-understanding outputs in Langfuse.",
    )
    reeval_comp_parser.add_argument(
        "--experiment-id",
        required=True,
        help="Existing Langfuse Experiment ID whose saved system outputs will be reused.",
    )
    reeval_comp_parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("evals/datasets/coffee-request-understanding-v2.json"),
        help="Evaluation dataset JSON path (default: v2).",
    )
    reeval_comp_parser.add_argument(
        "--judge-config",
        type=Path,
        default=Path("evals/judges/coffee-request-understanding-v2.json"),
        help="Judge configuration JSON path (default: v2).",
    )
    reeval_comp_parser.add_argument(
        "--eval-label",
        default=None,
        help="Optional score suffix label (default: <dataset_version>-<eval_run_id>).",
    )
    reeval_comp_parser.add_argument(
        "--request-delay",
        type=float,
        default=6.0,
        help="Minimum start-to-start delay in seconds between Hub calls (default: 6.0).",
    )
    reeval_comp_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on experiment items to process.",
    )
    reeval_comp_parser.add_argument(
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


def _run_curate(args: argparse.Namespace) -> int:
    from .knowledge import KnowledgeError, load_knowledge
    from .recommendation.mediation.adapters.hybrid_retriever import (
        PostgresWeaviateHybridRetriever,
    )
    from .recommendation.mediation.adapters.langfuse import MediationLangfuseTracer
    from .recommendation.mediation.adapters.openai_service_hub import (
        OpenAIServiceHub as MediationHub,
    )
    from .recommendation.mediation.models import MediationError
    from .recommendation.mediation.service import (
        DomainRequestUnderstander,
        LLMCuratorialMediator,
        LLMRetrievalPlanner,
    )
    from .understanding.adapters.openai_service_hub import (
        OpenAIServiceHub as UnderstandingHub,
    )
    from .understanding.adapters.openai_service_hub import RequestPacer
    from .understanding.models import UnderstandingError

    logger = logging.getLogger("coffee_curator.recommendation.mediation")
    fallback_run_id = uuid4().hex
    trace_id: str | None = None
    with bind_run_id(fallback_run_id):
        try:
            if not args.query.strip():
                raise MediationError("input", "empty_query", kind="input")
            if args.top_k < 1:
                raise MediationError("input", "invalid_top_k", kind="input")
            if args.request_delay < 0:
                raise MediationError("input", "invalid_request_delay", kind="input")

            knowledge = load_knowledge(args.knowledge_dir)
            shared_pacer = RequestPacer(args.request_delay)
            understanding_model_arg = args.understanding_model or args.model
            with (
                UnderstandingHub.from_environment(
                    model=understanding_model_arg,
                    max_tokens=4096,
                    reasoning_effort=args.reasoning_effort,
                    pacer=shared_pacer,
                ) as understanding_hub,
                MediationHub.from_environment(
                    model=args.model,
                    max_tokens=args.max_tokens,
                    reasoning_effort=args.reasoning_effort,
                    pacer=shared_pacer,
                ) as mediation_hub,
            ):
                vector_retriever = WeaviateRetriever.from_environment()
                understander = DomainRequestUnderstander(understanding_hub, knowledge)
                planner = LLMRetrievalPlanner(mediation_hub)
                hybrid_retriever = PostgresWeaviateHybridRetriever(
                    mediation_hub, vector_retriever
                )
                mediator = LLMCuratorialMediator(mediation_hub)
                with MediationLangfuseTracer.from_environment(
                    understanding_model=understanding_hub.model_name,
                    mediation_model=mediation_hub.model_name,
                    embedding_model=mediation_hub.embedding_model,
                ) as tracer:
                    try:
                        result = tracer.recommend(
                            args.query,
                            understander=understander,
                            planner=planner,
                            retriever=hybrid_retriever,
                            mediator=mediator,
                            knowledge=knowledge,
                            top_k=args.top_k,
                        )
                    finally:
                        trace_id = tracer.trace_id
        except (
            MediationError,
            UnderstandingError,
            RecommendationError,
            KnowledgeError,
        ) as error:
            stage = getattr(error, "stage", "load_knowledge")
            kind = getattr(error, "kind", "data")
            status = getattr(error, "status", None)
            detail = getattr(error, "detail", None)
            logger.error(
                "curatorial_recommendation_failed",
                extra={
                    "run_id": trace_id or fallback_run_id,
                    "context": {
                        "stage": stage,
                        "kind": kind,
                        "reason": error.reason,
                        "detail": detail,
                        "status": status,
                    },
                },
            )
            suffix = f" ({detail})" if detail else ""
            print(
                f"Curate failed at {stage}: {error.reason}{suffix}",
                file=sys.stderr,
            )
            return 2 if kind == "input" else 1

    if args.as_json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        return 0

    print(result.answer)
    return 0


def _format_score(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.4f}"


def _is_understanding_dataset_file(path: Path) -> bool:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError, UnicodeDecodeError, json.JSONDecodeError:
        return False
    return isinstance(payload, dict) and "knowledge_commit" in payload


def _run_dataset_sync(path: Path) -> int:
    from .evaluation.adapters.langfuse import (
        connect_langfuse,
        safe_shutdown,
        sync_dataset,
    )
    from .evaluation.dataset import load_dataset
    from .evaluation.models import EvaluationError
    from .evaluation.understanding.dataset import (
        load_understanding_dataset,
        sync_understanding_dataset,
    )
    from .knowledge import KnowledgeError, load_knowledge

    logger = logging.getLogger("coffee_curator.evaluation")
    with bind_run_id(uuid4().hex):
        try:
            if _is_understanding_dataset_file(path):
                knowledge = load_knowledge()
                u_dataset = load_understanding_dataset(path, knowledge=knowledge)
                client, _ = connect_langfuse()
                try:
                    u_summary = sync_understanding_dataset(client, u_dataset)
                finally:
                    safe_shutdown(client)
                print(
                    f"Dataset: {u_summary.dataset_name} "
                    f"(version: {u_summary.dataset_version})"
                )
                print(f"Knowledge Commit: {u_summary.knowledge_commit}")
                print(f"SHA-256: {u_summary.content_sha256[:12]}")
                print(f"Items: {u_summary.total_items} total")
                return 0

            dataset = load_dataset(path)
            client, _ = connect_langfuse()
            try:
                summary = sync_dataset(client, dataset)
            finally:
                safe_shutdown(client)
        except (EvaluationError, KnowledgeError) as error:
            stage = getattr(error, "stage", "load_knowledge")
            kind = getattr(error, "kind", "data")
            logger.error(
                "dataset_sync_failed",
                extra={
                    "context": {
                        "stage": stage,
                        "kind": kind,
                        "reason": error.reason,
                        "detail": error.detail,
                    }
                },
            )
            detail = f" ({error.detail})" if error.detail else ""
            print(
                f"Dataset sync failed at {stage}: {error.reason}{detail}",
                file=sys.stderr,
            )
            return 2 if kind == "input" else 1

    print(f"Dataset: {summary.dataset_name} (version: {summary.dataset_version})")
    print(f"Snapshot ID: {summary.snapshot_id}")
    print(f"SHA-256: {summary.content_sha256[:12]}")
    print(
        f"Items: {summary.total_items} total "
        f"({summary.active_items} active, {summary.deferred_items} deferred)"
    )
    print(f"Active reference links: {summary.active_reference_count}")
    return 0


def _run_understand(args: argparse.Namespace) -> int:
    from .knowledge import KnowledgeError, load_knowledge
    from .understanding.adapters.openai_service_hub import (
        OpenAIServiceHub as UnderstandingHub,
    )
    from .understanding.models import UnderstandingError
    from .understanding.service import understand_request

    logger = logging.getLogger("coffee_curator.understanding")
    with bind_run_id(uuid4().hex):
        try:
            if not args.query.strip():
                raise UnderstandingError("input", "empty_query", kind="input")
            knowledge = load_knowledge(args.knowledge_dir)
            with UnderstandingHub.from_environment(
                model=args.model,
                max_tokens=args.max_tokens,
                reasoning_effort=args.reasoning_effort,
            ) as hub:
                result = understand_request(args.query, hub, knowledge)
        except (UnderstandingError, KnowledgeError) as error:
            stage = getattr(error, "stage", "load_knowledge")
            kind = getattr(error, "kind", "data")
            status = getattr(error, "status", None)
            logger.error(
                "understand_failed",
                extra={
                    "context": {
                        "stage": stage,
                        "kind": kind,
                        "reason": error.reason,
                        "detail": error.detail,
                        "status": status,
                    }
                },
            )
            detail = f" ({error.detail})" if error.detail else ""
            print(
                f"Understand failed at {stage}: {error.reason}{detail}",
                file=sys.stderr,
            )
            return 2 if kind == "input" else 1

    if args.as_json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        return 0

    print(f"Model: {result.model_name}")
    cited = ", ".join(result.cited_knowledge_ids) if result.cited_knowledge_ids else "-"
    print(f"Cited Knowledge: {cited}")
    if result.unknown_knowledge_ids:
        print(f"Unknown Knowledge IDs: {', '.join(result.unknown_knowledge_ids)}")

    sections = (
        ("명시된 내용 (explicit)", result.explicit_claims),
        ("도메인 지식 기반 해석 (inferred)", result.inferred_claims),
        ("부족한 정보 / 판단 보류 (uncertain)", result.uncertain_claims),
    )
    for title, claims in sections:
        if not claims:
            continue
        print()
        print(f"[{title}]")
        for claim in claims:
            tags: list[str] = [claim.aspect]
            if claim.missing_info_cause:
                tags.append(f"cause={claim.missing_info_cause}")
            if claim.knowledge_ids:
                tags.append(f"knowledge={','.join(claim.knowledge_ids)}")
            print(f"  {claim.id}. {claim.statement} ({'; '.join(tags)})")
            print(f"     근거: {claim.reasoning}")
    return 0


def _format_usage(prompt: int | None, completion: int | None, total: int | None) -> str:
    if prompt is None and completion is None and total is None:
        return "unavailable"
    return f"prompt={prompt}, completion={completion}, total={total}"


def _run_evaluate_understanding(args: argparse.Namespace) -> int:
    from .evaluation.adapters.langfuse import connect_langfuse, safe_shutdown
    from .evaluation.models import EvaluationError
    from .evaluation.understanding.dataset import (
        load_judge_config,
        load_understanding_dataset,
    )
    from .evaluation.understanding.judge import OpenAIServiceHubUnderstandingJudge
    from .evaluation.understanding.models import UnderstandingItemOutcome
    from .evaluation.understanding.runner import run_understanding_evaluation
    from .knowledge import KnowledgeError, load_knowledge
    from .understanding.adapters.openai_service_hub import (
        OpenAIServiceHub as UnderstandingHub,
    )
    from .understanding.adapters.openai_service_hub import RequestPacer
    from .understanding.models import UnderstandingError

    logger = logging.getLogger("coffee_curator.evaluation")

    def _print_progress(
        done: int, total: int, outcome: UnderstandingItemOutcome
    ) -> None:
        if outcome.system_status != "ok":
            print(
                f"[{done}/{total}] {outcome.question_id}: system_failed "
                f"(stage={outcome.system_error_stage}, reason={outcome.system_error_reason})",
                flush=True,
            )
            return
        claim_count = len(outcome.understanding.claims) if outcome.understanding else 0
        comp = outcome.completeness
        val = outcome.validity
        comp_str = (
            f"{comp.score:.4f} ({sum(v.verdict for v in comp.verdicts)}/{comp.expected_count})"
            if comp and comp.status == "scored" and comp.score is not None
            else (comp.status if comp else "none")
        )
        val_str = (
            f"{val.score:.4f} ({sum(v.verdict for v in val.verdicts)}/{val.expected_count})"
            if val and val.status == "scored" and val.score is not None
            else (val.status if val else "none")
        )
        print(
            f"[{done}/{total}] {outcome.question_id}: ok "
            f"(claims={claim_count}, completeness={comp_str}, validity={val_str})",
            flush=True,
        )

    with bind_run_id(uuid4().hex):
        try:
            knowledge = load_knowledge(args.knowledge_dir)
            dataset = load_understanding_dataset(args.dataset, knowledge=knowledge)
            judge_config = load_judge_config(args.judge_config)
            if args.request_delay < 0:
                raise EvaluationError(
                    "configure", "invalid_request_delay", kind="input"
                )
            shared_pacer = RequestPacer(args.request_delay)
            with (
                UnderstandingHub.from_environment(
                    model=args.model,
                    max_tokens=args.max_tokens,
                    reasoning_effort=args.reasoning_effort,
                    pacer=shared_pacer,
                ) as understanding_hub,
                OpenAIServiceHubUnderstandingJudge.from_environment(
                    judge_config,
                    pacer=shared_pacer,
                ) as judge,
            ):
                client, app_version = connect_langfuse()
                try:
                    summary = run_understanding_evaluation(
                        dataset,
                        knowledge=knowledge,
                        client=client,
                        model=understanding_hub,
                        judge=judge,
                        version=app_version,
                        experiment_name=args.name,
                        run_name=args.run_name,
                        description=args.description,
                        limit=args.limit,
                        on_progress=_print_progress,
                    )
                finally:
                    safe_shutdown(client)
        except (EvaluationError, UnderstandingError, KnowledgeError) as error:
            stage = getattr(error, "stage", "load_knowledge")
            kind = getattr(error, "kind", "data")
            status = getattr(error, "status", None)
            logger.error(
                "evaluate_understanding_aborted",
                extra={
                    "context": {
                        "stage": stage,
                        "kind": kind,
                        "reason": error.reason,
                        "detail": error.detail,
                        "status": status,
                    }
                },
            )
            detail = f" ({error.detail})" if error.detail else ""
            print(
                f"Evaluate understanding failed at {stage}: {error.reason}{detail}",
                file=sys.stderr,
            )
            return 2 if kind == "input" else 1

    print()
    print(f"Experiment: {summary.experiment_name} ({summary.run_name})")
    if summary.experiment_id:
        print(f"Experiment ID: {summary.experiment_id}")
    print(
        f"Dataset: {summary.dataset_name} "
        f"(sha256={summary.dataset_sha256[:12]}, knowledge={summary.knowledge_sha256[:12]})"
    )
    print(
        f"Config: system={summary.understanding_model}, judge={summary.judge_model} "
        f"(effort={summary.judge_reasoning_effort}, temp={summary.judge_temperature}, "
        f"max_tokens={summary.judge_max_tokens}), commit={summary.git_commit}"
    )
    print(
        f"Items: target={summary.target_count}, "
        f"system_ok={summary.system_succeeded_count}, "
        f"system_failed={summary.system_failed_count}"
    )
    print("Scores:")
    print(
        f"  Completeness (Macro): {_format_score(summary.completeness_macro)} "
        f"(valid={summary.completeness_valid_count}/{summary.target_count}, "
        f"failed={summary.completeness_failed_count})"
    )
    print(
        f"  Validity (Macro):     {_format_score(summary.validity_macro)} "
        f"(valid={summary.validity_valid_count}/{summary.target_count}, "
        f"unscoreable={summary.validity_unscoreable_count}, "
        f"failed={summary.validity_failed_count})"
    )
    print(
        f"Calls: understanding={summary.understanding_llm_calls}, "
        f"completeness={summary.completeness_llm_calls}, "
        f"validity={summary.validity_llm_calls} "
        f"in {summary.duration_seconds:.1f}s"
    )
    print(
        "Token Usage (understanding): "
        + _format_usage(
            summary.understanding_usage.prompt_tokens,
            summary.understanding_usage.completion_tokens,
            summary.understanding_usage.total_tokens,
        )
    )
    print(
        "Token Usage (judge):         "
        + _format_usage(
            summary.judge_usage.prompt_tokens,
            summary.judge_usage.completion_tokens,
            summary.judge_usage.total_tokens,
        )
    )
    if summary.experiment_url:
        print(f"Langfuse URL: {summary.experiment_url}")

    issues = [
        o
        for o in summary.outcomes
        if o.system_status != "ok"
        or (o.completeness is not None and o.completeness.status != "scored")
        or (o.validity is not None and o.validity.status != "scored")
    ]
    if issues:
        print("Issues:", file=sys.stderr)
        for item in issues:
            if item.system_status != "ok":
                print(
                    f"  {item.question_id}: system_failed "
                    f"stage={item.system_error_stage} reason={item.system_error_reason} "
                    f"trace_id={item.trace_id}",
                    file=sys.stderr,
                )
            if item.completeness and item.completeness.status != "scored":
                print(
                    f"  {item.question_id}: completeness={item.completeness.status} "
                    f"stage={item.completeness.error_stage} "
                    f"reason={item.completeness.error_reason} "
                    f"detail={item.completeness.detail} trace_id={item.trace_id}",
                    file=sys.stderr,
                )
            if item.validity and item.validity.status != "scored":
                print(
                    f"  {item.question_id}: validity={item.validity.status} "
                    f"stage={item.validity.error_stage} "
                    f"reason={item.validity.error_reason} "
                    f"detail={item.validity.detail} trace_id={item.trace_id}",
                    file=sys.stderr,
                )
    return (
        0
        if (
            summary.system_failed_count == 0
            and summary.completeness_failed_count == 0
            and summary.validity_failed_count == 0
        )
        else 1
    )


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


def _run_reevaluate_completeness(args: argparse.Namespace) -> int:
    from .evaluation.adapters.langfuse import connect_langfuse, safe_shutdown
    from .evaluation.models import EvaluationError
    from .evaluation.understanding.dataset import (
        load_judge_config,
        load_understanding_dataset,
    )
    from .evaluation.understanding.judge import OpenAIServiceHubUnderstandingJudge
    from .evaluation.understanding.reevaluate import (
        CompletenessReevalItemOutcome,
        reevaluate_experiment_completeness,
    )
    from .knowledge import KnowledgeError, load_knowledge

    logger = logging.getLogger("coffee_curator.evaluation")

    def _print_progress(
        done: int, total: int, outcome: CompletenessReevalItemOutcome
    ) -> None:
        if outcome.status == "skipped_system_failed":
            print(
                f"[{done}/{total}] {outcome.question_id}: skipped (system_failed in source experiment)",
                flush=True,
            )
            return
        res = outcome.result
        rec_suffix = "" if outcome.recorded else " [RECORD_FAILED]"
        if outcome.status == "scored" and res is not None and res.score is not None:
            sat = sum(v.verdict for v in res.verdicts)
            print(
                f"[{done}/{total}] {outcome.question_id}: completeness={res.score:.4f} "
                f"({sat}/{res.expected_count}, claims={outcome.claim_count}, calls={res.llm_calls}){rec_suffix}",
                flush=True,
            )
        else:
            stage = res.error_stage if res is not None else "reevaluate"
            reason = res.error_reason if res is not None else outcome.status
            print(
                f"[{done}/{total}] {outcome.question_id}: {outcome.status} "
                f"(stage={stage}, reason={reason}){rec_suffix}",
                flush=True,
            )

    with bind_run_id(uuid4().hex):
        try:
            knowledge = load_knowledge()
            dataset = load_understanding_dataset(args.dataset, knowledge=knowledge)
            judge_config = load_judge_config(args.judge_config)
            with OpenAIServiceHubUnderstandingJudge.from_environment(
                judge_config,
                request_delay_seconds=args.request_delay,
            ) as judge:
                client, _ = connect_langfuse()
                try:
                    summary = reevaluate_experiment_completeness(
                        args.experiment_id,
                        dataset=dataset,
                        client=client,
                        judge=judge,
                        eval_label=args.eval_label,
                        limit=args.limit,
                        on_progress=_print_progress,
                    )
                finally:
                    safe_shutdown(client)
        except (EvaluationError, KnowledgeError) as error:
            stage = getattr(error, "stage", "load_knowledge")
            kind = getattr(error, "kind", "data")
            logger.error(
                "reevaluate_completeness_aborted",
                extra={
                    "context": {
                        "stage": stage,
                        "kind": kind,
                        "reason": error.reason,
                        "detail": error.detail,
                    }
                },
            )
            detail = f" ({error.detail})" if error.detail else ""
            print(
                f"Reevaluate completeness failed at {stage}: {error.reason}{detail}",
                file=sys.stderr,
            )
            return 2 if kind == "input" else 1

    print()
    print(f"Eval Run ID: {summary.eval_run_id}")
    print(f"Evaluated At: {summary.evaluated_at}")
    print(
        f"Source Experiment: {summary.source_experiment_name} ({summary.source_experiment_id})"
    )
    print(
        f"Dataset: {summary.dataset_name} "
        f"(version={summary.dataset_version}, sha256={summary.dataset_sha256[:12]})"
    )
    print(
        f"Judge: {summary.judge_model} (effort={summary.judge_reasoning_effort}, "
        f"temp={summary.judge_temperature}, max_tokens={summary.judge_max_tokens}, "
        f"config_sha256={summary.judge_config_sha256[:12]})"
    )
    print(f"Scores: item={summary.item_score_name}, run={summary.run_score_name}")
    print(
        f"Items: experiment_total={summary.total_experiment_items}, "
        f"target={summary.target_count}, skipped_system_failed={summary.skipped_system_failed_count}, "
        f"valid={summary.valid_count}, failed={summary.failed_count}, "
        f"unscoreable={summary.unscoreable_count}, record_errors={summary.record_error_count}"
    )
    print(
        f"Completeness (Macro): {_format_score(summary.completeness_macro)} "
        f"(valid={summary.valid_count}/{summary.target_count})"
    )
    if summary.run_score_published:
        print(f"Aggregate Published: yes ({summary.run_score_name})")
    else:
        print(f"Aggregate Published: no ({summary.run_score_withheld_reason})")
    print(f"Calls: {summary.llm_calls} judge calls in {summary.duration_seconds:.1f}s")
    print(
        "Token Usage (judge): "
        + _format_usage(
            summary.usage.prompt_tokens,
            summary.usage.completion_tokens,
            summary.usage.total_tokens,
        )
    )
    if summary.experiment_url:
        print(f"Langfuse URL: {summary.experiment_url}")

    problems = [
        o
        for o in summary.outcomes
        if o.status in ("failed", "missing_dataset_item", "unscoreable")
        or (o.status != "skipped_system_failed" and not o.recorded)
    ]
    if problems:
        print("Issues:", file=sys.stderr)
        for item in problems:
            res = item.result
            print(
                f"  {item.question_id}: status={item.status} "
                f"stage={res.error_stage if res else None} "
                f"reason={res.error_reason if res else None} "
                f"recorded={item.recorded} trace_id={item.trace_id}",
                file=sys.stderr,
            )
    return (
        0
        if (
            summary.failed_count == 0
            and summary.unscoreable_count == 0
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
        if args.command == "evaluate-understanding":
            return _run_evaluate_understanding(args)
        if args.command == "reevaluate-completeness":
            return _run_reevaluate_completeness(args)
        if args.command == "understand":
            return _run_understand(args)
        if args.command == "curate":
            return _run_curate(args)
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
