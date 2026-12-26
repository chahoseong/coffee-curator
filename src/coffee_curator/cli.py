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
