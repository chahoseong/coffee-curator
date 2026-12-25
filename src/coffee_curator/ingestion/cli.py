"""Local ingestion commands."""

import argparse
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

from . import collect, snapshots, transform
from .snapshots import Failure, Inspection


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return json.dumps(
            {
                "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
                "level": record.levelname,
                "module": record.name,
                "event": record.getMessage(),
                "run_id": getattr(record, "run_id", None),
                "context": getattr(record, "context", {}),
            },
            ensure_ascii=False,
        )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="coffee-curator",
        description="Collect, transform and index Unspecialty data.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    collect_parser = commands.add_parser(
        "collect", help="Collect a new snapshot from Unspecialty."
    )
    collect_parser.add_argument(
        "--log-level", choices=("INFO", "DEBUG"), default="INFO"
    )
    snapshot_parser = commands.add_parser(
        "snapshot", help="Work with locally stored snapshots."
    )
    snapshot_commands = snapshot_parser.add_subparsers(
        dest="snapshot_command", required=True
    )
    inspect_parser = snapshot_commands.add_parser(
        "inspect", help="Verify a local snapshot and show its status."
    )
    inspect_parser.add_argument("id", help="Snapshot ID printed by collect.")
    transform_parser = commands.add_parser(
        "transform",
        help="Replace the current PostgreSQL products from a complete local snapshot.",
        description="Replace current products only after all selected beans have been normalized.",
        epilog=(
            "Configure PGHOST, PGPORT, PGUSER, PGDATABASE and PGPASSWORD (see .env.example). On failure check stderr or "
            f"{transform.ERROR_FILE.as_posix()} for the latest failed run."
        ),
    )
    transform_parser.add_argument("id", help="Snapshot ID printed by collect.")
    transform_parser.add_argument(
        "--log-level", choices=("INFO", "DEBUG"), default="INFO"
    )
    index_parser = commands.add_parser(
        "index",
        help="Rebuild the complete Weaviate index from PostgreSQL.",
        epilog="Use uv run --env-file .env coffee-curator index. See .env.example for the PostgreSQL, Hub and Weaviate settings. Each run embeds all products.",
    )
    index_parser.add_argument("--log-level", choices=("INFO", "DEBUG"), default="INFO")
    for command in (collect_parser, inspect_parser, transform_parser):
        command.add_argument(
            "--snapshot-root",
            type=Path,
            default=snapshots.DEFAULT_ROOT,
            help=f"Snapshot directory (default: {snapshots.DEFAULT_ROOT.as_posix()}).",
        )
    return parser


def _failure_text(failure: Failure) -> str:
    message = f"{failure.kind}/{failure.code}"
    if failure.http_status is not None:
        message += f" HTTP {failure.http_status}"
    if failure.attempts is not None:
        message += f" ({failure.attempts} attempt(s))"
    return message


def _show(root: Path, snapshot_id: str, result: Inspection) -> int:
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
            f"Categories: {succeeded} saved, {failed} failed, {len(result.catalog_issues)} invalid reference(s)"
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
                f"  WARNING {warning.category}: catalog count {warning.expected}, detail count {warning.received}"
            )
    if result.status == "complete":
        return 0
    if result.status in ("incomplete", "unfinished"):
        return 3
    return 2 if result.problem == "invalid_snapshot_id" else 1


def _transform(root: Path, snapshot_id: str) -> int:
    result = transform.run(snapshot_id, root)
    logger = logging.getLogger(transform.__name__)
    invalid_id = any(
        issue.get("reason") == "invalid_snapshot_id" for issue in result.failures
    )
    context = {
        "snapshot_id": None if invalid_id else snapshot_id,
        "total": result.total,
        "excluded": result.excluded,
        "transformed": result.transformed,
        "failures": len(result.failures),
        "replaced": result.replaced,
    }
    print(f"Run ID: {result.run_id}")
    print(
        f"Total: {result.total}, excluded: {result.excluded}, transformed: {result.transformed}, failures: {len(result.failures)}"
    )
    print(f"Database replaced: {'yes' if result.replaced else 'no'}")
    if not result.failures:
        logger.info(
            "transform_finished", extra={"run_id": result.run_id, "context": context}
        )
        return 0

    report = transform.ERROR_FILE
    records = [
        logger.makeRecord(
            logger.name,
            logging.ERROR,
            __file__,
            0,
            "transform_failed",
            (),
            None,
            extra={"run_id": result.run_id, "context": {**context, **problem}},
        )
        for problem in result.failures
    ]
    for record in records:
        logger.handle(record)
    try:
        report.parent.mkdir(parents=True, exist_ok=True)
        with report.open("w", encoding="utf-8") as stream:
            for record in records:
                stream.write(_JsonFormatter().format(record) + "\n")
        print(f"Diagnostics: {report}")
    except OSError:
        print(
            "Cannot write diagnostics. Check the data directory permissions.",
            file=sys.stderr,
        )
        return 1
    return 2 if result.failures[0]["kind"] == "input" else 1


def _index() -> int:
    from . import index
    from .diagnostics import safe
    from .ports import IndexFailure
    from .service_hub import Hub

    try:
        with Hub.from_environment() as model:
            from .weaviate import WeaviateIndex

            result = index.run(model, WeaviateIndex.from_environment())
    except IndexFailure as error:
        result = index.IndexResult(failure=error)

    print(f"Run ID: {result.run_id}")
    print(
        f"Products: {result.total}, documents: {result.prepared}, embeddings: {result.embedded}"
    )
    print(f"Index: {result.replacement}")
    if result.warning:
        result.event("index_cleanup_warning", logging.WARNING, reason=result.warning)
        print(f"Warning: {result.warning}", file=sys.stderr)
    failure = result.failure
    if failure is None:
        result.event("index_finished")
        return 0

    context = result.context()
    context.update(
        stage=failure.stage,
        kind=failure.kind,
        reason=failure.reason,
        attempts=failure.attempts,
        status=failure.status,
        collection=failure.collection,
    )
    if failure.document:
        doc = failure.document
        context.update(
            product_no=doc.product_no,
            code=safe(doc.code),
            snapshot_id=safe(doc.snapshot_id),
        )
    logger = logging.getLogger(index.__name__)
    record = logger.makeRecord(
        logger.name,
        logging.ERROR,
        __file__,
        0,
        "index_failed",
        (),
        None,
        extra={"run_id": result.run_id, "context": context},
    )
    logger.handle(record)
    print(f"Index failed at {failure.stage}: {failure.reason}", file=sys.stderr)
    try:
        report = index.ERROR_FILE
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(_JsonFormatter().format(record) + "\n", encoding="utf-8")
        print(f"Diagnostics: {report}")
    except OSError:
        print(
            "Cannot write diagnostics. Check the data directory permissions.",
            file=sys.stderr,
        )
        return 1
    if failure.kind == "interrupted":
        return 130
    return 2 if failure.kind == "input" else 1


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    root: Path = getattr(args, "snapshot_root", snapshots.DEFAULT_ROOT)
    if args.command == "snapshot":
        snapshot_id: str = args.id
        return _show(root, snapshot_id, snapshots.inspect(root, snapshot_id))

    handler = logging.StreamHandler()
    handler.setFormatter(_JsonFormatter())
    run_logger = logging.getLogger("coffee_curator.ingestion")
    previous_level = run_logger.level
    previous_propagate = run_logger.propagate
    run_logger.setLevel(args.log_level)
    run_logger.propagate = False
    run_logger.addHandler(handler)
    try:
        if args.command == "index":
            return _index()
        if args.command == "transform":
            return _transform(root, args.id)
        result = collect.run(root)
    finally:
        run_logger.removeHandler(handler)
        run_logger.setLevel(previous_level)
        run_logger.propagate = previous_propagate

    snapshot_id = result.snapshot.id
    if result.failure is not None:
        print(f"Snapshot ID: {snapshot_id}")
        print("Status: aborted")
        print("Ready for further processing: no")
        print(_failure_text(result.failure), file=sys.stderr)
        return 130 if result.failure.kind == "interrupted" else 1
    return _show(root, snapshot_id, snapshots.inspect(root, snapshot_id))
