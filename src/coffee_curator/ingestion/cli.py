"""Console commands for Collect and local snapshot inspection."""

import argparse
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

from . import collect, snapshots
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
        prog="coffee-curator", description="Collect original Unspecialty data."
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
    for command in (collect_parser, inspect_parser):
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


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    root: Path = args.snapshot_root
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
