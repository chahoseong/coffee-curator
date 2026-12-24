"""Run one synchronous collection and publish its outcome."""

import logging
from dataclasses import asdict, dataclass
from pathlib import Path

from . import snapshots, unspecialty
from .snapshots import Failure, Outcome, Snapshot
from .unspecialty import CategoryReference

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CollectResult:
    snapshot: Snapshot
    failure: Failure | None = None


def _event(snapshot: Snapshot, level: int, event: str, **context: object) -> None:
    logger.log(level, event, extra={"run_id": snapshot.id, "context": context})


def _collect_category(
    snapshot: Snapshot, index: int, references: list[CategoryReference]
) -> Outcome:
    ref = references[0]
    try:
        category = unspecialty.fetch_category(ref)
    except unspecialty.SourceError as error:
        failure = Failure.from_source(error)
        _event(
            snapshot,
            logging.WARNING,
            "category_failed",
            category=ref.slug,
            **asdict(failure),
        )
        return Outcome(ref.slug, ref.url, tuple(references), None, failure)

    resource = snapshots.save(
        snapshot, snapshots.category_path(index), ref.url, category.document
    )
    outcome = Outcome(
        ref.slug, ref.url, tuple(references), resource, None, category.product_count
    )
    warning = snapshots.count_warning(outcome)
    if warning:
        _event(snapshot, logging.WARNING, "category_count_mismatch", **asdict(warning))
    _event(
        snapshot,
        logging.DEBUG,
        "category_saved",
        category=ref.slug,
        bytes=resource.bytes,
        attempts=resource.attempts,
    )
    return outcome


def run(snapshot_root: Path = snapshots.DEFAULT_ROOT) -> CollectResult:
    snapshot = snapshots.new(snapshot_root)
    stage = "reserve_snapshot"
    target = "snapshot"
    error_type: str | None = None
    _event(snapshot, logging.INFO, "collect_started")
    try:
        snapshots.reserve(snapshot)
        stage, target = "fetch_catalog", "catalog"
        catalog = unspecialty.fetch_catalog()
        stage = "save_catalog"
        catalog_resource = snapshots.save(
            snapshot, "catalog.json", unspecialty.CATALOG_URL, catalog.document
        )
        for issue in catalog.issues:
            _event(
                snapshot, logging.WARNING, "invalid_catalog_reference", **asdict(issue)
            )

        groups = unspecialty.group_references(catalog.references)
        _event(
            snapshot,
            logging.INFO,
            "catalog_saved",
            categories=len(groups),
            invalid_references=len(catalog.issues),
        )
        outcomes: list[Outcome] = []
        stage = "collect_category"
        for index, refs in enumerate(groups.values(), start=1):
            target = refs[0].slug
            outcomes.append(_collect_category(snapshot, index, refs))
        stage, target = "publish_manifest", "snapshot"
        snapshots.finalize(snapshot, catalog_resource, outcomes, catalog.issues)
    except unspecialty.SourceError as error:
        failure = Failure.from_source(error)
    except OSError:
        failure = Failure("external_dependency", "snapshot_io_error")
    except KeyboardInterrupt:
        failure = Failure("interrupted", "collection_interrupted")
    except Exception as error:  # noqa: BLE001 - Do not expose raw exceptions at the collection boundary.
        failure = Failure("internal", "unexpected_collection_error")
        error_type = type(error).__name__
    else:
        failed = sum(outcome.failure is not None for outcome in outcomes)
        status = "incomplete" if failed or catalog.issues else "complete"
        _event(
            snapshot,
            logging.INFO,
            "collect_finished",
            status=status,
            succeeded=len(outcomes) - failed,
            failed=failed,
            invalid_references=len(catalog.issues),
        )
        return CollectResult(snapshot)

    _event(
        snapshot,
        logging.ERROR,
        "collect_aborted",
        stage=stage,
        target=target,
        error_type=error_type,
        **asdict(failure),
    )
    return CollectResult(snapshot, failure)
