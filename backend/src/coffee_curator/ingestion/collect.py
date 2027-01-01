"""Collect raw Unspecialty catalog and category JSON into a local snapshot."""

import logging
from dataclasses import asdict, dataclass
from pathlib import Path

from .adapters import snapshots
from .adapters.snapshots import Failure, Outcome, Snapshot
from .unspecialty import client as unspecialty_client
from .unspecialty.client import CategoryReference, SourceError, UnspecialtyClient

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CollectResult:
    snapshot: Snapshot
    failure: Failure | None = None


def _event(snapshot: Snapshot, level: int, event: str, **context: object) -> None:
    logger.log(level, event, extra={"run_id": snapshot.id, "context": context})


def _collect_category(
    http: UnspecialtyClient,
    snapshot: Snapshot,
    index: int,
    references: list[CategoryReference],
) -> Outcome:
    ref = references[0]
    try:
        category = http.fetch_category(ref)
    except SourceError as error:
        failure = Failure.from_source(error)
        _event(
            snapshot,
            logging.WARNING,
            "category_failed",
            category=ref.slug,
            **asdict(failure),
        )
        return Outcome(ref.slug, ref.url, tuple(references), None, failure)

    resource = snapshots.save_category(
        snapshot, index, ref, category.body, category.fetched_at
    )
    outcome = Outcome(
        ref.slug, ref.url, tuple(references), resource, None, category.product_count
    )
    if warning := snapshots.count_warning(outcome):
        _event(snapshot, logging.WARNING, "category_count_mismatch", **asdict(warning))
    return outcome


def run(
    snapshot_root: Path = snapshots.DEFAULT_ROOT,
    *,
    client: UnspecialtyClient | None = None,
) -> CollectResult:
    snapshot = snapshots.new(snapshot_root)
    _event(snapshot, logging.INFO, "collect_started")
    try:
        snapshots.reserve(snapshot)
        with client or UnspecialtyClient() as http:
            catalog = http.fetch_catalog()
            catalog_resource = snapshots.save_catalog(
                snapshot,
                unspecialty_client.CATALOG_URL,
                catalog.body,
                catalog.fetched_at,
            )
            for issue in catalog.issues:
                _event(
                    snapshot,
                    logging.WARNING,
                    "invalid_catalog_reference",
                    **asdict(issue),
                )
            groups = unspecialty_client.group_references(catalog.references)
            outcomes = [
                _collect_category(http, snapshot, idx, refs)
                for idx, refs in enumerate(groups.values(), start=1)
            ]
        status = snapshots.finalize(
            snapshot, catalog_resource, outcomes, catalog.issues
        )
    except SourceError as error:
        failure = Failure.from_source(error)
    except OSError:
        failure = Failure("external_dependency", "snapshot_io_error")
    except KeyboardInterrupt:
        failure = Failure("interrupted", "collection_interrupted")
    except Exception:  # noqa: BLE001
        failure = Failure("internal", "unexpected_collection_error")
    else:
        failed = sum(outcome.failure is not None for outcome in outcomes)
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

    _event(snapshot, logging.ERROR, "collect_aborted", **asdict(failure))
    return CollectResult(snapshot, failure)
