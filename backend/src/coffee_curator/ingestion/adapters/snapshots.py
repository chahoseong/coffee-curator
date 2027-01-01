"""Save and inspect immutable raw snapshots on the local filesystem."""

import json
import re
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, cast
from uuid import uuid4

from coffee_curator.paths import ROOT

from ..unspecialty.client import CatalogIssue, CategoryReference, SourceError

DEFAULT_ROOT = ROOT / "data/unspecialty/snapshots"
_ID = re.compile(r"[0-9]{8}T[0-9]{6}Z-[0-9a-f]{32}")
_CATALOG = "catalog.json"
_MANIFEST = "manifest.json"


@dataclass(frozen=True)
class Snapshot:
    id: str
    path: Path
    started_at: str


@dataclass(frozen=True)
class Resource:
    path: str
    url: str
    fetched_at: str


@dataclass(frozen=True)
class Failure:
    kind: str
    code: str
    http_status: int | None = None

    @classmethod
    def from_source(cls, error: SourceError) -> Failure:
        return cls(error.kind, error.code, error.http_status)


@dataclass(frozen=True)
class Outcome:
    slug: str
    url: str
    references: tuple[CategoryReference, ...]
    resource: Resource | None
    failure: Failure | None
    product_count: int | None = None


@dataclass(frozen=True)
class CountWarning:
    category: str
    expected: int
    received: int


@dataclass(frozen=True)
class Inspection:
    status: Literal["complete", "incomplete", "unfinished", "invalid", "missing"]
    categories: tuple[Outcome, ...] = ()
    catalog_issues: tuple[CatalogIssue, ...] = ()
    warnings: tuple[CountWarning, ...] = ()
    problem: str | None = None
    catalog: Resource | None = field(default=None, repr=False, compare=False)


class ReadError(ValueError):
    """A saved snapshot file could not be read as a JSON object."""

    def __init__(self, path: str, reason: str) -> None:
        super().__init__(reason)
        self.path = path
        self.reason = reason


def new(root: Path) -> Snapshot:
    started = datetime.now(UTC)
    snapshot_id = f"{started:%Y%m%dT%H%M%SZ}-{uuid4().hex}"
    return Snapshot(snapshot_id, root / snapshot_id, started.isoformat())


def reserve(snapshot: Snapshot) -> None:
    snapshot.path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.path.mkdir()
    (snapshot.path / "categories").mkdir()


def _save(
    snapshot: Snapshot, path: str, url: str, body: bytes, fetched_at: str
) -> Resource:
    with (snapshot.path / path).open("xb") as stream:
        stream.write(body)
    return Resource(path, url, fetched_at)


def save_catalog(
    snapshot: Snapshot, url: str, body: bytes, fetched_at: str
) -> Resource:
    return _save(snapshot, _CATALOG, url, body, fetched_at)


def save_category(
    snapshot: Snapshot, index: int, ref: CategoryReference, body: bytes, fetched_at: str
) -> Resource:
    return _save(snapshot, f"categories/{index:03}.json", ref.url, body, fetched_at)


def count_warning(outcome: Outcome) -> CountWarning | None:
    counts = [ref.count for ref in outcome.references]
    if outcome.product_count is None or None in counts:
        return None
    expected = sum(count for count in counts if count is not None)
    if expected != outcome.product_count:
        return CountWarning(outcome.slug, expected, outcome.product_count)
    return None


def _status(
    outcomes: Sequence[Outcome], issues: tuple[CatalogIssue, ...]
) -> Literal["complete", "incomplete"]:
    if issues or any(outcome.failure for outcome in outcomes):
        return "incomplete"
    return "complete"


def _warnings(outcomes: Sequence[Outcome]) -> tuple[CountWarning, ...]:
    return tuple(w for outcome in outcomes if (w := count_warning(outcome)))


def finalize(
    snapshot: Snapshot,
    catalog: Resource,
    outcomes: Sequence[Outcome],
    issues: tuple[CatalogIssue, ...],
) -> Literal["complete", "incomplete"]:
    status = _status(outcomes, issues)
    manifest = {
        "schema_version": 1,
        "snapshot_id": snapshot.id,
        "status": status,
        "started_at": snapshot.started_at,
        "finished_at": datetime.now(UTC).isoformat(),
        "catalog": asdict(catalog),
        "categories": [asdict(outcome) for outcome in outcomes],
        "catalog_issues": [asdict(issue) for issue in issues],
        "warnings": [asdict(warning) for warning in _warnings(outcomes)],
    }
    target = snapshot.path / _MANIFEST
    if target.exists():
        raise FileExistsError("snapshot already finalized")
    target.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return status


def _parse_resource(snapshot: Path, raw: object) -> Resource:
    if not isinstance(raw, dict):
        raise TypeError("invalid_resource")
    rel, url, fetched_at = raw.get("path"), raw.get("url"), raw.get("fetched_at")
    if not (
        isinstance(rel, str)
        and isinstance(url, str)
        and isinstance(fetched_at, str)
        and (snapshot / rel).is_file()
    ):
        raise ValueError(f"missing_resource:{rel}")
    return Resource(rel, url, fetched_at)


def _parse_outcome(snapshot: Path, raw: object) -> Outcome:
    if not isinstance(raw, dict):
        raise TypeError("invalid_category_entry")
    slug, url = raw.get("slug"), raw.get("url")
    refs_raw = raw.get("references")
    if not (
        isinstance(slug, str) and isinstance(url, str) and isinstance(refs_raw, list)
    ):
        raise TypeError("invalid_category_entry")
    refs = tuple(
        CategoryReference(
            r["slug"],
            r["url"],
            r["source_index"],
            r["category_index"],
            r.get("product_no"),
            r.get("count"),
        )
        for r in refs_raw
    )
    failure_raw = raw.get("failure")
    resource_raw = raw.get("resource")
    if failure_raw is not None:
        failure = Failure(
            failure_raw["kind"], failure_raw["code"], failure_raw.get("http_status")
        )
        return Outcome(slug, url, refs, None, failure, None)
    resource = _parse_resource(snapshot, resource_raw)
    count = raw.get("product_count")
    return Outcome(
        slug, url, refs, resource, None, count if type(count) is int else None
    )


def inspect(root: Path, snapshot_id: str) -> Inspection:
    if not _ID.fullmatch(snapshot_id):
        return Inspection("invalid", problem="invalid_snapshot_id")
    path = root / snapshot_id
    if not path.is_dir():
        return Inspection("missing", problem="snapshot_not_found")
    manifest_path = path / _MANIFEST
    if not manifest_path.is_file():
        return Inspection("unfinished", problem="manifest_not_published")
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("snapshot_id") != snapshot_id:
            return Inspection("invalid", problem="invalid_manifest")
        catalog = _parse_resource(path, data.get("catalog"))
        outcomes = tuple(_parse_outcome(path, entry) for entry in data["categories"])
        issues = tuple(
            CatalogIssue(i["location"], i["code"])
            for i in data.get("catalog_issues", [])
        )
        warnings = _warnings(outcomes)
        status = _status(outcomes, issues)
        if data.get("status") != status:
            return Inspection("invalid", problem="manifest_status_mismatch")
        return Inspection(status, outcomes, issues, warnings, catalog=catalog)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return Inspection("invalid", problem=str(error) or "invalid_manifest")


def _read_json(directory: Path, resource: Resource) -> dict[str, object]:
    try:
        value: object = json.loads((directory / resource.path).read_bytes())
    except (OSError, ValueError) as error:
        raise ReadError(resource.path, "invalid_json") from error
    if not isinstance(value, dict):
        raise ReadError(resource.path, "expected_object")
    return cast(dict[str, object], value)


def read_catalog(directory: Path, inspected: Inspection) -> dict[str, object]:
    if inspected.status != "complete" or inspected.catalog is None:
        raise ReadError(_CATALOG, "missing_resource")
    return _read_json(directory, inspected.catalog)


def read_categories(
    directory: Path, inspected: Inspection
) -> Iterator[tuple[Outcome, Resource, dict[str, object]]]:
    if inspected.status != "complete":
        raise ReadError(_MANIFEST, inspected.problem or inspected.status)
    for outcome in inspected.categories:
        if outcome.resource is None:
            raise ReadError(outcome.slug, "missing_resource")
        yield outcome, outcome.resource, _read_json(directory, outcome.resource)
