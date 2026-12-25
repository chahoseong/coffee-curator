"""Save and verify snapshots in a local filesystem directory."""

import json
import re
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Literal, cast
from uuid import uuid4

from . import unspecialty
from .unspecialty import CategoryReference, SourceDocument

DEFAULT_ROOT = Path("data/unspecialty/snapshots")
_ID = re.compile(r"[0-9]{8}T[0-9]{6}Z-[0-9a-f]{32}")
_CODE = re.compile(r"[a-z_]{1,60}")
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
    generated_at: str | None
    bytes: int
    sha256: str
    attempts: int


@dataclass(frozen=True)
class Failure:
    kind: str
    code: str
    attempts: int | None = None
    http_status: int | None = None

    @classmethod
    def from_source(cls, error: unspecialty.SourceError) -> Failure:
        return cls(error.kind, error.code, error.attempts, error.http_status)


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
    catalog_issues: tuple[unspecialty.CatalogIssue, ...] = ()
    warnings: tuple[CountWarning, ...] = ()
    problem: str | None = None
    catalog: Resource | None = field(default=None, repr=False, compare=False)


class ReadError(ValueError):
    """Saved bytes no longer match the inspected resource."""

    def __init__(self, path: str, reason: str) -> None:
        super().__init__(reason)
        self.path = path
        self.reason = reason


def _read_json(directory: Path, resource: Resource) -> dict[str, object]:
    relative, digest = resource.path, resource.sha256
    body = (directory / relative).read_bytes()
    if sha256(body).hexdigest() != digest:
        raise ReadError(relative, "file_changed_after_inspection")
    value: object = json.loads(body)
    if not isinstance(value, dict):
        raise ReadError(relative, "expected_object")
    return value


def read_catalog(directory: Path, inspected: Inspection) -> dict[str, object]:
    if inspected.status != "complete" or inspected.catalog is None:
        raise ReadError(_CATALOG, "missing_resource")
    return _read_json(directory, inspected.catalog)


def read_categories(
    directory: Path, inspected: Inspection
) -> Iterator[tuple[Outcome, Resource, dict[str, object]]]:
    """Verify each body against its inspected digest immediately before use."""
    if inspected.status != "complete":
        raise ReadError(_MANIFEST, inspected.problem or inspected.status)
    for outcome in inspected.categories:
        resource = outcome.resource
        if resource is None:
            raise ReadError(outcome.slug, "missing_resource")
        yield outcome, resource, _read_json(directory, resource)


class InvalidSnapshot(ValueError):
    """A snapshot could not be accepted as a verified local result."""


def new(root: Path) -> Snapshot:
    started = datetime.now(UTC)
    snapshot_id = f"{started:%Y%m%dT%H%M%SZ}-{uuid4().hex}"
    return Snapshot(snapshot_id, root / snapshot_id, started.isoformat())


def reserve(snapshot: Snapshot) -> None:
    snapshot.path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.path.mkdir()
    (snapshot.path / "categories").mkdir()


def _category_path(index: int) -> str:
    return f"categories/{index:03}.json"


def _save(
    snapshot: Snapshot, path: str, url: str, document: SourceDocument
) -> Resource:
    download = document.download
    with (snapshot.path / path).open("xb") as stream:
        stream.write(download.body)
    return Resource(
        path,
        url,
        download.fetched_at,
        document.generated_at,
        len(download.body),
        sha256(download.body).hexdigest(),
        download.attempts,
    )


def save_catalog(snapshot: Snapshot, catalog: unspecialty.Catalog) -> Resource:
    return _save(snapshot, _CATALOG, unspecialty.CATALOG_URL, catalog.document)


def save_category(
    snapshot: Snapshot,
    index: int,
    reference: CategoryReference,
    category: unspecialty.Category,
) -> Resource:
    return _save(snapshot, _category_path(index), reference.url, category.document)


def count_warning(outcome: Outcome) -> CountWarning | None:
    counts = [ref.count for ref in outcome.references]
    if outcome.product_count is None or None in counts:
        return None
    expected = sum(count for count in counts if count is not None)
    if expected != outcome.product_count:
        return CountWarning(outcome.slug, expected, outcome.product_count)
    return None


def _status(
    outcomes: Sequence[Outcome], issues: tuple[unspecialty.CatalogIssue, ...]
) -> Literal["complete", "incomplete"]:
    if issues or any(outcome.failure for outcome in outcomes):
        return "incomplete"
    return "complete"


def _warnings(outcomes: Sequence[Outcome]) -> tuple[CountWarning, ...]:
    return tuple(warning for outcome in outcomes if (warning := count_warning(outcome)))


def finalize(
    snapshot: Snapshot,
    catalog: Resource,
    outcomes: list[Outcome],
    issues: tuple[unspecialty.CatalogIssue, ...],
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
    draft = target.with_suffix(".json.tmp")
    with draft.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    draft.rename(target)
    return status


def _object(value: object, problem: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise InvalidSnapshot(problem)
    return cast(dict[str, object], value)


def _time(value: object) -> bool:
    if isinstance(value, str) and len(value) <= 40:
        try:
            return datetime.fromisoformat(value).tzinfo is not None
        except ValueError:
            pass
    return False


def _nonnegative(value: object) -> bool:
    return type(value) is int and value >= 0


def _link(path: Path) -> bool:
    return path.is_symlink() or path.is_junction()


def _read_resource(
    snapshot: Path, entry: object, relative: str, url: str
) -> tuple[Resource, bytes]:
    problem = f"invalid_resource_metadata:{relative}"
    data = _object(entry, problem)
    size, digest = data.get("bytes"), data.get("sha256")
    fetched, generated, attempts = (
        data.get("fetched_at"),
        data.get("generated_at"),
        data.get("attempts"),
    )
    if (
        data.get("path") != relative
        or data.get("url") != url
        or not _nonnegative(size)
        or not isinstance(digest, str)
        or not re.fullmatch(r"[0-9a-f]{64}", digest)
        or not _time(fetched)
        or (generated is not None and not _time(generated))
        or not _nonnegative(attempts)
        or attempts == 0
    ):
        raise InvalidSnapshot(problem)

    path = snapshot / relative
    try:
        if _link(path) or _link(path.parent):
            raise InvalidSnapshot(f"linked_resource:{relative}")
        if path.stat().st_size != size:
            raise InvalidSnapshot(f"size_mismatch:{relative}")
        body = path.read_bytes()
    except OSError as error:
        raise InvalidSnapshot(f"unreadable_resource:{relative}") from error
    if len(body) != size or sha256(body).hexdigest() != digest:
        raise InvalidSnapshot(f"digest_mismatch:{relative}")
    return Resource(
        relative,
        url,
        cast(str, fetched),
        cast(str | None, generated),
        size,
        digest,
        cast(int, attempts),
    ), body


def _read_failure(value: object, slug: str) -> Failure:
    problem = f"invalid_category_failure:{slug}"
    data = _object(value, problem)
    kind, code = data.get("kind"), data.get("code")
    attempts, http_status = data.get("attempts"), data.get("http_status")
    if (
        kind not in ("data", "external_dependency")
        or not isinstance(code, str)
        or not _CODE.fullmatch(code)
        or not _nonnegative(attempts)
        or attempts == 0
        or (
            http_status is not None
            and (type(http_status) is not int or not 100 <= http_status <= 599)
        )
    ):
        raise InvalidSnapshot(problem)
    return Failure(kind, code, cast(int, attempts), http_status)


def _read_category(
    path: Path, index: int, entry: object, refs: list[CategoryReference]
) -> Outcome:
    ref = refs[0]
    problem = f"invalid_category_entry:{ref.slug}"
    data = _object(entry, problem)
    if (
        data.get("slug") != ref.slug
        or data.get("url") != ref.url
        or data.get("references") != [asdict(reference) for reference in refs]
    ):
        raise InvalidSnapshot(problem)
    resource, failure, count = (
        data.get("resource"),
        data.get("failure"),
        data.get("product_count"),
    )
    if resource is None and failure is not None and count is None:
        return Outcome(
            ref.slug, ref.url, tuple(refs), None, _read_failure(failure, ref.slug)
        )
    if resource is None or failure is not None or not _nonnegative(count):
        raise InvalidSnapshot(problem)
    saved, body = _read_resource(path, resource, _category_path(index), ref.url)
    try:
        category = unspecialty.parse_category(
            unspecialty.Download(body, saved.fetched_at, saved.attempts), ref.slug
        )
    except unspecialty.SourceError as error:
        raise InvalidSnapshot(f"invalid_saved_category:{ref.slug}") from error
    if (
        count != category.product_count
        or saved.generated_at != category.document.generated_at
    ):
        raise InvalidSnapshot(problem)
    return Outcome(ref.slug, ref.url, tuple(refs), saved, None, category.product_count)


def _inspect_finalized(path: Path, manifest: Path) -> Inspection:
    if _link(manifest):
        raise InvalidSnapshot("linked_manifest")
    try:
        data = _object(json.loads(manifest.read_bytes()), "invalid_manifest")
    except (OSError, ValueError, RecursionError) as error:
        raise InvalidSnapshot("unreadable_manifest") from error
    if (
        type(data.get("schema_version")) is not int
        or data.get("schema_version") != 1
        or data.get("snapshot_id") != path.name
        or not _time(data.get("started_at"))
        or not _time(data.get("finished_at"))
    ):
        raise InvalidSnapshot("invalid_manifest_metadata")

    saved, body = _read_resource(
        path, data.get("catalog"), _CATALOG, unspecialty.CATALOG_URL
    )
    try:
        catalog = unspecialty.parse_catalog(
            unspecialty.Download(body, saved.fetched_at, saved.attempts)
        )
    except unspecialty.SourceError as error:
        raise InvalidSnapshot("invalid_saved_catalog") from error
    if saved.generated_at != catalog.document.generated_at:
        raise InvalidSnapshot("invalid_catalog_timestamp")
    if data.get("catalog_issues") != [asdict(issue) for issue in catalog.issues]:
        raise InvalidSnapshot("catalog_issues_mismatch")

    groups = unspecialty.group_references(catalog.references)
    categories = data.get("categories")
    if not isinstance(categories, list) or len(categories) != len(groups):
        raise InvalidSnapshot("category_coverage_mismatch")
    outcomes = tuple(
        _read_category(path, index, entry, refs)
        for index, (entry, refs) in enumerate(
            zip(categories, groups.values(), strict=True), start=1
        )
    )
    warnings = _warnings(outcomes)
    status = _status(outcomes, catalog.issues)
    if data.get("status") != status or data.get("warnings") != [
        asdict(warning) for warning in warnings
    ]:
        raise InvalidSnapshot("manifest_result_mismatch")
    return Inspection(status, outcomes, catalog.issues, warnings, catalog=saved)


def inspect(root: Path, snapshot_id: str) -> Inspection:
    if not _ID.fullmatch(snapshot_id):
        return Inspection("invalid", problem="invalid_snapshot_id")
    path = root / snapshot_id
    manifest = path / _MANIFEST
    try:
        if _link(path):
            return Inspection("invalid", problem="linked_snapshot")
        if not path.is_dir():
            return Inspection("missing", problem="snapshot_not_found")
        if not manifest.exists() and not manifest.is_symlink():
            return Inspection("unfinished", problem="manifest_not_published")
        return _inspect_finalized(path, manifest)
    except InvalidSnapshot as error:
        return Inspection("invalid", problem=str(error))
    except OSError:
        return Inspection("invalid", problem="snapshot_unreadable")
