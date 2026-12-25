"""Run Transform synchronously against a complete, read-only local snapshot."""

import json
import logging
import re
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from . import postgres, snapshots, unspecialty
from .models import CoffeeProduct, Source
from .unspecialty import ProductError, required_text

logger = logging.getLogger(__name__)
ERROR_FILE = Path("data/unspecialty/transform-errors.jsonl")
type Json = dict[str, object]
type Key = tuple[int, str]


@dataclass(frozen=True)
class CatalogEntry:
    source_index: int
    item_index: int
    source: Json
    item: Json
    category: str


@dataclass
class TransformResult:
    snapshot_id: str
    run_id: str = field(default_factory=lambda: uuid4().hex)
    total: int = 0
    excluded: int = 0
    transformed: int = 0
    failures: list[Json] = field(default_factory=list)
    replaced: bool = False


def _read(directory: Path, relative: str, digest: str) -> Json:
    body = (directory / relative).read_bytes()
    if sha256(body).hexdigest() != digest:
        raise ProductError(relative, "file_changed_after_inspection")
    value: object = json.loads(body)
    if not isinstance(value, dict):
        raise ProductError(relative, "expected_object")
    return value


def _objects(value: object, field_name: str) -> list[Json]:
    if not isinstance(value, list) or any(
        not isinstance(entry, dict) for entry in value
    ):
        raise ProductError(field_name, "expected_array_of_objects")
    return value


def _key(source: Json, product: Json) -> Key:
    number = source.get("productNo")
    if type(number) is not int or not 0 < number < 2**63:
        raise ProductError("productNo", "expected_positive_product_number", number)
    return number, required_text(product.get("code"), "code")


def _catalog_index(
    catalog: Json, result: TransformResult
) -> tuple[dict[Key, CatalogEntry], set[Key]]:
    index: dict[Key, CatalogEntry] = {}
    rejected: set[Key] = set()
    for i, source in enumerate(_objects(catalog.get("sources"), "sources")):
        items = source.get("products")
        if not isinstance(items, list):
            raise ProductError(f"sources[{i}].products", "expected_array", items)
        for j, item in enumerate(items):
            key = None
            location = f"/sources/{i}/products/{j}"
            try:
                if not isinstance(item, dict):
                    raise ProductError("products", "expected_object", item)
                key = _key(source, item)
                if key in index or key in rejected:
                    raise ProductError("code", "duplicate_catalog_key", key[1])
                index[key] = CatalogEntry(
                    i, j, source, item, required_text(item.get("category"), "category")
                )
            except ProductError as error:
                if key is not None:
                    rejected.add(key)
                    index.pop(key, None)
                summary = item if isinstance(item, dict) else {}
                field_location = location
                if error.field == "productNo":
                    field_location = f"/sources/{i}/productNo"
                elif isinstance(item, dict):
                    field_location += f"/{error.field}"
                result.failures.append(
                    {
                        "stage": "catalog",
                        "kind": "data",
                        "path": "catalog.json",
                        "location": location,
                        "field_location": field_location,
                        "product_no": _safe(source.get("productNo")),
                        "code": _safe(summary.get("code")),
                        "name": _safe(summary.get("name")),
                        "field": error.field,
                        "reason": error.reason,
                        "value": _safe(error.value),
                    }
                )
    return index, rejected


def _safe(value: object) -> object:
    if value is None or isinstance(value, (int, bool, float)):
        return value
    if not isinstance(value, str):
        return type(value).__name__
    if re.search(
        r"(?i)://|@|token|password|secret|api[_-]?key|authorization|bearer|signature|[?&=]",
        value,
    ):
        return "[redacted]"
    return value[:160]


def _location(path: str, index: int, item: Json) -> Json:
    title = item.get("title")
    name = title.strip() if isinstance(title, str) and "\x00" not in title else ""
    return {
        "path": path,
        "location": f"/products/{index}",
        "product_no": _safe(item.get("productNo")),
        "code": _safe(item.get("code")),
        "name": _safe(name or item.get("name")),
    }


def _field_context(
    error: ProductError, entry: CatalogEntry | None, stage: str, item: Json
) -> Json:
    field_name = error.field
    context: Json = {"value": _safe(error.value)}
    if entry and stage == "select" and field_name == "category":
        context["field_path"] = "catalog.json"
        context["field_location"] = (
            f"/sources/{entry.source_index}/products/{entry.item_index}/category"
        )
    elif entry and (
        field_name in {"company", "pageUrl"}
        or (stage == "select" and field_name == "title")
    ):
        context["field_path"] = "catalog.json"
        context["field_location"] = f"/sources/{entry.source_index}/{field_name}"
        if field_name == "pageUrl" and isinstance(error.value, str) and error.value:
            context["value"] = "[redacted]"
    if field_name.startswith("detail.specs."):
        label = field_name.removeprefix("detail.specs.")
        detail = item["detail"]
        assert isinstance(detail, dict)
        for i, spec in enumerate(detail["specs"]):
            if spec["label"].strip() == label and (spec.get("value") or "").strip():
                field_name = f"detail.specs[{i}].value"
                context["label"] = label
                break
    if error.component_index is not None:
        context["component_index"] = error.component_index
    context["field"] = field_name
    return context


def _page_url(source: Json, number: int) -> str:
    url = required_text(source.get("pageUrl"), "pageUrl")
    try:
        page = urlsplit(url)
    except ValueError as error:
        raise ProductError("pageUrl", "invalid_product_page", url) from error
    if (
        page.scheme != "https"
        or page.netloc != "unspecialty.com"
        or parse_qs(page.query).get("product_no") != [str(number)]
    ):
        raise ProductError("pageUrl", "invalid_product_page", url)
    return url


def _transform_all(
    directory: Path, inspected: snapshots.Inspection, result: TransformResult
) -> list[CoffeeProduct]:
    manifest = json.loads((directory / "manifest.json").read_bytes())
    catalog = _read(directory, "catalog.json", manifest["catalog"]["sha256"])
    sources, rejected = _catalog_index(catalog, result)
    seen: set[Key] = set()
    products: list[CoffeeProduct] = []
    roasteries: dict[str, str] = {}
    for outcome in inspected.categories:
        resource = outcome.resource
        if resource is None:
            raise ProductError(outcome.slug, "missing_resource")
        page = _read(directory, resource.path, resource.sha256)
        for index, item in enumerate(_objects(page["products"], "products")):
            result.total += 1
            stage = "link"
            entry: CatalogEntry | None = None
            try:
                key = _key(item, item)
                if key in seen:
                    raise ProductError("code", "duplicate_detail_key", key[1])
                seen.add(key)
                if key in rejected:
                    continue
                if key not in sources:
                    raise ProductError("code", "missing_catalog_product", key[1])
                entry = sources[key]
                source, category = entry.source, entry.category
                if category != item.get("category") or category != outcome.slug:
                    raise ProductError(
                        "category", "catalog_category_mismatch", item.get("category")
                    )
                if not any(
                    ref.source_index == entry.source_index for ref in outcome.references
                ):
                    raise ProductError(
                        "productNo", "category_not_referenced_by_source", key[0]
                    )
                stage = "select"
                roastery = unspecialty.select_roastery(source)
                if roastery is None or not unspecialty.is_bean(category):
                    result.excluded += 1
                    logger.debug(
                        "product_excluded",
                        extra={
                            "run_id": result.run_id,
                            "context": {
                                "snapshot_id": result.snapshot_id,
                                "path": resource.path,
                                "index": index,
                                "reason": "non_coffee_event"
                                if roastery is None
                                else "non_bean_category",
                            },
                        },
                    )
                    continue
                stage = "normalize"
                if roasteries.get(roastery.company, roastery.name) != roastery.name:
                    raise ProductError(
                        "company", "conflicting_roastery_names", source.get("company")
                    )
                origin = Source(
                    result.snapshot_id,
                    resource.path,
                    index,
                    resource.url,
                    key[0],
                    key[1],
                    _page_url(source, key[0]),
                )
                products.append(unspecialty.coffee_product(origin, roastery, item))
                roasteries[roastery.company] = roastery.name
            except ProductError as error:
                result.failures.append(
                    {
                        **_location(resource.path, index, item),
                        **_field_context(error, entry, stage, item),
                        "stage": stage,
                        "kind": "data",
                        "reason": error.reason,
                    }
                )
            except Exception as error:  # noqa: BLE001 - isolate item failures, never print a raw traceback
                result.failures.append(
                    {
                        **_location(resource.path, index, item),
                        "stage": stage,
                        "kind": "internal",
                        "reason": type(error).__name__,
                    }
                )
    for key in sorted(sources.keys() - seen):
        entry = sources[key]
        result.failures.append(
            {
                "stage": "link",
                "kind": "data",
                "reason": "missing_detail_product",
                "path": "catalog.json",
                "location": f"/sources/{entry.source_index}/products/{entry.item_index}",
                "name": _safe(entry.item.get("name")),
                "product_no": key[0],
                "code": _safe(key[1]),
            }
        )
    result.transformed = len(products)
    return products


def run(
    snapshot_id: str, snapshot_root: Path = snapshots.DEFAULT_ROOT
) -> TransformResult:
    result = TransformResult(snapshot_id)
    inspected = snapshots.inspect(snapshot_root, snapshot_id)
    if inspected.status != "complete":
        result.failures.append(
            {
                "stage": "inspect",
                "kind": "input",
                "reason": inspected.problem or inspected.status,
            }
        )
        return result
    context = {"snapshot_id": snapshot_id}
    logger.info(
        "transform_started", extra={"run_id": result.run_id, "context": context}
    )
    try:
        products = _transform_all(snapshot_root / snapshot_id, inspected, result)
        if result.failures:
            return result
        if not products:
            result.failures.append(
                {"stage": "select", "kind": "data", "reason": "no_coffee_products"}
            )
            return result
        logger.info(
            "products_ready",
            extra={
                "run_id": result.run_id,
                "context": {**context, "products": len(products)},
            },
        )
        postgres.replace(products)
        result.replaced = True
    except ProductError as error:
        result.failures.append(
            {
                "stage": "read",
                "kind": "data",
                "path": "catalog.json"
                if error.field.startswith("sources")
                else error.field,
                "field": error.field,
                "reason": error.reason,
                "value": _safe(error.value),
            }
        )
    except postgres.StorageError as error:
        problem: Json = {
            "stage": error.stage,
            "kind": "external_dependency",
            "reason": error.code,
            "constraint": _safe(error.constraint),
            "table": _safe(error.table),
            "column": _safe(error.column),
        }
        if error.source:
            s = error.source
            problem.update(
                path=s.path,
                location=f"/products/{s.index}",
                product_no=s.product_no,
                code=_safe(s.code),
            )
        result.failures.append(problem)
    except OSError as error:
        result.failures.append(
            {
                "stage": "read",
                "kind": "external_dependency",
                "reason": type(error).__name__,
            }
        )
    except Exception as error:  # noqa: BLE001 - sanitize unexpected errors at the stage boundary
        result.failures.append(
            {"stage": "transform", "kind": "internal", "reason": type(error).__name__}
        )
    return result
