"""Build sanitized Transform diagnostics from the recorded source coordinates."""

import re
from typing import TYPE_CHECKING

from .normalization import ProductError
from .snapshots import ReadError

if TYPE_CHECKING:
    from .postgres import StorageError

type Json = dict[str, object]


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


def catalog_failure(
    i: int, j: int, source: Json, item: object, error: ProductError
) -> Json:
    location = f"/sources/{i}/products/{j}"
    summary = item if isinstance(item, dict) else {}
    field_location = location
    if error.field == "productNo":
        field_location = f"/sources/{i}/productNo"
    elif isinstance(item, dict):
        field_location += f"/{error.field}"
    return {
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


def missing_detail(location: str, name: object, key: tuple[int, str]) -> Json:
    return {
        "stage": "link",
        "kind": "data",
        "reason": "missing_detail_product",
        "path": "catalog.json",
        "location": location,
        "name": _safe(name),
        "product_no": key[0],
        "code": _safe(key[1]),
    }


def item_failure(
    path: str,
    index: int,
    item: Json,
    stage: str,
    error: Exception,
    catalog_location: str | None = None,
) -> Json:
    problem = _location(path, index, item)
    if not isinstance(error, ProductError):
        problem.update(stage=stage, kind="internal", reason=type(error).__name__)
        return problem
    problem["value"] = _safe(error.value)
    if catalog_location:
        problem.update(field_path="catalog.json", field_location=catalog_location)
        if error.field == "pageUrl" and isinstance(error.value, str) and error.value:
            problem["value"] = "[redacted]"
    if error.label is not None:
        problem["label"] = error.label
    if error.component_index is not None:
        problem["component_index"] = error.component_index
    problem.update(field=error.field, stage=stage, kind="data", reason=error.reason)
    return problem


def read_failure(error: ProductError | ReadError) -> Json:
    if isinstance(error, ReadError):
        return {
            "stage": "read",
            "kind": "data",
            "path": error.path,
            "field": error.path,
            "reason": error.reason,
            "value": None,
        }
    return {
        "stage": "read",
        "kind": "data",
        "path": "catalog.json" if error.field.startswith("sources") else error.field,
        "field": error.field,
        "reason": error.reason,
        "value": _safe(error.value),
    }


def storage_failure(error: StorageError) -> Json:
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
    return problem
