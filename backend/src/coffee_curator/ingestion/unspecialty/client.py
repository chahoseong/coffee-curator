"""HTTP client and JSON parser for Unspecialty catalog and category endpoints."""

import json
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal, Self, cast

import httpx2

ORIGIN = "https://api.unspecialty.com"
CATALOG_URL = f"{ORIGIN}/ai/catalog.json"
_SLUG = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")
_TRANSIENT_HTTP = {408, 429, 500, 502, 503, 504}
_MAX_ATTEMPTS = 3


class SourceError(Exception):
    def __init__(
        self,
        kind: Literal["data", "external_dependency"],
        code: str,
        http_status: int | None = None,
    ) -> None:
        super().__init__(code)
        self.kind = kind
        self.code = code
        self.http_status = http_status


@dataclass(frozen=True)
class CategoryReference:
    slug: str
    url: str
    source_index: int
    category_index: int
    product_no: int | None
    count: int | None


@dataclass(frozen=True)
class CatalogIssue:
    location: str
    code: str


@dataclass(frozen=True)
class Catalog:
    body: bytes
    fetched_at: str
    references: tuple[CategoryReference, ...]
    issues: tuple[CatalogIssue, ...]


@dataclass(frozen=True)
class Category:
    body: bytes
    fetched_at: str
    product_count: int


def category_url(slug: str) -> str | None:
    if len(slug) <= 100 and _SLUG.fullmatch(slug):
        return f"{ORIGIN}/ai/products/{slug}.json"
    return None


def group_references(
    references: tuple[CategoryReference, ...],
) -> dict[str, list[CategoryReference]]:
    groups: dict[str, list[CategoryReference]] = defaultdict(list)
    for ref in references:
        groups[ref.url].append(ref)
    return dict(groups)


def _json_object(body: bytes) -> dict[str, object]:
    try:
        value: object = json.loads(body.decode("utf-8-sig"))
    except (ValueError, UnicodeDecodeError) as error:
        raise SourceError("data", "invalid_json") from error
    if not isinstance(value, dict):
        raise SourceError("data", "expected_json_object")
    return cast(dict[str, object], value)


def _nonnegative_int(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _reference(
    category: object, source_index: int, category_index: int, product_no: int | None
) -> CategoryReference | None:
    if not isinstance(category, dict):
        return None
    slug, url = category.get("slug"), category.get("file")
    if isinstance(slug, str) and isinstance(url, str) and url == category_url(slug):
        return CategoryReference(
            slug,
            url,
            source_index,
            category_index,
            product_no,
            _nonnegative_int(category.get("count")),
        )
    return None


def parse_catalog(body: bytes, fetched_at: str) -> Catalog:
    data = _json_object(body)
    sources = data.get("sources")
    if not isinstance(sources, list):
        raise SourceError("data", "invalid_catalog_sources")

    references: list[CategoryReference] = []
    issues: list[CatalogIssue] = []
    for source_index, source in enumerate(sources):
        location = f"sources[{source_index}]"
        if not isinstance(source, dict) or not isinstance(
            categories := source.get("categories"), list
        ):
            issues.append(CatalogIssue(location, "invalid_source_categories"))
            continue
        product_no = _nonnegative_int(source.get("productNo"))
        for category_index, category in enumerate(categories):
            ref = _reference(category, source_index, category_index, product_no)
            if ref is None:
                issues.append(
                    CatalogIssue(
                        f"{location}.categories[{category_index}]",
                        "invalid_category_reference",
                    )
                )
            else:
                references.append(ref)
    return Catalog(body, fetched_at, tuple(references), tuple(issues))


def parse_category(body: bytes, fetched_at: str, slug: str) -> Category:
    data = _json_object(body)
    if data.get("category") != slug:
        raise SourceError("data", "category_mismatch")
    products = data.get("products")
    if not isinstance(products, list) or any(not isinstance(p, dict) for p in products):
        raise SourceError("data", "invalid_category_products")
    return Category(body, fetched_at, len(products))


class UnspecialtyClient:
    def __init__(self, *, transport: httpx2.BaseTransport | None = None) -> None:
        self._client = httpx2.Client(
            headers={"Accept": "application/json", "User-Agent": "CoffeeCurator/0.1"},
            timeout=httpx2.Timeout(10, connect=5),
            follow_redirects=False,
            transport=transport,
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self._client.close()

    def _get(self, url: str) -> tuple[bytes, str]:
        for attempt in range(1, _MAX_ATTEMPTS + 1):
            retryable = False
            failure: SourceError
            cause: Exception | None = None
            try:
                response = self._client.get(url)
                if response.status_code == 200:
                    content_type = response.headers.get("content-type", "")
                    if (
                        content_type.split(";", 1)[0].strip().lower()
                        != "application/json"
                    ):
                        raise SourceError("data", "unexpected_content_type")
                    return response.content, datetime.now(UTC).isoformat()
                retryable = response.status_code in _TRANSIENT_HTTP
                failure = SourceError(
                    "external_dependency", "http_error", response.status_code
                )
            except SourceError:
                raise
            except httpx2.TransportError as exc:
                cause = exc
                retryable = True
                code = (
                    "timeout"
                    if isinstance(exc, httpx2.TimeoutException)
                    else "transport_error"
                )
                failure = SourceError("external_dependency", code)

            if not retryable or attempt == _MAX_ATTEMPTS:
                raise failure from cause
            time.sleep(float(2 ** (attempt - 1)))
        raise AssertionError("Retry loop exhausted")

    def fetch_catalog(self) -> Catalog:
        body, fetched_at = self._get(CATALOG_URL)
        return parse_catalog(body, fetched_at)

    def fetch_category(self, reference: CategoryReference) -> Category:
        if reference.url != category_url(reference.slug):
            raise SourceError("data", "invalid_category_reference")
        body, fetched_at = self._get(reference.url)
        return parse_category(body, fetched_at, reference.slug)
