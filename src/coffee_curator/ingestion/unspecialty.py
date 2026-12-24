"""Read Unspecialty JSON and interpret its collection references."""

import http.client
import json
import re
import socket
import ssl
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from time import sleep as _sleep
from typing import IO, Literal, cast
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

ORIGIN = "https://api.unspecialty.com"
CATALOG_URL = f"{ORIGIN}/ai/catalog.json"
_SLUG = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")
_TEMPORARY_HTTP = {408, 429, 500, 502, 503, 504}
_TIMEOUT = 10
_MAX_ATTEMPTS = 3
_WAIT_BUDGET = 30
_MAX_BODY_BYTES = 16 * 1024 * 1024


class SourceError(Exception):
    def __init__(
        self,
        kind: Literal["data", "external_dependency"],
        code: str,
        attempts: int = 1,
        http_status: int | None = None,
    ) -> None:
        super().__init__(code)
        self.kind = kind
        self.code = code
        self.attempts = attempts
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
class Download:
    body: bytes
    fetched_at: str
    attempts: int


@dataclass(frozen=True)
class SourceDocument:
    download: Download
    generated_at: str | None


@dataclass(frozen=True)
class Catalog:
    document: SourceDocument
    references: tuple[CategoryReference, ...]
    issues: tuple[CatalogIssue, ...]


@dataclass(frozen=True)
class Category:
    document: SourceDocument
    product_count: int


class _RejectRedirects(HTTPRedirectHandler):
    def redirect_request(
        self,
        req: Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
        newurl: str,
    ) -> None:
        return None


def _request(url: str) -> bytes:
    request = Request(
        url,
        headers={
            "Accept": "application/json",
            "Accept-Encoding": "identity",
            "User-Agent": "CoffeeCurator/0.1",
        },
    )
    opener = build_opener(_RejectRedirects())
    with cast(
        http.client.HTTPResponse, opener.open(request, timeout=_TIMEOUT)
    ) as response:
        if response.status != 200:
            raise SourceError(
                "external_dependency",
                "unexpected_http_status",
                http_status=response.status,
            )
        if response.headers.get_content_type() != "application/json":
            raise SourceError("data", "unexpected_content_type")
        encoding = response.headers.get("Content-Encoding", "identity").strip().lower()
        if encoding != "identity":
            raise SourceError("data", "unexpected_content_encoding")
        expected_length = response.length
        body = response.read(_MAX_BODY_BYTES + 1)
        if len(body) > _MAX_BODY_BYTES:
            raise SourceError("data", "response_too_large")
        if expected_length is not None and len(body) != expected_length:
            raise http.client.IncompleteRead(body, expected_length - len(body))
        return body


def _retry_after(value: str | None) -> float:
    if not value:
        return 0
    if value.isascii() and value.isdecimal():
        return float(value) if len(value) <= 9 else float("inf")
    try:
        retry_at = parsedate_to_datetime(value)
        if retry_at.tzinfo is not None:
            return max(0, (retry_at - datetime.now(UTC)).total_seconds())
    except ValueError, TypeError, OverflowError:
        pass
    return 0


def _transport_failure(error: BaseException | str) -> tuple[str, bool]:
    if isinstance(error, TimeoutError):
        return "timeout", True
    if isinstance(error, ssl.SSLError):
        return "tls_error", False
    if isinstance(error, socket.gaierror):
        return "dns_error", error.errno == socket.EAI_AGAIN
    if isinstance(error, http.client.IncompleteRead):
        return "truncated_response", True
    if isinstance(error, (ConnectionError, http.client.RemoteDisconnected)):
        return "connection_error", True
    return "transport_error", False


def _download(url: str) -> Download:
    attempt = 1
    waited = 0.0
    while True:
        delay = float(2 ** (attempt - 1))
        try:
            body = _request(url)
            return Download(body, datetime.now(UTC).isoformat(), attempt)
        except SourceError as error:
            error.attempts = attempt
            raise
        except HTTPError as error:
            cause: Exception = error
            failure = SourceError(
                "external_dependency", "http_error", attempt, error.code
            )
            retryable = error.code in _TEMPORARY_HTTP
            delay = max(delay, _retry_after(error.headers.get("Retry-After")))
            error.close()
        except (OSError, http.client.HTTPException) as error:
            cause = error
            reason = error.reason if isinstance(error, URLError) else error
            code, retryable = _transport_failure(reason)
            failure = SourceError("external_dependency", code, attempt)

        if not retryable or attempt == _MAX_ATTEMPTS or waited + delay > _WAIT_BUDGET:
            raise failure from cause
        _sleep(delay)
        waited += delay
        attempt += 1


def _reject_json_constant(value: str) -> None:
    raise ValueError("Nonstandard JSON constant")


def _json_object(download: Download) -> dict[str, object]:
    try:
        value: object = json.loads(
            download.body.decode("utf-8-sig"), parse_constant=_reject_json_constant
        )
    except (ValueError, RecursionError) as error:
        raise SourceError("data", "invalid_json", download.attempts) from error
    if not isinstance(value, dict):
        raise SourceError("data", "expected_json_object", download.attempts)
    return cast(dict[str, object], value)


def _timestamp(value: object) -> str | None:
    if not isinstance(value, str) or len(value) > 40:
        return None
    try:
        parsed = datetime.fromisoformat(value)
        if parsed.tzinfo is not None:
            return parsed.astimezone(UTC).isoformat()
    except ValueError, OverflowError:
        pass
    return None


def _nonnegative_int(value: object) -> int | None:
    return (
        value
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0
        else None
    )


def category_url(slug: str) -> str | None:
    if len(slug) <= 100 and _SLUG.fullmatch(slug):
        return f"{ORIGIN}/ai/products/{slug}.json"
    return None


def _reference(
    category: object, source_index: int, category_index: int, product_no: int | None
) -> CategoryReference | None:
    if isinstance(category, dict):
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


def parse_catalog(download: Download) -> Catalog:
    data = _json_object(download)
    sources = data.get("sources")
    if not isinstance(sources, list):
        raise SourceError("data", "invalid_catalog_sources", download.attempts)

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
    return Catalog(
        SourceDocument(download, _timestamp(data.get("generatedAt"))),
        tuple(references),
        tuple(issues),
    )


def parse_category(download: Download, slug: str) -> Category:
    data = _json_object(download)
    if data.get("category") != slug:
        raise SourceError("data", "category_mismatch", download.attempts)
    products = data.get("products")
    if not isinstance(products, list) or any(
        not isinstance(product, dict) for product in products
    ):
        raise SourceError("data", "invalid_category_products", download.attempts)
    return Category(
        SourceDocument(download, _timestamp(data.get("generatedAt"))), len(products)
    )


def fetch_catalog() -> Catalog:
    return parse_catalog(_download(CATALOG_URL))


def group_references(
    references: tuple[CategoryReference, ...],
) -> dict[str, list[CategoryReference]]:
    groups: dict[str, list[CategoryReference]] = defaultdict(list)
    for ref in references:
        groups[ref.url].append(ref)
    return dict(groups)


def fetch_category(reference: CategoryReference) -> Category:
    if reference.url != category_url(reference.slug):
        raise SourceError("data", "invalid_category_reference")
    return parse_category(_download(reference.url), reference.slug)
