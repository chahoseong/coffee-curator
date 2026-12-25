"""Read Unspecialty JSON and interpret its collection references."""

import http.client
import json
import re
import socket
import ssl
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from email.utils import parsedate_to_datetime
from time import sleep as _sleep
from typing import IO, Literal, cast
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .models import (
    CoffeeComponent,
    CoffeeProduct,
    Curation,
    Origin,
    Roastery,
    RoastingProfile,
    SensoryProfile,
    Source,
)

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


# Transform interprets only the JSON already present in a verified snapshot.
_SINGLE = {"single-origin", "special-single"}
_BLENDS = {"blend", "unspecialty-blend"}
_NON_BEANS = {"goods", "easy"}
# Match the complete promotion, since special picks can reuse all four coffee slugs.
_EVENT = re.compile(r"^\[([^\](]+)(?:\([^)]*\))?\]\s*(.+)$")
_COUNTRIES = frozenset(
    [
        "Brazil",
        "Colombia",
        "Ecuador",
        "Ethiopia",
        "Guatemala",
        "Honduras",
        "India",
        "Kenya",
        "Mexico",
        "Nicaragua",
        "Panama",
        "Peru",
        "Tanzania",
        "Uganda",
        "Bolivia",
        "Burundi",
        "Rwanda",
        "Indonesia",
        "Vietnam",
        "Yemen",
        "China",
        "Malawi",
        "Zambia",
        "Thailand",
        "Myanmar",
        "Venezuela",
        "Cameroon",
        "Philippines",
    ]
) | {"El Salvador", "Costa Rica", "Papua New Guinea", "Dominican Republic"}


class ProductError(ValueError):
    """A field that prevents an unambiguous conversion to a coffee product."""

    def __init__(
        self,
        field: str,
        reason: str,
        value: object = None,
        *,
        component_index: int | None = None,
    ) -> None:
        super().__init__(reason)
        self.field = field
        self.reason = reason
        self.value = value
        self.component_index = component_index


def text_value(value: object, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or "\x00" in value:
        raise ProductError(field, "expected_text", value)
    return value.strip() or None


def required_text(value: object, field: str) -> str:
    text = text_value(value, field)
    if text is None:
        raise ProductError(field, "missing_text", value)
    return text


def select_roastery(source: dict[str, object]) -> Roastery | None:
    title = required_text(source.get("title"), "title")
    match = _EVENT.fullmatch(title)
    if not match:
        raise ProductError("title", "unrecognized_event", title)
    event = re.sub(r"\s+", "", match[1])
    event = re.sub(r"^\d{1,2}월", "", event).removeprefix("커피")
    if event == "스페셜월픽":
        return None
    if event not in {"월픽", "스몰월픽", "글로벌월픽"}:
        raise ProductError("title", "unrecognized_event", title)
    return Roastery(
        required_text(source.get("company"), "company"),
        required_text(match[2], "title"),
    )


def is_bean(category: str) -> bool:
    if category in _NON_BEANS:
        return False
    if category not in _SINGLE | _BLENDS:
        raise ProductError("category", "unrecognized_coffee_category", category)
    return True


def _absent(value: object) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _entries(detail: dict[str, object], field: str) -> list[object]:
    value = detail.get(field)
    if _absent(value):
        return []
    if not isinstance(value, list):
        raise ProductError(f"detail.{field}", "expected_array", value)
    return value


def _paragraphs(detail: dict[str, object], field: str) -> tuple[str, ...]:
    parts: list[str] = []
    for index, part in enumerate(_entries(detail, field)):
        if not isinstance(part, str) or "\x00" in part:
            raise ProductError(f"detail.{field}[{index}]", "expected_paragraph", part)
        if part.strip():
            parts.append(part)
    return tuple(parts)


def _fields(detail: dict[str, object], section: str) -> dict[str, str | int]:
    values: dict[str, str | int] = {}
    for index, item in enumerate(_entries(detail, section)):
        location = f"detail.{section}[{index}]"
        if not isinstance(item, dict):
            raise ProductError(location, "expected_object")
        label = required_text(item.get("label"), location + ".label")
        value = item.get("value")
        if _absent(value):
            continue
        if label in values:
            raise ProductError(location + ".label", "duplicate_label", label)
        if section == "gauges":
            if label not in {"산미", "바디감", "발효도"}:
                continue
            scale = item.get("max")
            if not _absent(scale) and scale != 5:
                raise ProductError(
                    location + ".max", "expected_five_point_scale", scale
                )
            if type(value) is not int or not 1 <= value <= 5:
                raise ProductError(
                    location + ".value", f"{label}:expected_integer_1_to_5", value
                )
            values[label] = value
        elif (spec := text_value(value, location + ".value")) is not None:
            values[label] = spec
    return values


def _terms(text: str | None) -> tuple[str, ...]:
    return (
        tuple(part.strip() for part in text.split(",") if part.strip()) if text else ()
    )


def _blend_component(text: str, label: str, index: int) -> CoffeeComponent:
    field = f"detail.specs.{label}"
    if not text.strip():
        raise ProductError(field, "empty_component", text, component_index=index)
    country = next(
        (c for c in _COUNTRIES if text == c or text.startswith(c + " ")), None
    )
    percentage = re.search(r"(?<![\d.+-])(\d+(?:\.\d+)?)\s*%\s*$", text)
    ratio = Decimal(percentage[1]) if percentage else None
    if (ratio is not None and ratio > 100) or (ratio is None and "%" in text):
        raise ProductError(field, "invalid_ratio", text, component_index=index)
    return CoffeeComponent(Origin(country) if country else None, text, ratio=ratio)


def _components(category: str, specs: dict[str, str]) -> tuple[CoffeeComponent, ...]:
    if category in _BLENDS:
        label = "블렌드 구성" if "블렌드 구성" in specs else "구성"
        composition = specs.get(label)
        if not composition:
            return ()
        parts = re.split(r"\s+/\s+|(?<=%)\s*/\s*", composition)
        return tuple(_blend_component(part, label, i) for i, part in enumerate(parts))
    origin = Origin(
        specs.get("국가"),
        specs.get("지역"),
        specs.get("농장"),
        specs.get("가공소(스테이션)"),
        specs.get("고도"),
    )
    varieties = _terms(specs.get("품종"))
    method = specs.get("가공 방식")
    if origin == Origin() and not (varieties or method):
        return ()
    return (
        CoffeeComponent(
            origin if origin != Origin() else None,
            varieties=varieties,
            processing_method=method,
        ),
    )


def _roasting(value: str | None) -> RoastingProfile | None:
    if not value:
        return None
    level = re.split(r"\s*(?:#|/|\()", value, maxsplit=1)[0].strip()
    number = re.search(r"#\s*(\d+(?:\.\d+)?)(?=\s|/|\(|$)", value)
    if number is None and (not level or "#" in value):
        raise ProductError(
            "detail.specs.로스팅", "invalid_roasting_specification", value
        )
    return RoastingProfile(level or None, Decimal(number[1]) if number else None)


def _decaf(product: dict[str, object], specs: dict[str, str]) -> bool | None:
    names = [
        text_value(product.get(k), k) or "" for k in ("title", "name", "nameEnglish")
    ]
    decaf_flag = specs.get("디카페인 여부", "").casefold()
    if decaf_flag in {"아니오", "아니요", "아님", "no", "false"}:
        return False
    if decaf_flag in {"예", "네", "yes", "true"}:
        return True
    explicit = " ".join([*names, specs.get("카페인", ""), decaf_flag])
    if re.search(
        r"비디카페인|일반 원두|non[- ]decaf(?:feinated)?\b",
        explicit,
        re.IGNORECASE,
    ):
        return False
    if re.search(r"디카페인|\bdecaf(?:feinated)?\b", explicit, re.IGNORECASE):
        return True
    return None


def coffee_product(
    source: Source, roastery: Roastery, product: dict[str, object]
) -> CoffeeProduct:
    category = required_text(product.get("category"), "category")
    name = text_value(product.get("title"), "title") or required_text(
        product.get("name"), "name"
    )
    detail = product.get("detail")
    if _absent(detail):
        detail = {}
    if not isinstance(detail, dict):
        raise ProductError("detail", "expected_object")
    specs = cast(dict[str, str], _fields(detail, "specs"))
    gauges = cast(dict[str, int], _fields(detail, "gauges"))
    notes = _terms(specs.get("컵 노트"))
    sensory = (
        SensoryProfile(
            notes, gauges.get("산미"), gauges.get("바디감"), gauges.get("발효도")
        )
        if notes or gauges
        else None
    )
    curation = Curation(
        _paragraphs(detail, "headline"),
        _paragraphs(detail, "description"),
        _paragraphs(detail, "story"),
    )
    return CoffeeProduct(
        source,
        roastery,
        name,
        category,
        _decaf(product, specs),
        _components(category, specs),
        sensory,
        _roasting(specs.get("로스팅")),
        curation
        if curation.headline or curation.description or curation.story
        else None,
    )
