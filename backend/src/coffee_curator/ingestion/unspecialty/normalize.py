"""Match, select, and normalize Unspecialty catalog and detail JSON into CoffeeProducts."""

import re
from dataclasses import dataclass, field
from decimal import Decimal
from typing import cast
from urllib.parse import parse_qs, urlsplit

from ..models import (
    CoffeeComponent,
    CoffeeProduct,
    Curation,
    Origin,
    Roastery,
    RoastingProfile,
    SensoryProfile,
    Source,
)

type Json = dict[str, object]
type ProductKey = tuple[int, str]

_SINGLE = {"single-origin", "special-single"}
_BLENDS = {"blend", "unspecialty-blend"}
_NON_BEANS = {"goods", "easy"}
_EVENT = re.compile(r"^\[([^\](]+)(?:\([^)]*\))?\]\s*(.+)$")
_COUNTRIES = frozenset(
    {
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
        "El Salvador",
        "Costa Rica",
        "Papua New Guinea",
        "Dominican Republic",
    }
)


class ProductError(ValueError):
    """A field that prevents unambiguous conversion to a CoffeeProduct."""

    def __init__(
        self,
        field_name: str,
        reason: str,
        value: object = None,
        *,
        component_index: int | None = None,
    ) -> None:
        super().__init__(reason)
        self.field = field_name
        self.reason = reason
        self.value = value
        self.component_index = component_index


@dataclass(frozen=True)
class NormalizationFailure:
    """Structured failure record for logs and AI-agent post-mortem JSONL reports."""

    stage: str
    kind: str
    reason: str
    path: str | None = None
    index: int | None = None
    product_no: int | None = None
    code: str | None = None
    name: str | None = None
    field: str | None = None
    value: object = None
    component_index: int | None = None


@dataclass(frozen=True)
class CatalogEntry:
    key: ProductKey
    source_index: int
    item_index: int
    source: Json
    item: Json
    category: str

    def to_source(self, snapshot_id: str, path: str, index: int, url: str) -> Source:
        number, code = self.key
        return Source(
            snapshot_id, path, index, url, number, code, page_url(self.source, number)
        )


@dataclass
class CatalogLinks:
    """Index catalog summaries by (productNo, code) and track matched/rejected keys."""

    entries: dict[ProductKey, CatalogEntry] = field(default_factory=dict)
    rejected: set[ProductKey] = field(default_factory=set)
    seen: set[ProductKey] = field(default_factory=set)

    def match(
        self, item: Json, slug: str, source_indices: set[int]
    ) -> CatalogEntry | None:
        key = _product_key(item, item)
        if key in self.seen:
            raise ProductError("code", "duplicate_detail_key", key[1])
        self.seen.add(key)
        if key in self.rejected:
            return None
        if key not in self.entries:
            raise ProductError("code", "missing_catalog_product", key[1])
        entry = self.entries[key]
        if entry.category != item.get("category") or entry.category != slug:
            raise ProductError(
                "category", "catalog_category_mismatch", item.get("category")
            )
        if entry.source_index not in source_indices:
            raise ProductError("productNo", "category_not_referenced_by_source", key[0])
        return entry

    def missing_details(self) -> list[NormalizationFailure]:
        problems: list[NormalizationFailure] = []
        for key in sorted(self.entries.keys() - self.seen):
            entry = self.entries[key]
            name = entry.item.get("name")
            problems.append(
                NormalizationFailure(
                    stage="link",
                    kind="data",
                    reason="missing_detail_product",
                    path="catalog.json",
                    index=entry.item_index,
                    product_no=key[0],
                    code=key[1],
                    name=name if isinstance(name, str) else None,
                )
            )
        return problems


def _objects(value: object, field_name: str) -> list[Json]:
    if not isinstance(value, list) or any(
        not isinstance(entry, dict) for entry in value
    ):
        raise ProductError(field_name, "expected_array_of_objects")
    return value


def detail_products(page: Json) -> list[Json]:
    return _objects(page.get("products"), "products")


def _product_key(source: Json, product: Json) -> ProductKey:
    number = source.get("productNo")
    if type(number) is not int or not 0 < number < 2**63:
        raise ProductError("productNo", "expected_positive_product_number", number)
    return number, required_text(product.get("code"), "code")


def index_catalog(catalog: Json, failures: list[NormalizationFailure]) -> CatalogLinks:
    links = CatalogLinks()
    for i, source in enumerate(_objects(catalog.get("sources"), "sources")):
        items = source.get("products")
        if not isinstance(items, list):
            raise ProductError(f"sources[{i}].products", "expected_array", items)
        for j, item in enumerate(items):
            key: ProductKey | None = None
            try:
                if not isinstance(item, dict):
                    raise ProductError("products", "expected_object", item)
                key = _product_key(source, item)
                if key in links.entries or key in links.rejected:
                    raise ProductError("code", "duplicate_catalog_key", key[1])
                links.entries[key] = CatalogEntry(
                    key,
                    i,
                    j,
                    source,
                    item,
                    required_text(item.get("category"), "category"),
                )
            except ProductError as error:
                if key is not None:
                    links.rejected.add(key)
                    links.entries.pop(key, None)
                summary = item if isinstance(item, dict) else {}
                pno = source.get("productNo")
                code = summary.get("code")
                name = summary.get("name")
                failures.append(
                    NormalizationFailure(
                        stage="catalog",
                        kind="data",
                        reason=error.reason,
                        path="catalog.json",
                        index=j,
                        product_no=pno if type(pno) is int else None,
                        code=code if isinstance(code, str) else None,
                        name=name if isinstance(name, str) else None,
                        field=error.field,
                        value=error.value,
                    )
                )
    return links


def text_value(value: object, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or "\x00" in value:
        raise ProductError(field_name, "expected_text", value)
    return value.strip() or None


def required_text(value: object, field_name: str) -> str:
    text = text_value(value, field_name)
    if text is None:
        raise ProductError(field_name, "missing_text", value)
    return text


def select_roastery(source: Json) -> Roastery | None:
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


def check_roastery(roastery: Roastery, known: dict[str, str], source: Json) -> None:
    if known.get(roastery.company, roastery.name) != roastery.name:
        raise ProductError(
            "company", "conflicting_roastery_names", source.get("company")
        )


def page_url(source: Json, number: int) -> str:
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


def _absent(value: object) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _entries(detail: Json, field_name: str) -> list[object]:
    value = detail.get(field_name)
    if _absent(value):
        return []
    if not isinstance(value, list):
        raise ProductError(f"detail.{field_name}", "expected_array", value)
    return value


def _paragraphs(detail: Json, field_name: str) -> tuple[str, ...]:
    parts: list[str] = []
    for index, part in enumerate(_entries(detail, field_name)):
        if not isinstance(part, str) or "\x00" in part:
            raise ProductError(
                f"detail.{field_name}[{index}]", "expected_paragraph", part
            )
        if part.strip():
            parts.append(part)
    return tuple(parts)


def _fields(detail: Json, section: str) -> dict[str, str | int]:
    values: dict[str, str | int] = {}
    for index, item in enumerate(_entries(detail, section)):
        location = f"detail.{section}[{index}]"
        if not isinstance(item, dict):
            raise ProductError(location, "expected_object")
        label = required_text(item.get("label"), f"{location}.label")
        value = item.get("value")
        if _absent(value):
            continue
        if label in values:
            raise ProductError(f"detail.{section}.{label}", "duplicate_label", label)
        if section == "gauges":
            if label not in {"산미", "바디감", "발효도"}:
                continue
            scale = item.get("max")
            if not _absent(scale) and scale != 5:
                raise ProductError(
                    f"detail.gauges.{label}.max", "expected_five_point_scale", scale
                )
            if type(value) is not int or not 1 <= value <= 5:
                raise ProductError(
                    f"detail.gauges.{label}",
                    f"{label}:expected_integer_1_to_5",
                    value,
                )
            values[label] = value
        elif (spec := text_value(value, f"detail.specs.{label}")) is not None:
            values[label] = spec
    return values


def _terms(text: str | None) -> tuple[str, ...]:
    return (
        tuple(part.strip() for part in text.split(",") if part.strip()) if text else ()
    )


def _blend_component(text: str, label: str, index: int) -> CoffeeComponent:
    field_name = f"detail.specs.{label}"
    if not text.strip():
        raise ProductError(field_name, "empty_component", text, component_index=index)
    country = next(
        (c for c in _COUNTRIES if text == c or text.startswith(c + " ")), None
    )
    percentage = re.search(r"(?<![\d.+-])(\d+(?:\.\d+)?)\s*%\s*$", text)
    ratio = Decimal(percentage[1]) if percentage else None
    if (ratio is not None and ratio > 100) or (ratio is None and "%" in text):
        raise ProductError(field_name, "invalid_ratio", text, component_index=index)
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


def _decaf(product: Json, specs: dict[str, str]) -> bool | None:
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
        r"비디카페인|일반 원두|non[- ]decaf(?:feinated)?\b", explicit, re.IGNORECASE
    ):
        return False
    if re.search(r"디카페인|\bdecaf(?:feinated)?\b", explicit, re.IGNORECASE):
        return True
    return None


def coffee_product(source: Source, roastery: Roastery, product: Json) -> CoffeeProduct:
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
