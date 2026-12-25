"""Select and normalize Unspecialty listings and detail records offline."""

import re
from decimal import Decimal
from typing import Literal, cast
from urllib.parse import parse_qs, urlsplit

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
        owner: Literal["listing", "summary", "detail"] = "detail",
        label: str | None = None,
        component_index: int | None = None,
    ) -> None:
        super().__init__(reason)
        self.field = field
        self.reason = reason
        self.value = value
        self.owner = owner
        self.label = label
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


def _listing_text(value: object, field: str) -> str:
    try:
        return required_text(value, field)
    except ProductError as error:
        error.owner = "listing"
        raise


def select_roastery(source: dict[str, object]) -> Roastery | None:
    title = _listing_text(source.get("title"), "title")
    match = _EVENT.fullmatch(title)
    if not match:
        raise ProductError("title", "unrecognized_event", title, owner="listing")
    event = re.sub(r"\s+", "", match[1])
    event = re.sub(r"^\d{1,2}월", "", event).removeprefix("커피")
    if event == "스페셜월픽":
        return None
    if event not in {"월픽", "스몰월픽", "글로벌월픽"}:
        raise ProductError("title", "unrecognized_event", title, owner="listing")
    return Roastery(
        _listing_text(source.get("company"), "company"),
        _listing_text(match[2], "title"),
    )


def is_bean(category: str) -> bool:
    if category in _NON_BEANS:
        return False
    if category not in _SINGLE | _BLENDS:
        raise ProductError(
            "category", "unrecognized_coffee_category", category, owner="summary"
        )
    return True


def check_roastery(
    roastery: Roastery, known: dict[str, str], source: dict[str, object]
) -> None:
    if known.get(roastery.company, roastery.name) != roastery.name:
        raise ProductError(
            "company",
            "conflicting_roastery_names",
            source.get("company"),
            owner="listing",
        )


def page_url(source: dict[str, object], number: int) -> str:
    url = _listing_text(source.get("pageUrl"), "pageUrl")
    try:
        page = urlsplit(url)
    except ValueError as error:
        raise ProductError(
            "pageUrl", "invalid_product_page", url, owner="listing"
        ) from error
    if (
        page.scheme != "https"
        or page.netloc != "unspecialty.com"
        or parse_qs(page.query).get("product_no") != [str(number)]
    ):
        raise ProductError("pageUrl", "invalid_product_page", url, owner="listing")
    return url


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


def _fields(
    detail: dict[str, object], section: str, *, positions: dict[str, int] | None = None
) -> dict[str, str | int]:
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
            if positions is not None:
                positions[label] = index
    return values


def _terms(text: str | None) -> tuple[str, ...]:
    return (
        tuple(part.strip() for part in text.split(",") if part.strip()) if text else ()
    )


def _blend_component(text: str, label: str, index: int) -> CoffeeComponent:
    field = f"detail.specs.{label}"
    if not text.strip():
        raise ProductError(
            field, "empty_component", text, label=label, component_index=index
        )
    country = next(
        (c for c in _COUNTRIES if text == c or text.startswith(c + " ")), None
    )
    percentage = re.search(r"(?<![\d.+-])(\d+(?:\.\d+)?)\s*%\s*$", text)
    ratio = Decimal(percentage[1]) if percentage else None
    if (ratio is not None and ratio > 100) or (ratio is None and "%" in text):
        raise ProductError(
            field, "invalid_ratio", text, label=label, component_index=index
        )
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
            "detail.specs.로스팅",
            "invalid_roasting_specification",
            value,
            label="로스팅",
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
    positions: dict[str, int] = {}
    specs = cast(dict[str, str], _fields(detail, "specs", positions=positions))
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
    decaf = _decaf(product, specs)
    try:
        components = _components(category, specs)
        roasting = _roasting(specs.get("로스팅"))
    except ProductError as error:
        if error.label is not None:
            error.field = f"detail.specs[{positions[error.label]}].value"
        raise
    return CoffeeProduct(
        source,
        roastery,
        name,
        category,
        decaf,
        components,
        sensory,
        roasting,
        curation
        if curation.headline or curation.description or curation.story
        else None,
    )
