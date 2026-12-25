from decimal import Decimal

import pytest

from coffee_curator.ingestion import unspecialty as source
from coffee_curator.ingestion.models import (
    CoffeeProduct,
    Origin,
    Roastery,
    RoastingProfile,
    Source,
)


def normalize(category: str = "single-origin", **fields: object) -> CoffeeProduct:
    return source.coffee_product(
        Source(
            "snapshot",
            "categories/001.json",
            0,
            "https://example.test/beans",
            20,
            "no1",
            "https://example.test/page",
        ),
        Roastery("Roaster", "Roaster"),
        {"name": "Fallback", "category": category, **fields},
    )


@pytest.mark.parametrize(
    "event",
    ["월픽", "스몰 월픽", "글로벌 월픽", "12월 커피 월픽", "12월 커피 스몰월픽"],
)
def test_coffee_event_selects_roastery_without_promotion_or_dates(event: str) -> None:
    assert source.select_roastery(
        {"title": f"[{event} (12/1~12/31)] Blue Coffee", "company": "BLUE"}
    ) == Roastery("BLUE", "Blue Coffee")


def test_special_pick_can_reuse_coffee_categories_without_being_a_roastery() -> None:
    assert (
        source.select_roastery({"title": "[스페셜 월픽 (11/10~12/11)] Fruit"}) is None
    )


@pytest.mark.parametrize(
    "category", ["single-origin", "special-single", "blend", "unspecialty-blend"]
)
def test_coffee_categories_are_kept_even_when_only_svg_is_available(
    category: str,
) -> None:
    assert source.is_bean(category)
    product = normalize(category, title="   ", agtron=30, detail={"svgText": []})
    assert product.name == "Fallback"
    assert product.category == category
    assert product.is_decaffeinated is None
    assert product.components == ()
    assert product.sensory is None
    assert product.roasting is None
    assert product.curation is None


def test_origin_fields_gauges_and_paragraph_boundaries_survive_normalization() -> None:
    product = normalize(
        "special-single",
        name="#99 Coffee",
        title="#1 Selected",
        agtron=30,
        detail={
            "specs": [
                {"label": "가공소(스테이션)", "value": "Station"},
                {"label": "농장", "value": "Farm A, Parcel B"},
                {"label": "고도", "value": "2,400m+"},
                {"label": "품종", "value": "SL28, SL34"},
                {"label": "가공 방식", "value": "Washed (72 hours)"},
                {"label": "컵 노트", "value": "사과, 말린 과일, 사과"},
                {"label": "로스팅", "value": "Medium Light #104.5 / IMF RM6"},
            ],
            "gauges": [
                {"label": "발효도", "value": 1, "max": 5},
                {"label": "산미", "value": 5, "max": 5},
                {"label": "바디감", "value": 3, "max": 5},
            ],
            "headline": ["헤드라인"],
            "description": ["설명 1", "설명 2"],
            "story": ["소제목", "본문\n두 번째 줄", "다음 소제목", " 다음 문단 "],
        },
    )

    assert product.name == "#1 Selected"
    (component,) = product.components
    assert component.origin == Origin(
        None, None, "Farm A, Parcel B", "Station", "2,400m+"
    )
    assert component.varieties == ("SL28", "SL34")
    assert component.processing_method == "Washed (72 hours)"
    assert component.ratio is None
    assert product.roasting == RoastingProfile("Medium Light", Decimal("104.5"))
    assert product.sensory is not None
    assert product.sensory.cup_notes == ("사과", "말린 과일", "사과")
    assert (
        product.sensory.acidity,
        product.sensory.body,
        product.sensory.fermentation,
    ) == (5, 3, 1)
    assert product.curation is not None
    assert product.curation.headline == ("헤드라인",)
    assert product.curation.description == ("설명 1", "설명 2")
    assert product.curation.story == (
        "소제목",
        "본문\n두 번째 줄",
        "다음 소제목",
        " 다음 문단 ",
    )


@pytest.mark.parametrize("label", ["구성", "블렌드 구성"])
def test_blend_keeps_same_country_entries_and_only_explicit_component_ratios(
    label: str,
) -> None:
    parts = [
        "Costa Rica A Bourbon Washed 25.5%",
        "Costa Rica B Decaffeinated",
        "Unknown lot 74.5%",
    ]
    product = normalize(
        "blend", detail={"specs": [{"label": label, "value": " / ".join(parts)}]}
    )

    assert [c.composition_text for c in product.components] == parts
    assert [c.origin for c in product.components] == [
        Origin("Costa Rica"),
        Origin("Costa Rica"),
        None,
    ]
    assert [c.ratio for c in product.components] == [
        Decimal("25.5"),
        None,
        Decimal("74.5"),
    ]
    assert all(
        not c.varieties and c.processing_method is None for c in product.components
    )
    assert product.is_decaffeinated is None


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("디카페인 블렌드", True),
        ("House Decaffeinated", True),
        ("일반 원두", False),
        ("Light", None),
    ],
)
def test_decaf_requires_finished_product_evidence_and_roast_number_can_be_missing(
    title: str, expected: bool | None
) -> None:
    product = normalize(
        title=title,
        name="#91 product",
        agtron=30,
        detail={
            "story": ["다른 디카페인 상품 이야기"],
            "specs": [{"label": "로스팅", "value": "Light / IMF RM6"}],
        },
    )
    assert product.is_decaffeinated is expected
    assert product.roasting == RoastingProfile("Light", None)


@pytest.mark.parametrize("bad", [-1, 6, True, "3"])
def test_malformed_gauge_identifies_the_offending_value(bad: object) -> None:
    with pytest.raises(source.ProductError) as caught:
        normalize(detail={"gauges": [{"label": "산미", "value": bad, "max": 5}]})
    assert caught.value.field == "detail.gauges[0].value"
    assert caught.value.value == bad


def test_optional_roast_level_and_explicit_negative_decaf_survive_without_a_name_marker() -> (
    None
):
    product = normalize(
        detail={
            "specs": [
                {"label": "로스팅", "value": "#98.8"},
                {"label": "디카페인 여부", "value": "아니오"},
            ]
        }
    )
    assert product.roasting == RoastingProfile(None, Decimal("98.8"))
    assert product.is_decaffeinated is False


def test_anonymous_blend_composition_can_have_no_country_and_no_proportions() -> None:
    product = normalize(
        "blend",
        detail={
            "specs": [{"label": "블렌드 구성", "value": "Lot A Washed / Lot B Natural"}]
        },
    )
    assert [c.composition_text for c in product.components] == [
        "Lot A Washed",
        "Lot B Natural",
    ]
    assert all(c.ratio is None and c.origin is None for c in product.components)
