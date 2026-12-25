from decimal import Decimal

import pytest

from coffee_curator.ingestion.models import (
    CoffeeProduct,
    Origin,
    Roastery,
    RoastingProfile,
    Source,
)
from coffee_curator.ingestion.unspecialty import normalize


def to_product(category: str = "single-origin", **fields: object) -> CoffeeProduct:
    return normalize.coffee_product(
        Source(
            snapshot_id="snapshot",
            path="categories/001.json",
            index=0,
            url="https://example.test/beans",
            product_no=20,
            code="no1",
            page_url="https://example.test/page",
        ),
        Roastery("Roaster", "Roaster"),
        {"name": "Fallback", "category": category, **fields},
    )


@pytest.mark.parametrize("event", ["월픽", "스몰 월픽", "글로벌 월픽"])
def test_coffee_events_select_the_seller_as_a_roastery(event: str) -> None:
    listing: dict[str, object] = {
        "title": f"[{event}] 예시 로스터리",
        "company": "EXAMPLE",
    }

    assert normalize.select_roastery(listing) == Roastery("EXAMPLE", "예시 로스터리")


def test_special_pick_excludes_the_seller() -> None:
    listing: dict[str, object] = {
        "title": "[스페셜 월픽] 예시 로스터리",
        "company": "EXAMPLE",
    }

    assert normalize.select_roastery(listing) is None


@pytest.mark.parametrize(
    "title",
    [
        "[12월 커피 월픽 (12/1~12/31)] 예시 로스터리",
        "[12월 커피 스몰월픽 (12/18~12/31)] 예시 로스터리",
        "[3월 커피 월픽 (3/1~3/31)] 예시 로스터리",
        "[7월 커피 스몰월픽 (7/5~7/20)] 예시 로스터리",
        "[글로벌 월픽 (12/24~12/30)] 예시 로스터리",
    ],
)
def test_promotion_and_sale_period_are_removed_from_the_roastery_name(
    title: str,
) -> None:
    listing: dict[str, object] = {"title": title, "company": "EXAMPLE"}

    assert normalize.select_roastery(listing) == Roastery("EXAMPLE", "예시 로스터리")


@pytest.mark.parametrize(
    "category", ["single-origin", "special-single", "blend", "unspecialty-blend"]
)
def test_both_single_origin_and_both_blend_categories_are_beans(category: str) -> None:
    assert normalize.is_bean(category)


@pytest.mark.parametrize(
    "category", ["single-origin", "special-single", "blend", "unspecialty-blend"]
)
def test_svg_only_products_retain_category_and_leave_unreported_profiles_unknown(
    category: str,
) -> None:
    product = to_product(category, agtron=30, detail={"svgText": []})
    assert product.category == category
    assert product.is_decaffeinated is None
    assert product.components == ()
    assert product.sensory is None
    assert product.roasting is None
    assert product.curation is None


@pytest.mark.parametrize(
    ("title", "expected"),
    [("#1 Selected", "#1 Selected"), ("   ", "#99 Coffee")],
    ids=["detail-title-wins", "blank-title-uses-name"],
)
def test_display_name_prefers_a_nonblank_detail_title(
    title: str, expected: str
) -> None:
    assert to_product(name="#99 Coffee", title=title).name == expected


def test_single_origin_keeps_farm_and_station_with_their_varieties_and_method() -> None:
    product = to_product(
        "special-single",
        detail={
            "specs": [
                {"label": "가공소(스테이션)", "value": "Station"},
                {"label": "농장", "value": "Farm A, Parcel B"},
                {"label": "고도", "value": "2,400m+"},
                {"label": "품종", "value": "SL28, SL34"},
                {"label": "가공 방식", "value": "Washed (72 hours)"},
            ]
        },
    )

    (component,) = product.components
    assert component.origin == Origin(
        None, None, "Farm A, Parcel B", "Station", "2,400m+"
    )
    assert component.varieties == ("SL28", "SL34")
    assert component.processing_method == "Washed (72 hours)"
    assert component.ratio is None


def test_cup_notes_keep_the_original_order_and_repeated_expressions() -> None:
    product = to_product(
        detail={"specs": [{"label": "컵 노트", "value": "사과, 말린 과일, 사과"}]}
    )

    assert product.sensory is not None
    assert product.sensory.cup_notes == ("사과", "말린 과일", "사과")


def test_five_point_gauges_follow_their_labels_regardless_of_display_order() -> None:
    product = to_product(
        detail={
            "gauges": [
                {"label": "발효도", "value": 1, "max": 5},
                {"label": "산미", "value": 5, "max": 5},
                {"label": "바디감", "value": 3, "max": 5},
            ],
        }
    )

    assert product.sensory is not None
    assert (
        product.sensory.acidity,
        product.sensory.body,
        product.sensory.fermentation,
    ) == (5, 3, 1)


def test_curation_keeps_headings_paragraphs_line_breaks_and_spacing_in_order() -> None:
    product = to_product(
        detail={
            "headline": ["헤드라인"],
            "description": ["설명 1", "설명 2"],
            "story": ["소제목", "본문\n두 번째 줄", "다음 소제목", " 다음 문단 "],
        }
    )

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
    product = to_product(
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


def test_one_decaffeinated_ingredient_does_not_establish_the_blends_decaf_status() -> (
    None
):
    product = to_product(
        "blend",
        detail={
            "specs": [
                {"label": "구성", "value": "Costa Rica A Decaffeinated / Costa Rica B"}
            ]
        },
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
def test_decaf_status_requires_evidence_about_the_finished_coffee(
    title: str, expected: bool | None
) -> None:
    product = to_product(
        title=title,
        name="#91 product",
        detail={"story": ["다른 디카페인 상품 이야기"]},
    )
    assert product.is_decaffeinated is expected


def test_explicit_negative_decaf_status_does_not_require_a_name_marker() -> None:
    product = to_product(
        detail={"specs": [{"label": "디카페인 여부", "value": "아니오"}]}
    )
    assert product.is_decaffeinated is False


@pytest.mark.parametrize("detail", ["  ", {"specs": "", "gauges": "  ", "story": "\n"}])
def test_blank_optional_sections_leave_the_product_without_profiles(
    detail: object,
) -> None:
    product = to_product(detail=detail)
    assert product.components == ()
    assert product.curation is None
    assert product.sensory is None
    assert product.roasting is None


@pytest.mark.parametrize("value", [None, "", "  "])
def test_an_absent_score_omits_the_gauge_even_if_the_scale_is_wrong(
    value: object,
) -> None:
    product = to_product(
        detail={"gauges": [{"label": "산미", "value": value, "max": 6}]}
    )
    assert product.sensory is None


def test_a_reported_score_requires_a_five_point_scale() -> None:
    with pytest.raises(normalize.ProductError) as caught:
        to_product(detail={"gauges": [{"label": "산미", "value": 3, "max": 6}]})

    assert caught.value.field == "detail.gauges.산미.max"
    assert caught.value.value == 6


def test_a_blank_optional_scale_uses_the_default_five_point_scale() -> None:
    product = to_product(detail={"gauges": [{"label": "산미", "value": 5, "max": " "}]})
    assert product.sensory is not None
    assert product.sensory.acidity == 5


def test_blank_paragraphs_do_not_create_curation_or_change_meaningful_text() -> None:
    empty = to_product(detail={"story": [" ", "\n"]})
    mixed = to_product(detail={"description": ["", " First ", "  ", "Second"]})

    assert empty.curation is None
    assert mixed.curation is not None
    assert mixed.curation.description == (" First ", "Second")


def test_blank_composition_leaves_the_blend_without_components() -> None:
    product = to_product("blend", detail={"specs": [{"label": "구성", "value": "  "}]})
    assert product.components == ()


@pytest.mark.parametrize("label", ["블렌드 구성", "구성"])
def test_a_trailing_separator_must_not_create_an_empty_blend_component(
    label: str,
) -> None:
    with pytest.raises(normalize.ProductError) as caught:
        to_product(
            "blend", detail={"specs": [{"label": label, "value": "Lot A 50% /"}]}
        )

    assert caught.value.reason == "empty_component"
    assert caught.value.component_index == 1


@pytest.mark.parametrize("value", ["Lot A 101%", "Lot A -1%", "Lot A unknown%"])
def test_invalid_ratios_identify_the_failing_component(value: str) -> None:
    with pytest.raises(normalize.ProductError) as caught:
        to_product(
            "blend",
            detail={"specs": [{"label": "구성", "value": f"Lot B 20% / {value}"}]},
        )

    assert caught.value.reason == "invalid_ratio"
    assert caught.value.component_index == 1
    assert caught.value.value == value


@pytest.mark.parametrize("bad", [-1, 6, True, "3"])
def test_malformed_gauge_identifies_the_offending_value(bad: object) -> None:
    with pytest.raises(normalize.ProductError) as caught:
        to_product(detail={"gauges": [{"label": "산미", "value": bad, "max": 5}]})
    assert caught.value.field == "detail.gauges.산미"
    assert caught.value.value == bad


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        (
            "Medium Light #104.5 / IMF RM6",
            RoastingProfile("Medium Light", Decimal("104.5")),
        ),
        ("Light / IMF RM6", RoastingProfile("Light", None)),
        ("#98.8", RoastingProfile(None, Decimal("98.8"))),
    ],
    ids=["decimal-number", "level-only", "number-only"],
)
def test_roast_level_and_agtron_come_only_from_the_roasting_spec(
    spec: str, expected: RoastingProfile
) -> None:
    product = to_product(
        title="#1 Selected",
        agtron=30,
        detail={"specs": [{"label": "로스팅", "value": spec}]},
    )
    assert product.roasting == expected


def test_anonymous_blend_composition_can_have_no_country_and_no_proportions() -> None:
    product = to_product(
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
