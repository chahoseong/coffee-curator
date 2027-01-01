from dataclasses import replace
from decimal import Decimal

from coffee_curator.ingestion import models as m
from coffee_curator.ingestion.documents import build, build_units


def bean() -> m.CoffeeProduct:
    return m.CoffeeProduct(
        m.Source(
            "batch-1",
            "categories/001.json",
            3,
            "https://example.org/data",
            11,
            "lot-9",
            "https://example.org/page",
        ),
        m.Roastery("internal-company", "Example Roaster"),
        "House",
        "single-origin",
        None,
        (),
        None,
        None,
        None,
    )


def test_sparse_product_keeps_known_facts_and_separates_provenance_from_text() -> None:
    doc = build(bean())
    assert (doc.product_no, doc.code, doc.snapshot_id, doc.page_url) == (
        11,
        "lot-9",
        "batch-1",
        "https://example.org/page",
    )
    assert doc.text.splitlines() == [
        "상품명: House",
        "로스터리: Example Roaster",
        "원두 유형: 싱글 오리진",
        "카테고리: single-origin",
    ]


def test_sales_number_and_code_together_identify_a_product_across_rebuilds() -> None:
    doc = build(bean())
    assert replace(doc, snapshot_id="batch-2", text="new").id == doc.id
    assert replace(doc, product_no=12).id != doc.id
    assert replace(doc, code="lot-10").id != doc.id


def test_each_lot_retains_its_origin_varieties_method_and_explicit_percentage() -> None:
    component = m.CoffeeComponent(
        m.Origin("Peru", "Cusco", "Example", "Mill", "1700 m"),
        varieties=("A", "B"),
        processing_method="Natural",
        ratio=Decimal("30.5"),
    )
    product = replace(
        bean(),
        components=(component,),
        is_decaffeinated=False,
        sensory=m.SensoryProfile(("Peach", "Peach"), 1, 5, 2),
        roasting=m.RoastingProfile("Light", Decimal("98.50")),
    )

    text = build(product).text

    assert (
        "국가: Peru / 지역: Cusco / 농장: Example / 가공소: Mill / 재배 고도: 1700 m / 품종: A, B / 가공 방식: Natural / 배합 비율: 30.5%"
        in text
    )
    assert "디카페인: 아니오" in text
    assert "컵 노트: Peach, Peach\n산미: 1/5\n바디감: 5/5\n발효도: 2/5" in text
    assert "로스팅 단계: Light\n아그트론 넘버: 98.50" in text


def test_blend_preserves_each_lot_and_every_curation_paragraph_in_order() -> None:
    product = replace(
        bean(),
        category="blend",
        components=(
            m.CoffeeComponent(m.Origin("Brazil"), "Brazil A 65%", ratio=Decimal(65)),
            m.CoffeeComponent(m.Origin("Brazil"), "Brazil B 35%", ratio=Decimal(35)),
        ),
        curation=m.Curation(
            ("Heading",),
            (" Paragraph one ", "Paragraph two"),
            ("Part 1", "Line A\nLine B", "Part 2", "Ending"),
        ),
    )

    text = build(product).text

    assert "구성 원료 1: Brazil A 65%\n구성 원료 2: Brazil B 35%" in text
    assert text.endswith(
        "소개 문구:\nHeading\n\n상품 설명:\n Paragraph one \nParagraph two\n\n스토리:\nPart 1\nLine A\nLine B\nPart 2\nEnding"
    )


def test_unit_identity_is_separate_from_product_identity() -> None:
    (doc,) = build_units(bean())
    other = replace(doc, unit="story:2")
    assert doc.id != other.id and doc.unit_id != other.unit_id
    assert (doc.product_no, doc.code) == (other.product_no, other.code)
