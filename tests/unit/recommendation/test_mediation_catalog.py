"""Unit tests for Curatorial Mediation catalog filtering, lexical matching, and URL binding."""

from decimal import Decimal

from coffee_curator.ingestion.models import (
    CoffeeComponent,
    CoffeeProduct,
    Curation,
    Origin,
    Roastery,
    RoastingProfile,
    SensoryProfile,
    Source,
)
from coffee_curator.recommendation.mediation.catalog import (
    find_reference_products,
    format_answer_with_sources,
    format_product_dossier,
    match_lexical,
    matches_hard_constraints,
    score_soft_preferences,
)
from coffee_curator.recommendation.mediation.models import (
    ProductConstraints,
    VerifiedProductLink,
)


def _bean(
    product_no: int,
    code: str,
    name: str,
    *,
    roastery: str = "스티머스 커피",
    category: str = "blend",
    is_decaffeinated: bool | None = None,
    roast_level: str | None = "Dark",
    agtron: Decimal | None = Decimal(65),
    acidity: int | None = 1,
    body: int | None = 4,
    fermentation: int | None = 1,
    cup_notes: tuple[str, ...] = ("다크 초콜릿", "헤이즐넛"),
    headline: tuple[str, ...] = ("깊고 진한 단맛이 길게 이어지는 블렌드",),
    description: tuple[str, ...] = (),
    story: tuple[str, ...] = (),
) -> CoffeeProduct:
    return CoffeeProduct(
        source=Source(
            snapshot_id="snap-1",
            path="categories/blend.json",
            index=product_no,
            url="https://api.unspecialty.com/ai/blend.json",
            product_no=product_no,
            code=code,
            page_url=f"https://unspecialty.com/products/{product_no}",
        ),
        roastery=Roastery(company=roastery.lower(), name=roastery),
        name=name,
        category=category,
        is_decaffeinated=is_decaffeinated,
        components=(
            CoffeeComponent(
                origin=Origin("Brazil", "Sul de Minas", None, None, "1100m"),
                composition_text=None,
                varieties=("Bourbon",),
                processing_method="Natural",
                ratio=Decimal(100),
            ),
        ),
        sensory=(
            SensoryProfile(cup_notes, acidity, body, fermentation)
            if any(x is not None for x in (acidity, body, fermentation)) or cup_notes
            else None
        ),
        roasting=(
            RoastingProfile(roast_level, agtron)
            if roast_level is not None or agtron is not None
            else None
        ),
        curation=(
            Curation(headline, description, story)
            if headline or description or story
            else None
        ),
    )


def test_hard_constraints_reject_unknown_or_missing_attributes() -> None:
    missing_roast_and_decaf = _bean(
        1269,
        "no1",
        "언스페셜티 블렌드",
        is_decaffeinated=None,
        roast_level=None,
        agtron=None,
        acidity=None,
        body=None,
        fermentation=None,
        cup_notes=(),
        headline=(),
    )

    ok_roast, reasons_roast = matches_hard_constraints(
        missing_roast_and_decaf, ProductConstraints(roast_levels=("Dark",))
    )
    assert not ok_roast
    assert "missing_roast_level" in reasons_roast

    ok_decaf, reasons_decaf = matches_hard_constraints(
        missing_roast_and_decaf, ProductConstraints(is_decaffeinated=True)
    )
    assert not ok_decaf
    assert "missing_decaf_status" in reasons_decaf

    ok_non_decaf, reasons_non_decaf = matches_hard_constraints(
        missing_roast_and_decaf, ProductConstraints(is_decaffeinated=False)
    )
    assert not ok_non_decaf
    assert "missing_decaf_status" in reasons_non_decaf

    ok_body, reasons_body = matches_hard_constraints(
        missing_roast_and_decaf, ProductConstraints(body_min=4)
    )
    assert not ok_body
    assert "missing_body" in reasons_body


def test_hard_constraints_enforce_exact_decaf_and_roast() -> None:
    decaf_med_dark = _bean(
        1148,
        "no17",
        "클라리멘토 디카페인",
        is_decaffeinated=True,
        roast_level="Medium Dark",
    )
    regular_dark = _bean(
        1245,
        "no6",
        "올드네이버",
        is_decaffeinated=None,
        roast_level="Dark",
    )

    assert matches_hard_constraints(
        decaf_med_dark, ProductConstraints(is_decaffeinated=True)
    )[0]
    assert not matches_hard_constraints(
        regular_dark, ProductConstraints(is_decaffeinated=True)
    )[0]
    assert matches_hard_constraints(
        regular_dark, ProductConstraints(roast_levels=("Dark",))
    )[0]
    assert not matches_hard_constraints(
        decaf_med_dark, ProductConstraints(roast_levels=("Dark",))
    )[0]


def test_soft_preferences_and_lexical_match_curation_story() -> None:
    christmas_bean = _bean(
        1245,
        "no2",
        "메리 캔디 케인: 트로피컬 크리스마스",
        roast_level="Light",
        acidity=4,
        body=2,
        cup_notes=("패션프루트", "박하사탕"),
        headline=("열대과일과 박하사탕 향미",),
        story=(
            "블렌드 기획 의도",
            "겨울의 크리스마스와 한여름의 크리스마스를 한 잔에 포개어 표현한 블렌드입니다.",
        ),
    )

    soft_score, matched_soft = score_soft_preferences(
        christmas_bean, ProductConstraints(roast_levels=("Light",), acidity_min=3)
    )
    assert soft_score > 0
    assert "roast=Light" in matched_soft
    assert "acidity=4" in matched_soft

    lex_score, matched_kws, matched_fields = match_lexical(
        christmas_bean, ("크리스마스", "기획 의도")
    )
    assert lex_score > 0
    assert "크리스마스" in matched_kws
    assert "기획 의도" in matched_kws
    assert "name" in matched_fields
    assert "story" in matched_fields


def test_find_reference_products_resolves_named_bean() -> None:
    old_neighbor = _bean(1245, "no6", "올드네이버")
    other = _bean(1148, "no14", "산토네그로")

    found = find_reference_products([old_neighbor, other], ["올드 네이버"])
    assert [p.name for p in found] == ["올드네이버"]


def test_dossier_preserves_full_story_and_answer_binds_verified_urls() -> None:
    bean = _bean(
        1245,
        "no6",
        "올드네이버",
        story=("이 커피를 선택한 이유", "깊고 진한 단맛이 오래 이어집니다."),
    )
    dossier = format_product_dossier(
        bean,
        role="constraint_match",
        matched_paths=("structured", "semantic"),
        selection_rationale="track=constraint_match",
    )
    assert "1245:no6" in dossier
    assert "깊고 진한 단맛이 오래 이어집니다." in dossier

    answer = format_answer_with_sources(
        "올드네이버를 추천합니다.",
        (
            VerifiedProductLink(
                product_id="1245:no6",
                name="올드네이버",
                roastery="스티머스 커피",
                decision="recommended",
                page_url="https://unspecialty.com/products/1245",
            ),
            VerifiedProductLink(
                product_id="1148:no15",
                name="누베그리스",
                roastery="클라리멘토",
                decision="alternative",
                page_url="https://unspecialty.com/products/1148",
            ),
        ),
    )
    assert "https://unspecialty.com/products/1245" in answer
    assert "[추천 상품] 올드네이버 (스티머스 커피)" in answer
    assert "[대안 상품] 누베그리스 (클라리멘토)" in answer
    assert (
        format_answer_with_sources("추가 정보가 필요합니다.", ())
        == "추가 정보가 필요합니다."
    )
