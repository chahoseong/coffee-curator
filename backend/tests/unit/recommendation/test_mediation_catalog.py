from dataclasses import replace

import pytest

from coffee_curator.catalog.repository import offers
from coffee_curator.ingestion.models import CoffeeComponent, Origin, Roastery
from coffee_curator.recommendation.search.eligibility import (
    eligible,
    matching_offers,
    no_match,
    violations,
)
from coffee_curator.recommendation.search.planning import plan, resolve
from coffee_curator.understanding.fields import Conditions
from tests.fixtures.curation import (
    bean,
    catalog,
    claim,
    parsed,
    target,
)


def test_offer_requires_both_product_status_and_same_variant() -> None:
    v = {"option": "1kg", "price": 49000, "available": True, "selling": True}
    av = {
        "listed": True,
        "available": True,
        "variants": [v, {**v, "available": False}, {**v, "selling": False}],
    }
    result = offers(av)
    assert len(result) == 1 and result[0].grams == 1000
    assert not offers({**av, "available": False})
    assert not offers({**av, "listed": False})
    with pytest.raises(ValueError):
        offers({**av, "variants": [{**v, "price": True}]})


def test_do_not_mix_price_and_weight_or_assume_a_unit_price() -> None:
    b = bean()
    assert not matching_offers(b, Conditions(grams=200, max_price=20000))
    assert [
        o.grams for o in matching_offers(b, Conditions(per_grams=200, max_price=20000))
    ] == [100]
    assert [
        o.grams for o in matching_offers(b, Conditions(grams=200, max_price=22000))
    ] == [200]
    assert not matching_offers(b, Conditions(grams=500))


def test_suggest_only_checked_alternative_size() -> None:
    items = catalog(bean())
    req = plan(
        parsed(
            "150g 한 봉지에 만원",
            claim("required", conditions={"grams": 150, "max_price": 10000}),
        ),
        items,
    )
    scope = eligible(req, items)
    assert not scope.options
    message = no_match(req, scope, items)
    assert "100g" in message and "200g" not in message


def test_no_missing_data_can_satisfy_required_attribute() -> None:
    b = bean()
    p = replace(b.product, sensory=None, roasting=None, curation=None)
    conditions = Conditions(decaf=False, acidity_max=2, body_min=3, roast=["Dark"])
    assert len(violations(replace(b, product=p), conditions)) == 5
    assert not violations(bean(decaf=False), conditions)
    assert violations(bean(decaf=True), conditions)


def test_required_attributes_match_whole_terms_on_one_component() -> None:
    item = bean()
    product = replace(
        item.product,
        roastery=Roastery("STEAMERS", "스티머스 커피"),
        components=(
            CoffeeComponent(
                Origin("Costa Rica"),
                varieties=("Pink Bourbon", "SL28"),
                processing_method="Double Anaerobic Natural",
            ),
            CoffeeComponent(Origin("Kenya"), processing_method="Washed"),
        ),
    )
    item = replace(item, product=product)
    assert not violations(
        item,
        Conditions(
            country="CostaRica",
            process="anaerobic natural",
            variety="Bourbon",
            roaster="스티머스",
        ),
    )
    assert not violations(item, Conditions(process="Natural", variety="SL-28"))
    for condition in (
        Conditions(process="Aerobic"),
        Conditions(country="Rica"),
        Conditions(variety="SL2"),
        Conditions(variety="Bourbon SL28"),
        Conditions(roaster="티머스"),
        Conditions(roaster="STEAM"),
        Conditions(country="Kenya", process="Natural"),
    ):
        assert violations(item, condition), condition


def test_filter_by_role_not_by_surface_words() -> None:
    items = catalog(bean(), bean(2, decaf=False))
    soft = parsed("디카페인 제외", claim("means", conditions={"decaf": False}))
    hard = parsed("고소하게", claim("required", conditions={"decaf": False}))
    assert len(eligible(plan(soft, items), items).options) == 2
    assert list(eligible(plan(hard, items), items).options) == ["11:2"]


def test_reference_requires_a_unique_full_name_and_consistent_roaster() -> None:
    item = bean(name="플레이어")
    item = replace(
        item,
        english="Player",
        product=replace(item.product, roastery=Roastery("STEAMERS", "스티머스 커피")),
    )
    items = catalog(item)
    for name in (
        "플레이어",
        "Player",
        item.sale_name,
        "스티머스 플레이어",
        "스티머스 커피 플레이어",
    ):
        assert resolve(name, items) == item
    for name in (
        "플레이",
        "플레이어 라이트",
        "가상의 원두 플레이어 실버",
        "클라리멘토 플레이어",
    ):
        assert resolve(name, items) is None
    other = bean(2, name="플레이어")
    items = catalog(item, other)
    assert resolve("플레이어", items) is None
    assert resolve("스티머스 플레이어", items) == item
    reference = {**target("플레이어"), "conditions": {"roaster": "클라리멘토"}}
    request = plan(parsed("스티머스 플레이어", reference), catalog(item))
    assert request.reference is None and request.clarification


def test_resolve_ambiguous_reference_without_guessing() -> None:
    first = bean(1, name="봄 블렌드")
    second = bean(2, name="봄 블렌드 라이트")
    items = catalog(first, second)
    assert resolve("봄블렌드", items) == first
    assert resolve("블렌드", items) is None
    numbered = bean(3, name="#12 케냐 니에리 워시드")
    assert resolve("케냐 니에리 워시드", catalog(numbered)) == numbered
    assert plan(parsed("그런 맛", target("외부원두")), items).clarification


def test_unit_identity_is_separate_from_product_identity() -> None:
    from coffee_curator.ingestion.documents import build_units

    (doc,) = build_units(bean().product)
    other = replace(doc, unit="story:2")
    assert doc.id != other.id and doc.unit_id != other.unit_id
    assert (doc.product_no, doc.code) == (other.product_no, other.code)
