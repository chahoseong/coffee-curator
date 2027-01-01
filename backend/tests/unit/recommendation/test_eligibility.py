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
from coffee_curator.recommendation.search.planning import plan
from coffee_curator.understanding.fields import Conditions
from tests.fixtures.curation import (
    bean,
    catalog,
    claim,
    parsed,
)


def test_offers_require_a_listed_product_and_sellable_options_with_valid_prices() -> (
    None
):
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
    assert set(violations(replace(b, product=p), conditions)) == {
        "카페인 조건",
        "원천 큐레이션 없음",
        "로스팅",
        "산미",
        "바디감",
    }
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


@pytest.mark.parametrize(
    ("decaf", "expected"),
    [(None, {"11:1", "11:2", "11:3"}), (True, {"11:2"}), (False, {"11:3"})],
)
def test_explicit_caffeine_filter_excludes_unknown_values(
    decaf: bool | None, expected: set[str]
) -> None:
    items = catalog(bean(), bean(2, decaf=True), bean(3, decaf=False))
    request = plan(
        parsed(
            "100g 한 봉지", claim("required", conditions={"decaf": decaf, "grams": 100})
        ),
        items,
    )
    assert set(eligible(request, items).options) == expected


def test_mentioning_decaf_does_not_create_a_filter() -> None:
    items = catalog(bean(), bean(2, decaf=True), bean(3, decaf=False))
    request = plan(
        parsed("디카페인 여부는 무관", claim("permission", conditions={"decaf": True})),
        items,
    )
    assert request.conditions.decaf is None
    assert eligible(request, items).options.keys() == items.keys()


@pytest.mark.parametrize(
    ("limit", "grams"),
    [(18999, []), (19000, [100]), (21999, [100]), (22000, [100, 200])],
)
def test_per_200g_price_limit_is_inclusive_for_each_size(
    limit: int, grams: list[int]
) -> None:
    matches = matching_offers(bean(), Conditions(per_grams=200, max_price=limit))
    assert [o.grams for o in matches] == grams


@pytest.mark.parametrize(
    ("acidity", "body", "reasons"), [(2, 3, []), (1, 3, ["산미"]), (2, 4, ["바디감"])]
)
def test_sensory_thresholds_are_inclusive(
    acidity: int, body: int, reasons: list[str]
) -> None:
    assert (
        violations(bean(body=3), Conditions(acidity_max=acidity, body_min=body))
        == reasons
    )
