from dataclasses import replace

import pytest

from coffee_curator.catalog.repository import offers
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


def test_filter_by_role_not_by_surface_words() -> None:
    items = catalog(bean(), bean(2, decaf=False))
    soft = parsed("디카페인 제외", claim("means", conditions={"decaf": False}))
    hard = parsed("고소하게", claim("required", conditions={"decaf": False}))
    assert len(eligible(plan(soft, items), items).options) == 2
    assert list(eligible(plan(hard, items), items).options) == ["11:2"]


def test_resolve_ambiguous_reference_without_guessing() -> None:
    first = bean(1, name="봄 블렌드")
    second = bean(2, name="봄 블렌드 라이트")
    items = catalog(first, second)
    assert resolve("봄블렌드", items) == first
    assert resolve("블렌드", items) is None
    assert plan(parsed("그런 맛", target("외부원두")), items).clarification


def test_unit_identity_is_separate_from_product_identity() -> None:
    from coffee_curator.ingestion.documents import build_units

    (doc,) = build_units(bean().product)
    other = replace(doc, unit="story:2")
    assert doc.id != other.id and doc.unit_id != other.unit_id
    assert (doc.product_no, doc.code) == (other.product_no, other.code)
