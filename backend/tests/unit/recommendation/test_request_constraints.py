"""Exercise the boundary between a parsed intent, retrieval and the final cards."""

import json
from pathlib import Path

import pytest

from coffee_curator.recommendation.models import RecommendationError
from coffee_curator.recommendation.search.eligibility import eligible
from coffee_curator.recommendation.search.planning import plan
from coffee_curator.recommendation.search.service import SearchConfig
from coffee_curator.tracing import Trace
from coffee_curator.understanding.intent import Conditions, Intent
from tests.fixtures.curation import FakeHub, bean, catalog, choice, draft


@pytest.mark.parametrize(
    ("query", "decaf"),
    [
        ("디카 페인 원두만 추천해줘.", True),
        ("카 페 인을 뺀 커피만 골라줘", True),
        ("DE-CAF 블렌드가 필요해요", True),
        ("디 카 페 인은 빼 주세요", False),
        ("일반 원두만 찾고 있어요", False),
    ],
)
def test_caffeine_constraint_reaches_cards(
    query: str, decaf: bool, tmp_path: Path
) -> None:
    items = catalog(bean(1, decaf=decaf), bean(2, decaf=not decaf), bean(3))
    hub = FakeHub({"conditions": {"decaf": decaf}}, draft())
    trace = Trace(directory=tmp_path)
    result = hub.pipeline(items).recommend(query, trace)

    assert trace.data["resolved_conditions"] == {"decaf": decaf}
    assert trace.data["search"]["eligible"] == ["11:1"]
    payload = json.loads(hub.calls[1])
    assert payload["intent"]["conditions"]["decaf"] is decaf
    assert [c["name"] for c in payload["candidates"]] == [items["11:1"].sale_name]
    assert [card.product.id for card in result.cards] == ["11:1"]


@pytest.mark.parametrize("decaf", [None, False, True])
def test_no_caffeine_requirement_without_user_evidence(decaf: bool | None) -> None:
    items = catalog(bean(), bean(2, decaf=True), bean(3, decaf=False))
    intent = Intent(conditions=Conditions(decaf=decaf, grams=100))
    request = plan("우유에 넣을 고소한 원두 100g", intent, items)
    assert request.intent.conditions == Conditions(grams=100)
    assert eligible(request, items).options.keys() == items.keys()


def test_mentioning_decaf_does_not_create_a_filter() -> None:
    items = catalog(bean(), bean(2, decaf=True), bean(3, decaf=False))
    request = plan(
        "디카페인 여부는 무관해요. 100g 한 봉지",
        Intent(conditions=Conditions(grams=100)),
        items,
    )
    assert request.intent.conditions.decaf is None
    assert eligible(request, items).options.keys() == items.keys()


def test_no_relaxation_when_decaf_is_unavailable(tmp_path: Path) -> None:
    hub = FakeHub({"conditions": {"decaf": True}})
    result = hub.pipeline(catalog(bean(), bean(2, decaf=False))).recommend(
        "디카 페인으로만 부탁해요", Trace(directory=tmp_path)
    )
    assert result.mode == "none" and not result.cards and len(hub.calls) == 1


@pytest.mark.parametrize(
    ("query", "exclude"),
    [
        ("플레이어도 포함해서 비슷한 원두 두 가지 추천해줘.", False),
        ("플레이어와 다른 원두도 함께 넣어서 비교해 줘", False),
        ("플레이어 말고 비슷한 원두를 골라 줘", True),
    ],
)
def test_explicit_reference_policy_survives_comparison(
    query: str, exclude: bool
) -> None:
    items = catalog(bean(name="플레이어"), bean(2))
    request = plan(
        query, Intent(reference="플레이어", exclude_reference=exclude), items
    )
    assert request.reference == items["11:1"]
    assert request.intent.exclude_reference is exclude
    assert ("11:1" in eligible(request, items).options) is not exclude


@pytest.mark.parametrize(
    ("query", "exclude"),
    [
        ("달맞이도 포함해서 다른 커피와 비교해 줘", False),
        ("달맞이 말고 우유에 넣어 마실 다른 원두를 골라 줘", True),
        ("전에 달맞이를 마셨는데 비슷한 원두가 궁금해요", True),
    ],
)
def test_recover_missing_reference_without_confusing_inclusion(
    query: str, exclude: bool
) -> None:
    items = catalog(bean(name="달맞이"), bean(2))
    request = plan(query, Intent(exclude_reference=False), items)
    assert request.reference == items["11:1"]
    assert request.intent.exclude_reference is exclude


def test_requested_reference_survives_candidate_limit_and_mediation(
    tmp_path: Path,
) -> None:
    # The reference ranks last for the requested flavour and the fake vector search.
    items = catalog(bean(), bean(2), bean(3, name="달맞이", story="포근한 단맛"))
    hub = FakeHub(
        {
            "reference": "달맞이",
            "exclude_reference": False,
            "goals": [{"keywords": ["초콜릿"]}],
        },
        draft(choice(), {**choice("11:3"), "name": "달맞이"}),
    )
    app = hub.pipeline(items)
    app.config = SearchConfig(limit=2)
    trace = Trace(directory=tmp_path)
    result = app.recommend(
        "달맞이도 포함해서 비슷한 초콜릿 풍미의 원두를 골라줘", trace
    )

    assert trace.data["search"]["rankings"][0][-1] == "11:3"
    assert set(trace.data["search"]["selected"]) == {"11:1", "11:3"}
    assert json.loads(hub.calls[1])["intent"]["exclude_reference"] is False
    assert {card.product.id for card in result.cards} == {"11:1", "11:3"}


def test_reference_must_fit_the_existing_budget(tmp_path: Path) -> None:
    items = catalog(bean(), bean(2, name="달맞이", story="긴 원문" * 500))
    hub = FakeHub({"reference": "달맞이", "exclude_reference": False})
    app = hub.pipeline(items)
    app.config = SearchConfig(max_chars=500, semantic=False)
    with pytest.raises(RecommendationError, match="requested_reference_too_large"):
        app.recommend("달맞이도 포함해 줘", Trace(directory=tmp_path))
    assert len(hub.calls) == 1


def test_missing_requested_card_cannot_pass_as_a_success(tmp_path: Path) -> None:
    items = catalog(bean(), bean(2, name="달맞이"))
    hub = FakeHub({"reference": "달맞이", "exclude_reference": False}, draft())
    with pytest.raises(ValueError, match="missing_requested_reference"):
        hub.pipeline(items).recommend("달맞이도 포함해 줘", Trace(directory=tmp_path))


@pytest.mark.parametrize(
    ("available", "decaf"), [(False, True), (True, False), (True, None)]
)
def test_reference_inclusion_cannot_override_eligibility(
    available: bool, decaf: bool | None, tmp_path: Path
) -> None:
    items = catalog(
        bean(decaf=True), bean(2, name="달맞이", available=available, decaf=decaf)
    )
    hub = FakeHub(
        {
            "conditions": {"decaf": True},
            "reference": "달맞이",
            "exclude_reference": False,
        },
        draft(),
    )
    result = hub.pipeline(items).recommend(
        "달맞이도 포함해서 디카 페인만 골라 줘", Trace(directory=tmp_path)
    )
    assert [c.product.id for c in result.cards] == ["11:1"]
    assert any("기준 원두" in notice for notice in result.notices)


def test_excluded_reference_is_only_comparison_context(tmp_path: Path) -> None:
    items = catalog(bean(), bean(2, name="새벽별"))
    hub = FakeHub({"reference": "새벽별", "exclude_reference": True}, draft())
    result = hub.pipeline(items).recommend(
        "새벽별 대신 비슷한 커피", Trace(directory=tmp_path)
    )
    payload = json.loads(hub.calls[1])
    assert payload["reference"]["name"] == items["11:2"].sale_name
    assert [c["name"] for c in payload["candidates"]] == [items["11:1"].sale_name]
    assert [card.product.id for card in result.cards] == ["11:1"]
