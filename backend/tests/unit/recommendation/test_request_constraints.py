"""Exercise the boundary between a parsed intent, retrieval and the final cards."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from coffee_curator.recommendation.models import RecommendationError
from coffee_curator.recommendation.search.eligibility import eligible
from coffee_curator.recommendation.search.planning import plan
from coffee_curator.recommendation.search.service import SearchConfig
from coffee_curator.tracing import Trace
from coffee_curator.understanding.fields import Conditions
from tests.fixtures.curation import (
    FakeHub,
    bean,
    catalog,
    choice,
    claim,
    draft,
    parsed,
    response,
    target,
)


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
    hub = FakeHub(response(claim("required", conditions={"decaf": decaf})), draft())
    trace = Trace(directory=tmp_path)
    result = hub.pipeline(items).recommend(query, trace)

    assert trace.data["planning"]["conditions"] == {"decaf": decaf}
    assert trace.data["search"]["eligible"] == ["11:1"]
    payload = json.loads(hub.calls[1])
    assert payload["understanding"]["claims"][0]["conditions"]["decaf"] is decaf
    assert [c["name"] for c in payload["candidates"]] == [items["11:1"].sale_name]
    assert [card.product.id for card in result.cards] == ["11:1"]


@pytest.mark.parametrize("decaf", [None, False, True])
def test_no_reinterpretation_of_caffeine_constraint(decaf: bool | None) -> None:
    items = catalog(bean(), bean(2, decaf=True), bean(3, decaf=False))
    req = parsed(
        "우유에 넣을 고소한 원두 100g",
        claim("required", conditions={"decaf": decaf, "grams": 100}),
    )
    request = plan(req, items)
    assert request.conditions == Conditions(grams=100, decaf=decaf)
    assert set(eligible(request, items).options) == {
        pid
        for pid, b in items.items()
        if decaf is None or b.product.is_decaffeinated is decaf
    }


def test_mentioning_decaf_does_not_create_a_filter() -> None:
    items = catalog(bean(), bean(2, decaf=True), bean(3, decaf=False))
    request = plan(
        parsed(
            "디카페인 여부는 무관해요. 100g 한 봉지",
            claim("permission"),
            claim("required", conditions={"grams": 100}),
        ),
        items,
    )
    assert request.conditions.decaf is None
    assert eligible(request, items).options.keys() == items.keys()


def test_no_relaxation_when_decaf_is_unavailable(tmp_path: Path) -> None:
    hub = FakeHub(response(claim("required", conditions={"decaf": True})))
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
        parsed(query, target("플레이어", "exclude" if exclude else "include")), items
    )
    assert request.reference == items["11:1"]
    assert request.target and request.target.policy == (
        "exclude" if exclude else "include"
    )
    assert ("11:1" in eligible(request, items).options) is not exclude


def test_neutral_reference_is_neither_excluded_nor_reserved() -> None:
    items = catalog(bean(name="달맞이"), bean(2))
    request = plan(parsed("달맞이와 비슷한 원두", target("달맞이", "neutral")), items)
    assert request.reference == items["11:1"]
    assert request.requested_reference_id is None
    assert set(eligible(request, items).options) == set(items)


@pytest.mark.parametrize("embedding_failure", [False, True])
def test_requested_reference_survives_candidate_limit_and_mediation(
    tmp_path: Path,
    embedding_failure: bool,
) -> None:
    # The reference ranks last for the requested flavour and the fake vector search.
    items = catalog(bean(), bean(2), bean(3, name="달맞이", story="포근한 단맛"))
    hub = FakeHub(
        response(target("달맞이", "include"), claim(signals={"keywords": ["초콜릿"]})),
        draft(choice(), {**choice("11:3"), "name": "달맞이"}),
    )
    app = hub.pipeline(items)
    app.config = SearchConfig(limit=2)
    if embedding_failure:
        app.embedder = Mock(
            embedding_model="test",
            embed_queries=Mock(
                side_effect=RecommendationError("embed", "http_error", status=429)
            ),
        )
    trace = Trace(directory=tmp_path)
    result = app.recommend(
        "달맞이도 포함해서 비슷한 초콜릿 풍미의 원두를 골라줘", trace
    )

    if embedding_failure:
        assert any("의미 검색" in n and "기준 원두" in n for n in result.notices)
    else:
        assert trace.data["search"]["rankings"][0][-1] == "11:3"
    assert set(trace.data["search"]["selected"]) == {"11:1", "11:3"}
    assert (
        json.loads(hub.calls[1])["understanding"]["claims"][0]["reference"]["policy"]
        == "include"
    )
    assert {card.product.id for card in result.cards} == {"11:1", "11:3"}


def test_reference_must_fit_the_existing_budget(tmp_path: Path) -> None:
    items = catalog(bean(), bean(2, name="달맞이", story="긴 원문" * 500))
    hub = FakeHub(response(target("달맞이", "include")))
    app = hub.pipeline(items)
    app.config = SearchConfig(max_chars=500, semantic=False)
    with pytest.raises(RecommendationError, match="requested_reference_too_large"):
        app.recommend("달맞이도 포함해 줘", Trace(directory=tmp_path))
    assert len(hub.calls) == 1


def test_missing_requested_card_cannot_pass_as_a_success(tmp_path: Path) -> None:
    items = catalog(bean(), bean(2, name="달맞이"))
    hub = FakeHub(response(target("달맞이", "include")), draft())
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
        response(
            target("달맞이", "include"), claim("required", conditions={"decaf": True})
        ),
        draft(),
    )
    result = hub.pipeline(items).recommend(
        "달맞이도 포함해서 디카 페인만 골라 줘", Trace(directory=tmp_path)
    )
    assert [c.product.id for c in result.cards] == ["11:1"]
    assert any("기준 원두" in notice for notice in result.notices)


def test_excluded_reference_is_only_comparison_context(tmp_path: Path) -> None:
    items = catalog(bean(), bean(2, name="새벽별"))
    hub = FakeHub(response(target("새벽별")), draft())
    result = hub.pipeline(items).recommend(
        "새벽별 대신 비슷한 커피", Trace(directory=tmp_path)
    )
    payload = json.loads(hub.calls[1])
    assert payload["reference"]["name"] == items["11:2"].sale_name
    assert [c["name"] for c in payload["candidates"]] == [items["11:1"].sale_name]
    assert [card.product.id for card in result.cards] == ["11:1"]
