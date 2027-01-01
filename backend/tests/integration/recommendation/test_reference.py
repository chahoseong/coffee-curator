"""Exercise the boundary between a parsed intent, retrieval and the final cards."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from coffee_curator.recommendation.mediation.models import MediationError
from coffee_curator.recommendation.mediation.service import InvalidRecommendation
from coffee_curator.recommendation.models import RecommendationError
from coffee_curator.recommendation.search.service import SearchConfig
from coffee_curator.tracing import Trace
from tests.fixtures.curation import (
    FakeHub,
    bean,
    catalog,
    choice,
    claim,
    draft,
    response,
    target,
)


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
                side_effect=MediationError("embed", "http_error", status=429)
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


def test_requested_reference_must_fit_the_character_budget(tmp_path: Path) -> None:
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
    with pytest.raises(InvalidRecommendation, match="missing_requested_reference"):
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
        "달맞이도 포함해서 디카페인만 골라 줘", Trace(directory=tmp_path)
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
