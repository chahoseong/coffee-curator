"""Check the search inputs independently of the model's interpretation quality."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from coffee_curator.recommendation.search.planning import plan
from coffee_curator.recommendation.search.service import SearchConfig, search
from coffee_curator.tracing import Trace
from tests.fixtures.curation import (
    FakeHub,
    bean,
    catalog,
    claim,
    draft,
    parsed,
    response,
    target,
)


def test_avoidance_phrase_is_literal_and_a_conflicting_hypothesis_is_preserved(
    tmp_path: Path,
) -> None:
    items = catalog(bean(story="연기 향"), bean(2, story="짙은 연기 향"))
    hub = FakeHub(
        response(
            claim(
                "avoidance",
                "연기 향은 피한다",
                signals={"experience": "연기 향 기피 경험"},
            ),
            claim(
                "domain_interpretation",
                "해석 후보",
                epistemic_type="inferred",
                signals={"keywords": ["연기 향"]},
            ),
        ),
        draft(),
    )
    app = hub.pipeline(items)
    app.config = SearchConfig(limit=1)
    trace = Trace(directory=tmp_path)
    app.recommend("연기 향은 피하고 싶어요", trace)
    record = json.loads((tmp_path / f"{trace.id}.json").read_bytes())

    negative, hypothesis = record["planning"]["queries"]
    assert negative["keywords"] == ["연기 향 기피 경험"] and negative["text"] == ""
    assert hypothesis["source"] == "hypothesis" and hub.embeddings == [["연기 향"]]
    usage = record["planning"]["claim_usage"][0]
    assert (
        usage["uses"] == ["avoidance"] and usage["fallback"] == "experience_as_keyword"
    )
    assert usage["issues"] == {"signals.keywords": "missing_avoidance_keywords"}
    report = record["search"]
    assert report["avoidance_claims"] == [1]
    assert report["ranking_claims"] == report["semantic_claims"] == [2]
    assert report["matches"]["1"] == {} and len(report["matches"]["2"]) == 2
    assert not any(report["avoidance_hits"].values())
    assert (
        json.loads(hub.calls[1])["understanding"] == record["understanding"]["output"]
    )


@pytest.mark.parametrize(
    ("signals", "conditions", "matched"),
    [
        ({"experience": "연기 향"}, {}, "연기 향"),
        ({"experience": "사과", "keywords": ["연기"]}, {}, "연기"),
        ({"body": "high"}, {}, "body"),
        ({}, {"decaf": False}, "decaf"),
    ],
)
def test_avoidance_only_penalizes_matching_products(
    signals: dict[str, object], conditions: dict[str, object], matched: str
) -> None:
    items = catalog(bean(story="연기 향", body=4, decaf=False), bean(2, story="사과"))
    req = plan(
        parsed("진한 향", claim("avoidance", signals=signals, conditions=conditions)),
        items,
    )
    hub, trace = FakeHub(), Trace()
    result = search(req, SearchConfig(limit=1), items, hub, hub, trace)
    report = trace.data["search"]
    assert list(report["matches"][1]["11:1"]) == [matched]
    assert report["avoidance_hits"] == {"11:1": 1, "11:2": 0}
    assert not hub.embeddings and not report["ranking_claims"]
    assert len(result.scope.options) == 2 and result.selected == ["11:2"]


def test_mediation_only_is_distinct_from_missing_or_unusable_search_input() -> None:
    context = [
        claim(
            aspect,
            epistemic_type=kind,
            signals={"keywords": ["꽃"]},
            conditions={"decaf": True},
        )
        for aspect, kind in (
            ("permission", "explicit"),
            ("experience", "explicit"),
            ("inquiry", "explicit"),
            ("conflict", "inferred"),
            ("missing_info", "uncertain"),
        )
    ]
    request = plan(
        parsed(
            "원문에서 추출하지 않음",
            *context,
            claim("avoidance", "꽃향기는 피한다"),
            claim("reference", "기준 원두"),
            claim("avoidance", signals={"keywords": [" ", "."]}),
            claim(
                "domain_interpretation",
                epistemic_type="explicit",
                signals={"keywords": ["꽃"]},
            ),
            claim("required", epistemic_type="inferred", conditions={"decaf": True}),
        ),
        catalog(bean()),
    )
    assert (
        not request.queries and not request.required_claims and request.target is None
    )
    assert not request.clarification
    assert all(
        u.uses == ["mediation_only"] and not u.issues for u in request.claim_usage[:5]
    )
    assert [u.issues for u in request.claim_usage[5:]] == [
        {"signals": "no_search_input"},
        {"reference": "missing_reference"},
        {"signals.keywords": "empty_match_value"},
        {"aspect": "unsupported_role"},
        {"aspect": "unsupported_role"},
    ]


def test_drinking_context_and_goal_use_model_text_without_filtering() -> None:
    items = catalog(bean(story="드립"), bean(2))
    req = plan(
        parsed(
            "원문에는 에스프레소만 언급",
            claim("drinking_context", "아침에 드립"),
            claim("goal", signals={"experience": "선물", "keywords": ["농장"]}),
        ),
        items,
    )
    hub, trace = FakeHub(), Trace()
    hub.pipeline(items)
    result = search(req, SearchConfig(limit=1), items, hub, hub, trace)
    assert hub.embeddings == [["아침에 드립", "선물 농장"]]
    assert req.claim_usage[0].fallback == "statement_as_text"
    assert trace.data["search"]["semantic_claims"] == [1, 2]
    assert len(result.scope.options) == 2


def test_comparison_without_a_baseline_does_not_create_a_ranking() -> None:
    items = catalog(bean(), bean(2))
    req = plan(
        parsed(
            "더 부드럽게",
            claim(signals={"like_reference": True, "acidity": "lower"}),
            claim("drinking_context", signals={"keywords": ["블랙"]}),
        ),
        items,
    )
    assert req.claim_usage[0].issues == {
        "signals.like_reference": "no_resolved_reference",
        "signals.acidity": "no_resolved_reference",
    }
    assert [q.claim_id for q in req.queries] == [2]
    unresolved = plan(
        parsed(
            "비교", target("없는 원두", "neutral"), claim(signals={"body": "higher"})
        ),
        items,
    )
    assert unresolved.clarification and not unresolved.queries
    assert unresolved.claim_usage[0].issues == {"reference": "reference_not_found"}


def test_missing_reference_values_preserve_other_signals_and_original_claim() -> None:
    ref = bean(name="과거 원두", available=False)
    ref = replace(ref, product=replace(ref.product, sensory=None))
    items = catalog(ref, bean(2), bean(3, body=4))
    signals = {"like_reference": True, "acidity": "lower", "body": "high"}
    understanding = parsed("비교", target("과거 원두"), claim(signals=signals))
    req = plan(understanding, items)
    assert req.claim_usage[0].uses == ["reference"]
    assert req.claim_usage[1].issues == {
        "signals.like_reference": "missing_cup_notes",
        "signals.acidity": "missing_reference_value",
    }
    assert req.queries[0].signals.model_dump(exclude_defaults=True) == {"body": "high"}
    original = understanding.claims[1]
    assert (
        original.to_dict()["signals"]
        == original.to_completeness_claim()["signals"]
        == signals
    )
    assert original.to_validity_claim()["signals"] == signals
    hub = FakeHub()
    result = search(req, SearchConfig(limit=1), items, hub, hub, Trace())
    assert not hub.embeddings and result.selected == ["11:3"]


def test_soft_price_and_size_are_checked_only_on_eligible_offers() -> None:
    items = catalog(bean(), bean(2))
    req = plan(
        parsed(
            "200g만",
            claim("required", conditions={"grams": 200}),
            claim("preference", conditions={"max_price": 10000}),
            claim("avoidance", conditions={"grams": 100}),
            claim("means", conditions={"per_grams": 100, "max_price": 11000}),
        ),
        items,
    )
    hub, trace = FakeHub(), Trace()
    search(req, SearchConfig(limit=1), items, hub, hub, trace)
    matches = trace.data["search"]["matches"]
    assert not matches[2] and not matches[3]
    assert len(matches[4]) == 2 and not hub.embeddings


@pytest.mark.parametrize(
    ("conditions", "issue"),
    [
        ({}, {"conditions": "missing_required_conditions"}),
        ({"per_grams": 100}, {"conditions.per_grams": "missing_max_price"}),
        ({"roaster": "!!"}, {"conditions.roaster": "empty_match_value"}),
        ({"roast": [" "]}, {"conditions.roast": "empty_match_value"}),
    ],
)
def test_unusable_conditions_are_never_assumed_to_match(
    conditions: dict[str, object],
    issue: dict[str, str],
) -> None:
    items = catalog(bean())
    required = plan(
        parsed(
            "필수",
            claim("required", conditions=conditions),
            claim("required", conditions={"max_price": 20000}),
        ),
        items,
    )
    assert required.clarification and required.claim_usage[0].issues == issue
    soft = plan(parsed("기피", claim("avoidance", conditions=conditions)), items)
    assert not soft.clarification and not soft.queries and soft.claim_usage[0].issues


def test_equal_price_limits_for_different_units_are_not_merged() -> None:
    req = plan(
        parsed(
            "봉지 가격과 환산 단가",
            claim("required", conditions={"max_price": 10000}),
            claim("required", conditions={"max_price": 10000, "per_grams": 100}),
        ),
        catalog(bean()),
    )
    assert req.clarification and req.claim_usage[1].uses == ["clarification"]
    assert req.claim_usage[1].issues == {
        "conditions.per_grams": "conflicting_required_conditions"
    }


def test_reference_attributes_do_not_become_preferences() -> None:
    items = catalog(bean(name="기준 원두"), bean(2))
    reference = {**target("기준 원두", "neutral"), "conditions": {"roast": ["Dark"]}}
    req = plan(parsed("비교", reference), items)
    assert req.reference == items["11:1"] and not req.queries
    assert req.claim_usage[0].issues == {"conditions": "reference_attributes_only"}
