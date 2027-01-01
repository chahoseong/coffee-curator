"""Check the search inputs independently of the model's interpretation quality."""

from dataclasses import replace

import pytest

from coffee_curator.ingestion.models import Roastery
from coffee_curator.recommendation.search.planning import plan, resolve
from coffee_curator.recommendation.search.service import SearchConfig, search
from coffee_curator.tracing import Trace
from tests.fixtures.curation import (
    FakeHub,
    FakeIndex,
    bean,
    catalog,
    claim,
    parsed,
    target,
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
    result = search(req, SearchConfig(limit=1), items, hub, FakeIndex(items), trace)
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
    result = search(req, SearchConfig(limit=1), items, hub, FakeIndex(items), trace)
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
    assert original.to_dict()["signals"] == signals
    hub = FakeHub()
    result = search(req, SearchConfig(limit=1), items, hub, FakeIndex(items), Trace())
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
    search(req, SearchConfig(limit=1), items, hub, FakeIndex(items), trace)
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


@pytest.mark.parametrize("aspect", ["preference", "means", "domain_interpretation"])
def test_soft_attribute_is_used_without_limiting_eligibility(aspect: str) -> None:
    items = catalog(bean(decaf=False), bean(2, decaf=True))
    request = plan(
        parsed(
            "저녁용",
            claim(
                aspect,
                epistemic_type="inferred"
                if aspect == "domain_interpretation"
                else "explicit",
                conditions={"decaf": True},
            ),
        ),
        items,
    )
    hub = FakeHub()
    result = search(
        request, SearchConfig(limit=1), items, hub, FakeIndex(items), Trace()
    )
    assert len(result.scope.options) == 2 and result.selected == ["11:2"]
    assert not hub.embeddings
    assert request.queries[0].source == (
        "direct" if aspect == "preference" else "hypothesis"
    )


def test_reference_uses_actual_notes_only_on_request() -> None:
    items = catalog(bean(name="지난 커피", available=False), bean(2))
    request = plan(
        parsed(
            "비슷한 원두",
            target("지난 커피"),
            claim(signals={"like_reference": True, "body": "higher"}),
        ),
        items,
    )
    assert request.queries[0].keywords == ("곡물",)
    assert request.queries[0].signals.body == "higher"


def test_omitted_reference_stays_omitted() -> None:
    items = catalog(bean(1, name="고운 나무"), bean(2))
    understanding = parsed(
        "고운 나무보다 덜 신 다른 커피", claim(signals={"acidity": "lower"})
    )
    query = plan(understanding, items)
    assert query.reference is None and query.understanding == understanding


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


@pytest.mark.parametrize(
    ("policy", "eligible_ids", "reserved"),
    [
        ("include", {"11:1", "11:2"}, "11:1"),
        ("neutral", {"11:1", "11:2"}, None),
        ("exclude", {"11:2"}, None),
    ],
)
def test_reference_policy_controls_eligibility_and_reservation(
    policy: str, eligible_ids: set[str], reserved: str | None
) -> None:
    from coffee_curator.recommendation.search.eligibility import eligible

    items = catalog(bean(name="플레이어"), bean(2))
    request = plan(parsed("비교 요청", target("플레이어", policy)), items)
    assert request.reference == items["11:1"]
    assert request.requested_reference_id == reserved
    assert set(eligible(request, items).options) == eligible_ids


@pytest.mark.parametrize(
    ("policy", "ask"), [("neutral", False), ("include", True), ("exclude", True)]
)
def test_unresolved_reference_with_an_independent_preference(
    policy: str, ask: bool
) -> None:
    request = plan(
        parsed(
            "비교", target("외부 원두", policy), claim(signals={"keywords": ["고소"]})
        ),
        catalog(bean()),
    )
    assert request.reference is None
    assert bool(request.clarification) is ask
    assert request.queries[0].keywords == ("고소",)


def test_multiple_distinct_references_require_clarification() -> None:
    request = plan(
        parsed("비교", target("가을"), target("봄날")),
        catalog(bean(name="가을"), bean(2, name="봄날")),
    )
    assert request.clarification and request.reference is None
