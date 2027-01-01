"""Follow a claim through retrieval, evidence selection and presentation."""

import json
from pathlib import Path

import pytest

from coffee_curator.recommendation.search.planning import plan
from coffee_curator.recommendation.search.service import SearchConfig, search
from coffee_curator.tracing import Trace
from coffee_curator.understanding.models import UnderstandingError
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


def test_search_provenance_and_unchanged_mediation_context(tmp_path: Path) -> None:
    query = "진한 맛은 좋아요. 쓴맛은 피하고 싶어요. 강배전이 좋을까요? 한 봉지 100g만."
    hub = FakeHub(
        response(
            claim("required", "한 봉지", conditions={"grams": 100}, unit=2),
            claim("preference", "진한 맛", signals={"keywords": ["진한"]}),
            claim(
                "domain_interpretation",
                "초콜릿 계열일 수 있다",
                epistemic_type="inferred",
                signals={"keywords": ["초콜릿"]},
                knowledge_ids=["SEN-07"],
            ),
            claim("avoidance", "쓴맛", signals={"keywords": ["쓴맛"]}),
            claim("inquiry", "강배전이 적절한지", conditions={"roast": ["Dark"]}),
            claim("conflict", "배전과 쓴맛의 상충 가능성", epistemic_type="inferred"),
            claim(
                "experience", "전에 마신 시큼한 커피", signals={"keywords": ["시큼"]}
            ),
            claim(
                "missing_info",
                "진함의 의미가 불분명",
                epistemic_type="uncertain",
                missing_info_cause="user_context",
            ),
        ),
        draft({**choice(), "evidence": ["S1"]}),
    )
    items = catalog(
        bean(story="진한 풍미"),
        bean(2, story="초콜릿 풍미"),
        bean(3, story="진한 쓴맛"),
    )
    app = hub.pipeline(items)
    app.config = SearchConfig(limit=2)
    trace = Trace(directory=tmp_path)
    result = app.recommend(query, trace)
    assert len(hub.calls) == 2 and hub.embeddings == [["진한", "초콜릿"]]
    planning = trace.data["planning"]
    assert planning["required_claims"] == [1] and planning["conditions"] == {
        "grams": 100
    }
    assert [(q["claim_id"], q["unit"], q["source"]) for q in planning["queries"]] == [
        (2, 1, "direct"),
        (3, 1, "hypothesis"),
        (4, 1, "avoidance"),
    ]
    lookup = trace.data["search"]
    assert lookup["ranking_claims"] == [2, 3]
    assert (
        lookup["selected"] == ["11:1", "11:2"] and lookup["avoidance_hits"]["11:3"] == 1
    )
    payload = json.loads(hub.calls[1])
    assert payload["understanding"] == trace.data["understanding"]["output"]
    assert len(payload["understanding"]["claims"]) == 8
    assert list(payload["knowledge"]) == ["SEN-07"]
    assert list(result.cards[0].evidence) == ["S1"] and not result.cards[0].knowledge
    assert trace.data["validation"]["presented_evidence"] == {"11:1": ["S1"]}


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
    result = search(request, SearchConfig(limit=1), items, hub, hub, Trace())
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


def test_no_invented_preference_or_relaxation_for_incompatible_conditions(
    tmp_path: Path,
) -> None:
    hub = FakeHub(
        response(
            claim("required", conditions={"decaf": True}),
            claim("required", conditions={"decaf": False}),
        )
    )
    trace = Trace(directory=tmp_path)
    result = hub.pipeline(catalog(bean())).recommend("서로 다른 두 용도", trace)
    assert result.mode == "clarify" and trace.data["planning"]["required_claims"] == [
        1,
        2,
    ]
    assert "search" not in trace.data and len(hub.calls) == 1


def test_invalid_field_is_diagnostic_and_stops_before_planning(tmp_path: Path) -> None:
    hub = FakeHub(
        response(
            claim(
                "required", conditions={"drinking_context": "에스프레소", "body_min": 4}
            )
        )
    )
    trace = Trace(directory=tmp_path)
    with pytest.raises(UnderstandingError, match="invalid_claim"):
        hub.pipeline(catalog(bean())).recommend("묵직한 에스프레소", trace)
    record = json.loads((tmp_path / f"{trace.id}.json").read_text(encoding="utf8"))
    assert record["failure"]["stage"] == "understanding"
    assert (
        record["understanding"]["invalid_field"]
        == "1.conditions.drinking_context (extra_forbidden)"
    )
    assert "planning" not in record and not hub.embeddings and len(hub.calls) == 1
