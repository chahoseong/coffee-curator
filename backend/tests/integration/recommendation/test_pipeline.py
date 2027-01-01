"""Follow a claim through retrieval, evidence selection and presentation."""

import json
from pathlib import Path

import pytest

from coffee_curator.recommendation.search.service import SearchConfig
from coffee_curator.tracing import Trace
from coffee_curator.understanding.models import UnderstandingError
from tests.fixtures.curation import (
    FakeHub,
    bean,
    catalog,
    choice,
    claim,
    draft,
    response,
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


def test_required_decaf_is_preserved_from_understanding_to_cards(
    tmp_path: Path,
) -> None:
    items = catalog(bean(decaf=True), bean(2, decaf=False), bean(3))
    hub = FakeHub(response(claim("required", conditions={"decaf": True})), draft())
    result = hub.pipeline(items).recommend(
        "저녁에 마실 원두", Trace(directory=tmp_path)
    )

    payload = json.loads(hub.calls[1])
    assert payload["understanding"]["claims"][0]["conditions"]["decaf"] is True
    assert [c["name"] for c in payload["candidates"]] == [items["11:1"].sale_name]
    assert [card.product.id for card in result.cards] == ["11:1"]


@pytest.mark.parametrize(
    ("interpretation", "mode", "hint"),
    [
        pytest.param(response(), "clarify", "맛", id="empty-claims"),
        pytest.param(
            response(
                claim(
                    "missing_info",
                    epistemic_type="uncertain",
                    question="어떤 맛인가요?",
                )
            ),
            "clarify",
            "어떤 맛인가요?",
            id="question",
        ),
        pytest.param(
            response(claim("unsupported", "당일 배송")),
            "clarify",
            "당일 배송",
            id="unsupported",
        ),
        pytest.param(
            response(claim("required", conditions={"grams": 500})),
            "none",
            "용량",
            id="other-sizes",
        ),
        pytest.param(
            response(claim("required", conditions={"grams": 200, "max_price": 20000})),
            "none",
            "예산",
            id="price",
        ),
        pytest.param(
            response(claim("required", conditions={"decaf": True})),
            "none",
            "필수 조건",
            id="unverified-decaf",
        ),
    ],
)
def test_questions_and_empty_results_skip_embedding_and_mediation(
    tmp_path: Path, interpretation: dict[str, object], mode: str, hint: str
) -> None:
    hub = FakeHub(interpretation)
    result = hub.pipeline(catalog(bean(), bean(2, decaf=False))).recommend(
        "추천해 주세요", Trace(directory=tmp_path)
    )
    assert result.mode == mode and hint in result.summary
    assert not result.cards and not hub.embeddings and len(hub.calls) == 1
