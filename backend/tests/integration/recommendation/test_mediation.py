import json
from pathlib import Path

import pytest

from coffee_curator.recommendation.mediation.service import InvalidRecommendation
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


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param(draft(choice(), choice()), id="duplicate"),
        pytest.param(
            {"mode": "peers", "cards": [choice()], "summary": "둘 중 하나"},
            id="single-peer",
        ),
        pytest.param({"mode": "pick", "cards": [], "summary": "추천"}, id="empty-pick"),
        pytest.param(
            {"mode": "none", "cards": [choice()], "summary": "없음"},
            id="none-with-card",
        ),
    ],
)
def test_mode_and_resolved_card_count_must_agree(
    bad: dict[str, object], tmp_path: Path
) -> None:
    hub = FakeHub(response(claim()), bad)
    with pytest.raises(InvalidRecommendation, match="invalid_selection"):
        hub.pipeline(catalog(bean())).recommend("블랙 커피", Trace(directory=tmp_path))


def test_writer_can_withhold_a_recommendation_even_when_there_are_candidates(
    tmp_path: Path,
) -> None:
    hub = FakeHub(
        response(claim()),
        {"mode": "none", "cards": [], "summary": "맞는 향미가 없어요."},
    )
    result = hub.pipeline(catalog(bean())).recommend(
        "향긋한 커피", Trace(directory=tmp_path)
    )
    assert (
        result.mode == "none"
        and not result.cards
        and result.summary == "맞는 향미가 없어요."
    )


def test_peer_order_and_cited_excerpts_come_from_validated_choices(
    tmp_path: Path,
) -> None:
    items = catalog(bean(), bean(2, story="잘 익은 사과 향"))
    first = {**choice("11:2"), "evidence": ["S1", "SEN-07"]}
    hub = FakeHub(
        response(claim(knowledge_ids=["SEN-07", "UNKNOWN-01"])),
        {**draft(first, choice()), "mode": "peers"},
    )
    app = hub.pipeline(items)
    result = app.recommend("비교해 줘", Trace(directory=tmp_path))
    assert result.mode == "peers" and [c.product.id for c in result.cards] == [
        "11:2",
        "11:1",
    ]
    assert result.cards[0].evidence == {"S1": "잘 익은 사과 향"}
    assert result.cards[0].knowledge == [app.knowledge.select(["SEN-07"])[0].title]
    assert result.cards[1].evidence == {
        "S1": "고소한 곡물과 초콜릿",
        "F1": "컵 노트 · 곡물",
    }
    payload = json.loads(hub.calls[1])
    assert list(payload["knowledge"]) == ["SEN-07"]
    assert payload["understanding"]["unknown_knowledge_ids"] == ["UNKNOWN-01"]
    assert "rankings" not in payload and "distance" not in payload
    assert all("distance" not in candidate for candidate in payload["candidates"])


@pytest.mark.parametrize("keys", [["F1"], ["S1", "SEN-99"]])
def test_invalid_second_card_withholds_the_entire_comparison(
    tmp_path: Path, keys: list[str]
) -> None:
    bad = {**choice("11:2"), "evidence": keys}
    hub = FakeHub(response(claim()), draft(choice(), bad))
    trace = Trace(directory=tmp_path)
    app = hub.pipeline(catalog(bean(), bean(2)))
    with pytest.raises(InvalidRecommendation, match="invalid_evidence"):
        app.recommend("향긋한 커피", trace)
    assert trace.data["validation"]["invalid_evidence"] == {"id": "11:2", "keys": keys}
    assert trace.data["failure"]["stage"] == "validation"
    assert trace.data["failure"]["reason"] == "invalid_evidence"
    assert "result" not in trace.data


def test_model_text_does_not_reassign_product_or_change_summary(tmp_path: Path) -> None:
    items = catalog(bean(), bean(2, name="한겨울"))
    selection = {**choice(), "reason": "한겨울보다 부드러울 수 있어요."}
    hub = FakeHub(
        response(claim()), {**draft(selection), "summary": "한겨울과 비교해 골랐어요."}
    )
    result = hub.pipeline(items).recommend("고소한 커피", Trace(directory=tmp_path))
    assert result.cards[0].product.id == "11:1"
    assert result.summary == "한겨울과 비교해 골랐어요."


def test_visible_comparison_uses_catalog_values(tmp_path: Path) -> None:
    items = catalog(
        bean(1, body=5), bean(2, name="이전 블렌드", body=2, available=False)
    )
    hub = FakeHub(response(target("이전 블렌드")), draft())
    result = hub.pipeline(items).recommend(
        "이전 블렌드보다 더 묵직하게", Trace(directory=tmp_path)
    )
    assert "바디감 2/5 → 5/5" in result.cards[0].comparison


def test_writer_cannot_select_a_catalog_bean_outside_the_candidate_set(
    tmp_path: Path,
) -> None:
    items = catalog(bean(), bean(2, available=False))
    hub = FakeHub(response(claim()), draft(choice("11:2")))
    with pytest.raises(InvalidRecommendation, match="unresolved_selection"):
        hub.pipeline(items).recommend("고소한 커피", Trace(directory=tmp_path))
