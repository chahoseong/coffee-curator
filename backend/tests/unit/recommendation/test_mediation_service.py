import json
from dataclasses import replace
from pathlib import Path

import pytest

from coffee_curator.commentary.service import explain
from coffee_curator.recommendation.search.planning import plan
from coffee_curator.tracing import Trace
from coffee_curator.understanding.intent import Goal, Intent
from tests.fixtures.curation import GUIDE, FakeHub, bean, catalog, choice, draft


def test_two_calls_original_evidence_and_sale_metadata(tmp_path: Path) -> None:
    hub = FakeHub({"goals": [{"experience": "고소함"}]}, draft())
    app = hub.pipeline(catalog(bean()))
    trace = Trace(directory=tmp_path)
    result = app.recommend("고소한 원두", trace)
    assert result.cards[0].product.url == app.catalog["11:1"].product.source.page_url
    assert result.cards[0].evidence["S1"] == "고소한 곡물과 초콜릿"
    assert "100g" in result.plain()
    assert len(hub.calls) == 2 and not hub.embeddings
    context = json.loads(hub.calls[1])
    assert "rankings" not in context and "distance" not in context
    assert context["candidates"][0]["source"] == app.catalog["11:1"].paragraphs
    assert 0 < len(context["knowledge"]) < len(app.knowledge.units)


@pytest.mark.parametrize(
    "bad",
    [
        draft(choice("11:2")),
        draft({**choice(), "name": "다른 원두"}),
        draft({**choice(), "roastery": "다른 로스터리"}),
        draft({**choice(), "id": "11:2"}),
        draft(choice(), choice()),
        draft({**choice(), "evidence": ["S999"]}),
        draft({**choice(), "evidence": ["S1", "SEN-99"]}),
        draft({**choice(), "url": "https://example.org"}),
        {"mode": "peers", "cards": [choice()], "summary": "둘 중 하나"},
    ],
)
def test_unverified_output_is_rejected(bad: dict[str, object], tmp_path: Path) -> None:
    hub = FakeHub({"context": "블랙"}, bad)
    app = hub.pipeline(catalog(bean(), bean(2, available=False)))
    trace = Trace(directory=tmp_path)
    with pytest.raises(ValueError):
        app.recommend("블랙 커피", trace)
    assert "failure" in trace.data and len(hub.calls) == 2


def test_resolve_exact_name_when_the_model_omits_it() -> None:
    items = catalog(bean(1, name="고운 나무"), bean(2))
    query = plan(
        "고운 나무보다 덜 신 다른 커피",
        Intent(goals=[Goal(acidity="lower")], exclude_reference=False),
        items,
    )
    assert query.reference == items["11:1"] and query.intent.exclude_reference


def test_early_exits_do_not_mediate_or_embed(tmp_path: Path) -> None:
    hub = FakeHub(
        {"question": "좋아하는 커피가 있나요?"}, {"conditions": {"grams": 500}}
    )
    app = hub.pipeline(catalog(bean()))
    assert app.recommend("추천", Trace(directory=tmp_path)).mode == "clarify"
    assert app.recommend("500g 한 봉지", Trace(directory=tmp_path)).mode == "none"
    assert not hub.embeddings and len(hub.calls) == 2


def test_guide_reuse_and_version_invalidation(tmp_path: Path) -> None:
    hub = FakeHub(GUIDE, GUIDE, GUIDE, GUIDE)
    item = bean()
    repo = hub.pipeline(catalog(item)).knowledge
    assert not explain(
        item, repo, hub, Trace(directory=tmp_path), tmp_path / "guide"
    ).cached
    assert explain(
        item, repo, hub, Trace(directory=tmp_path), tmp_path / "guide"
    ).cached
    assert not explain(
        item,
        replace(repo, content_sha256="updated"),
        hub,
        Trace(directory=tmp_path),
        tmp_path / "guide",
    ).cached
    hub.model_name = "changed"
    assert not explain(
        item, repo, hub, Trace(directory=tmp_path), tmp_path / "guide"
    ).cached
    assert not explain(
        bean(2), repo, hub, Trace(directory=tmp_path), tmp_path / "guide"
    ).cached
    assert len(hub.calls) == 4 and not hub.embeddings
    assert set(json.loads(hub.calls[0])) == {"bean", "knowledge"}


def test_bad_guide_not_cached(tmp_path: Path) -> None:
    hub = FakeHub({**GUIDE, "evidence": ["F777"]}, GUIDE)
    item = bean()
    repo = hub.pipeline(catalog(item)).knowledge
    with pytest.raises(ValueError):
        explain(item, repo, hub, Trace(directory=tmp_path), tmp_path / "guide")
    assert not explain(
        item, repo, hub, Trace(directory=tmp_path), tmp_path / "guide"
    ).cached


def test_discard_bad_evidence_and_dependent_comparison(tmp_path: Path) -> None:
    bad = {**choice("11:2"), "evidence": ["S99"]}
    hub = FakeHub({"context": "필터"}, draft(choice(), bad))
    trace = Trace(directory=tmp_path)
    app = hub.pipeline(catalog(bean(), bean(2)))
    result = app.recommend("향긋한 커피", trace)
    assert [c.product.id for c in result.cards] == ["11:1"]
    assert trace.data["invalid_evidence"] == ["11:2"]
    assert result.notices and "취향에 따른 추천" not in result.summary


def test_wrong_product_name_cannot_get_another_beans_sale_options(
    tmp_path: Path,
) -> None:
    items = catalog(
        bean(1, name="햇살 블렌드"), bean(2, name="여름 밤"), bean(3, name="한겨울")
    )
    wrong = {**choice("11:2"), "name": "여름 밤", "title": "한겨울의 달콤함"}
    hub = FakeHub(
        {"context": "드립"},
        {
            **draft({**choice(), "name": "햇살 블렌드"}, wrong),
            "summary": "햇살 블렌드와 한겨울",
        },
    )
    trace = Trace(directory=tmp_path)
    result = hub.pipeline(items).recommend("고소한 커피", trace)
    assert [c.product.id for c in result.cards] == ["11:1"]
    assert trace.data["name_conflicts"] == {"11:2": ["11:3"]}
    assert "한겨울" not in result.summary


def test_conflicting_summary_and_unrecognizable_alias(tmp_path: Path) -> None:
    items = catalog(bean(), bean(2), bean(3, name="새벽 정원"))
    bad = {**choice("11:2"), "reason": "Early Garden의 묵직함"}
    hub = FakeHub(
        {"context": "드립"},
        {**draft(choice(), bad), "summary": "원두 1과 새벽 정원을 권해요."},
    )
    result = hub.pipeline(items).recommend("고소한 커피", Trace(directory=tmp_path))
    assert [c.product.id for c in result.cards] == ["11:1"]
    assert "새벽 정원" not in result.summary


def test_ambiguous_seller_name_pair_is_not_resolved_by_rank(tmp_path: Path) -> None:
    app = FakeHub({"context": "드립"}, draft()).pipeline(
        catalog(bean(), bean(2, name="원두 1"))
    )
    with pytest.raises(ValueError, match="no_grounded_cards"):
        app.recommend("필터 커피", Trace(directory=tmp_path))


def test_visible_comparison_uses_catalog_values(tmp_path: Path) -> None:
    items = catalog(
        bean(1, body=5), bean(2, name="이전 블렌드", body=2, available=False)
    )
    hub = FakeHub({"reference": "이전 블렌드"}, draft())
    result = hub.pipeline(items).recommend(
        "이전 블렌드보다 더 묵직하게", Trace(directory=tmp_path)
    )
    assert "바디감 2/5 → 5/5" in result.cards[0].comparison
