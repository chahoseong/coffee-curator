import json
from dataclasses import replace
from pathlib import Path

import pytest

from coffee_curator.commentary.service import explain
from coffee_curator.recommendation.search.planning import plan
from coffee_curator.tracing import Trace
from tests.fixtures.curation import (
    GUIDE,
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


def test_two_calls_original_evidence_and_sale_metadata(tmp_path: Path) -> None:
    hub = FakeHub(
        response(
            claim(signals={"experience": "고소함"}),
            claim(
                "domain_interpretation",
                epistemic_type="inferred",
                knowledge_ids=["SEN-07"],
            ),
        ),
        draft(),
    )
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
    hub = FakeHub(response(claim("drinking_context", "블랙")), bad)
    app = hub.pipeline(catalog(bean(), bean(2, available=False)))
    trace = Trace(directory=tmp_path)
    with pytest.raises(ValueError):
        app.recommend("블랙 커피", trace)
    assert "failure" in trace.data and len(hub.calls) == 2


def test_omitted_reference_stays_omitted() -> None:
    items = catalog(bean(1, name="고운 나무"), bean(2))
    understanding = parsed(
        "고운 나무보다 덜 신 다른 커피", claim(signals={"acidity": "lower"})
    )
    query = plan(understanding, items)
    assert query.reference is None and query.understanding is understanding


def test_early_exits_do_not_mediate_or_embed(tmp_path: Path) -> None:
    hub = FakeHub(
        response(
            claim(
                "missing_info",
                epistemic_type="uncertain",
                question="좋아하는 커피가 있나요?",
            )
        ),
        response(claim("required", conditions={"grams": 500})),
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


@pytest.mark.parametrize(
    "invalid", [{"evidence": ["F777"]}, {"paragraphs": ["첫 문단", " \t\n"]}]
)
def test_bad_guide_not_cached(tmp_path: Path, invalid: dict[str, object]) -> None:
    hub = FakeHub({**GUIDE, **invalid}, GUIDE)
    item = bean()
    repo = hub.pipeline(catalog(item)).knowledge
    with pytest.raises(ValueError):
        explain(item, repo, hub, Trace(directory=tmp_path), tmp_path / "guide")
    assert not list((tmp_path / "guide").glob("*.json"))
    assert not explain(
        item, repo, hub, Trace(directory=tmp_path), tmp_path / "guide"
    ).cached


def test_empty_cached_paragraph_is_replaced_before_reuse(tmp_path: Path) -> None:
    hub = FakeHub(GUIDE, GUIDE)
    item = bean()
    repo = hub.pipeline(catalog(item)).knowledge
    folder = tmp_path / "guide"
    explain(item, repo, hub, Trace(directory=tmp_path), folder)
    (path,) = folder.glob("*.json")
    path.write_text(json.dumps({**GUIDE, "paragraphs": [" ", ""]}), encoding="utf8")
    refreshed = explain(item, repo, hub, Trace(directory=tmp_path), folder)
    assert not refreshed.cached and refreshed.guide.paragraphs == GUIDE["paragraphs"]
    assert explain(item, repo, hub, Trace(directory=tmp_path), folder).cached


@pytest.mark.parametrize("keys", [["F1"], ["S99"], ["S1", "SEN-99"]])
def test_no_invented_citations_or_rewritten_comparison(
    tmp_path: Path, keys: list[str]
) -> None:
    bad = {**choice("11:2"), "evidence": keys}
    hub = FakeHub(response(claim()), draft(choice(), bad))
    trace = Trace(directory=tmp_path)
    app = hub.pipeline(catalog(bean(), bean(2)))
    with pytest.raises(ValueError, match="invalid_evidence"):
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


def test_ambiguous_seller_name_pair_is_not_resolved_by_rank(tmp_path: Path) -> None:
    app = FakeHub(response(claim("drinking_context", "드립")), draft()).pipeline(
        catalog(bean(), bean(2, name="원두 1"))
    )
    with pytest.raises(ValueError, match="unresolved_selection"):
        app.recommend("필터 커피", Trace(directory=tmp_path))


def test_visible_comparison_uses_catalog_values(tmp_path: Path) -> None:
    items = catalog(
        bean(1, body=5), bean(2, name="이전 블렌드", body=2, available=False)
    )
    hub = FakeHub(response(target("이전 블렌드")), draft())
    result = hub.pipeline(items).recommend(
        "이전 블렌드보다 더 묵직하게", Trace(directory=tmp_path)
    )
    assert "바디감 2/5 → 5/5" in result.cards[0].comparison
