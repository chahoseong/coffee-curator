from dataclasses import replace
from pathlib import Path

import pytest

from coffee_curator.recommendation.models import RecommendationError
from coffee_curator.recommendation.search.planning import plan
from coffee_curator.recommendation.search.service import SearchConfig, search, select
from coffee_curator.tracing import Trace
from tests.fixtures.curation import (
    FakeHub,
    bean,
    catalog,
    claim,
    parsed,
    target,
)


def test_semantic_scope_before_limit_and_batch_goals(tmp_path: Path) -> None:
    hub = FakeHub()
    rejected = [bean(i, available=False) for i in range(1, 18)]
    items = catalog(
        *rejected, bean(18, story="농장의 이야기"), bean(19), bean(20, story="꽃향기")
    )
    hub.pipeline(items)
    req = plan(
        parsed(
            "선물과 내 커피",
            claim(signals={"keywords": ["농장"]}),
            claim(signals={"keywords": ["꽃향기"]}, unit=2),
            claim("avoidance", signals={"keywords": ["쓴맛"]}),
        ),
        items,
    )
    trace = Trace(directory=tmp_path)
    result = search(req, SearchConfig(limit=2), items, hub, hub, trace)
    assert result.selected == ["11:18", "11:20"]
    assert len(result.scope.excluded) == 17
    assert hub.limits == [20, 20] and hub.embeddings == [["농장", "꽃향기"]]
    assert trace.data["search"]["matches"][1]["11:18"]["농장"] == ["S1"]
    assert trace.data["semantic"]["rank_distance"][0]["11:18"][0] == 1


def test_all_eligible_no_embedding_and_past_reference_excluded() -> None:
    items = catalog(
        bean(1, name="지난 커피", available=False), bean(2, decaf=True), bean(3)
    )
    hub = FakeHub()
    req = plan(
        parsed(
            "지난 커피보다 묵직한 디카페인",
            target("지난 커피"),
            claim("required", conditions={"decaf": True}),
            claim(signals={"body": "higher"}),
        ),
        items,
    )
    assert req.reference == items["11:1"]
    found = search(req, SearchConfig(), items, hub, hub, Trace())
    assert found.selected == ["11:2"]
    assert not hub.embeddings and not hub.limits
    assert "기준 원두" in found.scope.excluded["11:1"]


def test_relative_preference_does_not_remove_eligible_beans() -> None:
    items = catalog(bean(1, name="기준 원두", body=2), bean(2, body=1), bean(3, body=4))
    hub = FakeHub()
    req = plan(
        parsed(
            "기준 원두보다 좀 더 묵직하게",
            target("기준 원두"),
            claim(signals={"body": "higher"}),
        ),
        items,
    )
    found = search(req, SearchConfig(limit=1), items, hub, hub, Trace())
    assert len(found.scope.options) == 2 and found.selected == ["11:3"]
    assert not hub.embeddings


def test_index_mismatch_uses_only_verified_direct_evidence() -> None:
    items = catalog(
        bean(1, story="여운"), bean(2), bean(3, story="꽃", body=5), bean(4, story="꽃")
    )
    hub = FakeHub()
    hub.pipeline(items)
    hub.rows[0] = replace(hub.rows[0], snapshot_id="different")
    req = plan(
        parsed(
            "초콜릿과 묵직한 맛",
            claim(signals={"keywords": ["초콜릿"]}),
            claim(signals={"body": "high"}),
        ),
        items,
    )
    config = SearchConfig(limit=3)
    found = search(req, config, items, hub, hub, Trace())
    assert found.degraded and found.selected == ["11:2", "11:3"]

    no_hits = parsed(
        "향긋한 디카페인",
        claim(signals={"experience": "향긋한"}),
        claim(conditions={"decaf": True}),
        claim("avoidance", signals={"keywords": ["꽃"]}),
    )
    with pytest.raises(RecommendationError, match="no_verified_evidence"):
        search(plan(no_hits, items), config, items, hub, hub, Trace())


def test_unique_products_under_budget() -> None:
    assert select(
        [["a", "b"], ["a", "c"]], {"a": 1, "b": 38, "c": 2}, SearchConfig(max_chars=4)
    ) == ["a", "c"]
