from dataclasses import replace
from pathlib import Path

import pytest

from coffee_curator.recommendation.models import RecommendationError
from coffee_curator.recommendation.search.planning import plan
from coffee_curator.recommendation.search.service import SearchConfig, search, select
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


def test_unavailable_neighbors_do_not_consume_slots_for_either_goal(
    tmp_path: Path,
) -> None:
    hub = FakeHub()
    rejected = [bean(i, available=False) for i in range(1, 18)]
    items = catalog(
        *rejected, bean(18, story="농장의 이야기"), bean(19), bean(20, story="꽃향기")
    )
    index = FakeIndex(items)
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
    result = search(req, SearchConfig(limit=2), items, hub, index, trace)
    assert result.selected == ["11:18", "11:20"]
    assert len(result.scope.excluded) == 17
    assert index.limits == [20, 20] and hub.embeddings == [["농장", "꽃향기"]]
    assert trace.data["search"]["matches"][1]["11:18"]["농장"] == ["S1"]
    assert trace.data["semantic"]["rank_distance"][0]["11:18"][0] == 1


def test_small_eligible_set_skips_embedding_and_excludes_the_reference() -> None:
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
    index = FakeIndex(items)
    found = search(req, SearchConfig(), items, hub, index, Trace())
    assert found.selected == ["11:2"]
    assert not hub.embeddings and not index.limits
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
    index = FakeIndex(items)
    found = search(req, SearchConfig(limit=1), items, hub, index, Trace())
    assert len(found.scope.options) == 2 and found.selected == ["11:3"]
    assert not hub.embeddings


def test_index_mismatch_uses_only_verified_direct_evidence() -> None:
    items = catalog(
        bean(1, story="여운"), bean(2), bean(3, story="꽃", body=5), bean(4, story="꽃")
    )
    hub = FakeHub()
    index = FakeIndex(items)
    index.rows[0] = replace(index.rows[0], snapshot_id="different")
    req = plan(
        parsed(
            "초콜릿과 묵직한 맛",
            claim(signals={"keywords": ["초콜릿"]}),
            claim(signals={"body": "high"}),
        ),
        items,
    )
    config = SearchConfig(limit=3)
    found = search(req, config, items, hub, index, Trace())
    assert found.degraded and found.selected == ["11:2", "11:3"]


def test_index_failure_without_positive_evidence_stops_search() -> None:
    items = catalog(bean(), bean(2, story="꽃"))
    hub = FakeHub()
    config = SearchConfig(limit=1)
    index = FakeIndex({})
    no_hits = parsed(
        "향긋한 디카페인",
        claim(signals={"experience": "향긋한"}),
        claim(conditions={"decaf": True}),
        claim("avoidance", signals={"keywords": ["꽃"]}),
    )
    with pytest.raises(RecommendationError, match="no_verified_evidence"):
        search(plan(no_hits, items), config, items, hub, index, Trace())


@pytest.mark.parametrize(
    ("limit", "budget", "expected"),
    [(3, 4, ["a", "c", "d"]), (3, 3, ["a", "c"]), (2, 4, ["a", "c"])],
)
def test_round_robin_skips_duplicates_and_oversize_candidates(
    limit: int, budget: int, expected: list[str]
) -> None:
    assert (
        select(
            [["a", "b", "d"], ["a", "c"]],
            {"a": 1, "b": 5, "c": 2, "d": 1},
            SearchConfig(limit=limit, max_chars=budget),
        )
        == expected
    )


def test_embedding_starts_only_when_candidates_exceed_the_character_budget() -> None:
    from coffee_curator.ingestion.documents import build

    items = catalog(bean(), bean(2))
    size = sum(len(build(item.product).text) for item in items.values())
    request = plan(parsed("향", claim(signals={"experience": "향"})), items)
    hub, index = FakeHub(), FakeIndex(items)
    all_beans = search(
        request, SearchConfig(limit=2, max_chars=size), items, hub, index, Trace()
    )
    assert set(all_beans.selected) == set(items)
    assert not hub.embeddings and not index.limits

    ranked = search(
        request, SearchConfig(limit=2, max_chars=size - 1), items, hub, index, Trace()
    )
    assert ranked.selected == ["11:1"] and hub.embeddings == [["향"]]


def test_identical_text_is_embedded_once_while_each_claim_keeps_its_ranking() -> None:
    items = catalog(bean(), bean(2))
    req = plan(
        parsed(
            "고소함",
            claim(signals={"experience": "고소함"}),
            claim(
                "means", conditions={"body_min": 3}, signals={"experience": "고소함"}
            ),
        ),
        items,
    )
    hub, index, trace = FakeHub(), FakeIndex(items), Trace()
    search(req, SearchConfig(limit=1), items, hub, index, trace)
    assert hub.embeddings == [["고소함"]]
    assert trace.data["search"]["semantic_claims"] == [1, 2]


@pytest.mark.parametrize("corruption", ["missing", "duplicate", "text", "unknown"])
def test_any_inconsistent_row_invalidates_the_whole_semantic_ranking(
    corruption: str,
) -> None:
    items = catalog(bean(story="무관"), bean(2, story="달콤"), bean(3, story="무관"))
    index = FakeIndex(items)
    if corruption == "missing":
        index.rows.pop()
    elif corruption == "duplicate":
        index.rows[-1] = index.rows[0]
    elif corruption == "text":
        index.rows[-1] = replace(index.rows[-1], text="과거 문서")
    else:
        index.rows[-1] = replace(index.rows[-1], code="unknown")
    request = plan(parsed("달콤", claim(signals={"keywords": ["달콤"]})), items)
    trace = Trace()
    result = search(request, SearchConfig(limit=2), items, FakeHub(), index, trace)
    assert result.degraded and result.selected == ["11:2"]
    assert trace.data["search"]["vector_failure"] == (
        "incomplete_index" if corruption == "missing" else "index_mismatch"
    )
