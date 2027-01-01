"""Only validated readings for the same inputs can be reused across requests."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from coffee_curator.commentary import service
from coffee_curator.knowledge import load_knowledge
from coffee_curator.tracing import Trace
from tests.fixtures.curation import GUIDE, FakeHub, bean


@pytest.mark.parametrize(
    "change", ["knowledge", "model", "bean", "source", "snapshot", "prompt"]
)
def test_reading_is_reused_until_an_input_changes(
    change: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = FakeHub(GUIDE, {**GUIDE, "title": "새 해설"})
    item, repo = bean(), load_knowledge()

    def read() -> service.Reading:
        return service.explain(
            item, repo, hub, Trace(directory=tmp_path), tmp_path / "cache"
        )

    original = read()
    reused = read()
    assert not original.cached and reused.cached and original.guide == reused.guide
    assert reused.run_id != original.run_id
    assert len(hub.calls) == 1
    assert set(json.loads(hub.calls[0])) == {"bean", "knowledge"}

    if change == "knowledge":
        repo = replace(repo, content_sha256="new")
    elif change == "model":
        hub.model_name = "new"
    elif change == "bean":
        item = bean(2)
    elif change == "source":
        item = bean(story="새 원문")
    elif change == "snapshot":
        source = replace(item.product.source, snapshot_id="new")
        item = replace(item, product=replace(item.product, source=source))
    else:
        monkeypatch.setattr(service, "PROMPT", "new")
    refreshed = read()
    assert not refreshed.cached and refreshed.guide.title == "새 해설"


@pytest.mark.parametrize(
    "invalid", [{"evidence": ["S1", "F777"]}, {"paragraphs": ["첫 문단", "  "]}]
)
def test_invalid_guide_is_not_cached(
    tmp_path: Path, invalid: dict[str, object]
) -> None:
    hub = FakeHub({**GUIDE, **invalid})
    with pytest.raises(ValueError):
        service.explain(
            bean(), load_knowledge(), hub, Trace(directory=tmp_path), tmp_path / "cache"
        )
    assert not list((tmp_path / "cache").glob("*.json"))


@pytest.mark.parametrize(
    "content",
    [
        pytest.param("not json", id="broken-json"),
        pytest.param(
            json.dumps({**GUIDE, "paragraphs": [" ", ""]}), id="empty-paragraphs"
        ),
        pytest.param(json.dumps({**GUIDE, "evidence": ["S999"]}), id="stale-citation"),
    ],
)
def test_corrupt_reading_is_replaced_and_the_replacement_can_be_reused(
    tmp_path: Path, content: str
) -> None:
    hub = FakeHub(GUIDE, {**GUIDE, "title": "복구한 해설"})
    folder = tmp_path / "cache"
    item, repo = bean(), load_knowledge()

    def read() -> service.Reading:
        return service.explain(item, repo, hub, Trace(directory=tmp_path), folder)

    read()
    (path,) = folder.glob("*.json")
    path.write_text(content, encoding="utf8")
    refreshed = read()
    assert not refreshed.cached and refreshed.guide.title == "복구한 해설"
    assert read().cached and len(hub.calls) == 2


def test_cache_write_failure_still_returns_the_validated_reading(
    tmp_path: Path,
) -> None:
    blocked = tmp_path / "cache"
    blocked.write_text("occupied", encoding="utf8")
    trace = Trace(directory=tmp_path)
    reading = service.explain(bean(), load_knowledge(), FakeHub(GUIDE), trace, blocked)
    assert not reading.cached and reading.guide.title == GUIDE["title"]
    assert trace.data["cache_error"] is True
