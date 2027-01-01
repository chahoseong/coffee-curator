import json
from pathlib import Path
from unittest.mock import MagicMock

from coffee_curator.tracing import Trace
from tests.fixtures.curation import FakeHub, bean, catalog, claim, draft, response
from tests.fixtures.tracing import in_memory_langfuse


def test_trace_unavailable_does_not_repeat_work_or_expose_sensitive_content(
    tmp_path: Path,
) -> None:
    client = MagicMock()
    client.start_as_current_observation.side_effect = RuntimeError("offline")
    trace = Trace(client, tmp_path)
    hub = FakeHub(response(claim("drinking_context", "블랙")), draft())
    app = hub.pipeline(catalog(bean()))
    result = app.recommend("someone@example.com 블랙 커피", trace)
    assert len(hub.calls) == 2
    log = (tmp_path / f"{result.run_id}.json").read_text(encoding="utf8")
    assert "someone@example.com" not in log
    record = json.loads(log)
    assert record["understanding"]["usage"]["total"] == 12
    candidate = record["mediation"]["input"]["candidates"][0]
    assert "id" not in candidate and candidate["name"] == "원두 1 (원두)"
    assert record["validation"]["resolved_cards"] == ["11:1"]
    assert record["search"]["mode"] == "all"
    assert record["result"]["ids"] == ["11:1"]


def test_langfuse_generation_and_retrieval_are_linked(tmp_path: Path) -> None:
    client, exporter = in_memory_langfuse()
    trace = Trace(client, tmp_path)
    pipe = FakeHub(response(claim("drinking_context", "드립")), draft()).pipeline(
        catalog(bean())
    )
    try:
        pipe.recommend("드립 원두", trace)
        client.flush()
    finally:
        client.shutdown()
    spans = {s.name: s for s in exporter.get_finished_spans()}
    root = spans["recommend"]
    assert root.context and f"{root.context.trace_id:032x}" == trace.data["trace_id"]
    for name, kind in (
        ("understanding", "generation"),
        ("retrieval", "retriever"),
        ("mediation", "generation"),
    ):
        span = spans[name]
        assert span.parent and span.parent.span_id == root.context.span_id
        assert span.attributes and span.attributes["langfuse.observation.type"] == kind
