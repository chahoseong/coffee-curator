import json
from pathlib import Path
from unittest.mock import MagicMock

from coffee_curator.tracing import Trace
from tests.fixtures.curation import FakeHub, bean, catalog, claim, draft, response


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
    client = MagicMock()
    client.get_current_trace_id.return_value = "abc"
    trace = Trace(client, tmp_path)
    pipe = FakeHub(response(claim("drinking_context", "드립")), draft()).pipeline(
        catalog(bean())
    )
    pipe.recommend("드립 원두", trace)
    assert trace.data["trace_id"] == "abc"
    assert [
        call.kwargs["as_type"]
        for call in client.start_as_current_observation.call_args_list
    ] == ["span", "generation", "span", "retriever", "generation", "span"]
