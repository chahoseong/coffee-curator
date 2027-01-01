import json
from contextlib import nullcontext
from unittest.mock import Mock

import pytest

from coffee_curator import cli
from coffee_curator.recommendation.adapters.openai_service_hub import OpenAIServiceHub
from coffee_curator.recommendation.adapters.weaviate import WeaviateRetriever
from coffee_curator.recommendation.models import RetrievedBean
from tests.fixtures.tracing import in_memory_langfuse


@pytest.fixture
def ask_adapters(monkeypatch: pytest.MonkeyPatch) -> None:
    """Log and tracing tests do not need to rebuild an index."""
    hub = Mock(embedding_model="test-vector", chat_model="test-chat")
    hub.embed_query.return_value = [1.0]
    hub.generate.return_value = "원두 1을 추천합니다."
    retriever = Mock()
    retriever.search.return_value = [
        RetrievedBean(
            101, "bean-1", "snap-1", "https://example.com/101", "상품명: 원두 1", 0.0
        )
    ]
    monkeypatch.setattr(OpenAIServiceHub, "from_environment", lambda: nullcontext(hub))
    monkeypatch.setattr(WeaviateRetriever, "from_environment", lambda: retriever)


def test_cli_ask_emits_internal_logs_when_log_level_is_explicitly_set(
    ask_adapters: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    status = cli.main(["ask", "--log-level", "INFO", "고소한 원두"])

    assert status == 0
    captured = capsys.readouterr()
    assert captured.out == "원두 1을 추천합니다.\n"
    logs = [json.loads(line) for line in captured.err.splitlines()]
    retrieved_logs = [
        entry
        for entry in logs
        if entry["event"] == "beans_retrieved" and entry["level"] == "INFO"
    ]
    assert len(retrieved_logs) == 1
    assert isinstance(retrieved_logs[0]["run_id"], str)
    assert retrieved_logs[0]["run_id"]


def test_cli_ask_correlates_beans_retrieved_log_with_langfuse_trace_id(
    ask_adapters: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from coffee_curator.recommendation.adapters import langfuse as lf_adapter

    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "true")

    client, exporter = in_memory_langfuse(release="testsha")
    monkeypatch.setattr(
        lf_adapter, "_connect_client", lambda _version: (client, "testsha")
    )

    status = cli.main(["ask", "--log-level", "INFO", "고소한 원두"])

    assert status == 0
    captured = capsys.readouterr()
    assert captured.out == "원두 1을 추천합니다.\n"
    logs = [json.loads(line) for line in captured.err.splitlines()]
    by_event = {entry["event"]: entry for entry in logs}
    assert "recommendation_traced" in by_event
    assert "beans_retrieved" in by_event

    trace_id = by_event["recommendation_traced"]["run_id"]
    assert trace_id is not None
    assert by_event["beans_retrieved"]["run_id"] == trace_id
    finished = exporter.get_finished_spans()
    assert len(finished) == 4
    root = next(s for s in finished if s.name == "recommendation")
    assert root.context is not None
    assert f"{root.context.trace_id:032x}" == trace_id


def test_cli_ask_rejects_blank_query_before_contacting_services(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fail = Mock(side_effect=AssertionError("should not be called"))
    monkeypatch.setattr(OpenAIServiceHub, "from_environment", fail)

    status = cli.main(["ask", "   "])

    assert status == 2
    fail.assert_not_called()
    assert "empty_query" in capsys.readouterr().err


def test_cli_ask_still_succeeds_and_warns_when_langfuse_config_is_missing(
    ask_adapters: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "true")
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_BASE_URL", raising=False)

    status = cli.main(["ask", "고소한 원두"])

    assert status == 0
    captured = capsys.readouterr()
    assert captured.out == "원두 1을 추천합니다.\n"
    logs = [json.loads(line) for line in captured.err.splitlines()]
    assert any(
        entry["level"] == "WARNING" and entry["event"] == "langfuse_missing_config"
        for entry in logs
    )
