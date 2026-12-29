import json
from unittest.mock import Mock

import httpx2
import pytest
from weaviate import WeaviateClient

from coffee_curator import cli
from coffee_curator.ingestion.adapters.weaviate import WeaviateIndex
from coffee_curator.ingestion.documents import Document
from coffee_curator.ingestion.ports import EmbeddedDocument
from coffee_curator.recommendation.adapters.openai_service_hub import OpenAIServiceHub
from coffee_curator.recommendation.adapters.weaviate import WeaviateRetriever
from coffee_curator.recommendation.models import RecommendationError


def _doc(idx: int, vector: list[float]) -> EmbeddedDocument:
    return EmbeddedDocument(
        Document(
            product_no=100 + idx,
            code=f"bean-{idx}",
            snapshot_id="snap-1",
            page_url=f"https://unspecialty.com/product/detail.html?product_no={100 + idx}",
            text=f"상품명: 원두 {idx}\n컵 노트: 견과류",
        ),
        vector,
    )


def test_retriever_returns_top_5_ordered_by_cosine_distance_with_page_url(
    vector_db: WeaviateClient,
) -> None:
    rows = [
        _doc(1, [1.0, 0.0]),
        _doc(2, [0.9, 0.1]),
        _doc(3, [0.7, 0.7]),
        _doc(4, [0.1, 0.9]),
        _doc(5, [0.0, 1.0]),
        _doc(6, [-1.0, 0.0]),
    ]
    WeaviateIndex.from_environment().replace(rows)

    found = WeaviateRetriever.from_environment().search([1.0, 0.0], limit=5)

    assert len(found) == 5
    assert [bean.code for bean in found] == [
        "bean-1",
        "bean-2",
        "bean-3",
        "bean-4",
        "bean-5",
    ]
    assert (
        found[0].page_url
        == "https://unspecialty.com/product/detail.html?product_no=101"
    )
    assert found[0].display_name == "원두 1"
    assert found[0].distance == pytest.approx(0.0, abs=1e-6)


def test_retriever_fails_clearly_when_index_does_not_exist(
    vector_db: WeaviateClient,
) -> None:
    with pytest.raises(RecommendationError) as caught:
        WeaviateRetriever.from_environment().search([1.0, 0.0], limit=5)

    assert caught.value.stage == "retrieve"
    assert caught.value.reason == "index_not_found"


def test_retriever_reports_indexed_snapshot_ids(
    vector_db: WeaviateClient,
) -> None:
    WeaviateIndex.from_environment().replace([_doc(1, [1.0, 0.0]), _doc(2, [0.9, 0.1])])

    assert WeaviateRetriever.from_environment().indexed_snapshot_ids() == {"snap-1"}


def test_cli_ask_outputs_only_generated_answer_and_hides_info_logs_by_default(
    vector_db: WeaviateClient,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vec = [1.0] + [0.0] * 1023
    WeaviateIndex.from_environment().replace(
        [_doc(1, vec), _doc(2, [0.9, 0.1] + [0.0] * 1022)]
    )

    def respond(request: httpx2.Request) -> httpx2.Response:
        if str(request.url).endswith("/embeddings"):
            return httpx2.Response(200, json={"data": [{"index": 0, "embedding": vec}]})
        payload = json.loads(request.content)
        assert "원두 1" in payload["messages"][1]["content"]
        return httpx2.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": (
                                "고소한 라테에 원두 1을 추천합니다.\n"
                                "출처: https://unspecialty.com/product/detail.html?product_no=101"
                            )
                        }
                    }
                ]
            },
        )

    hub = OpenAIServiceHub(
        "https://hub.test/v1",
        "bge-m3",
        "exaone-4.0-32b",
        "secret-key",
        transport=httpx2.MockTransport(respond),
    )
    monkeypatch.setattr(OpenAIServiceHub, "from_environment", lambda: hub)

    status = cli.main(["ask", "고소한 라테 원두 추천해 주세요"])

    assert status == 0
    captured = capsys.readouterr()
    assert captured.out == (
        "고소한 라테에 원두 1을 추천합니다.\n"
        "출처: https://unspecialty.com/product/detail.html?product_no=101\n"
    )
    assert "원두 2" not in captured.out
    assert captured.err == ""
    assert "secret-key" not in captured.out + captured.err


def test_cli_ask_emits_internal_logs_when_log_level_is_explicitly_set(
    vector_db: WeaviateClient,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vec = [1.0] + [0.0] * 1023
    WeaviateIndex.from_environment().replace([_doc(1, vec)])

    def respond(request: httpx2.Request) -> httpx2.Response:
        if str(request.url).endswith("/embeddings"):
            return httpx2.Response(200, json={"data": [{"index": 0, "embedding": vec}]})
        return httpx2.Response(
            200,
            json={"choices": [{"message": {"content": "원두 1을 추천합니다."}}]},
        )

    hub = OpenAIServiceHub(
        "https://hub.test/v1",
        "bge-m3",
        "exaone-4.0-32b",
        "secret-key",
        transport=httpx2.MockTransport(respond),
    )
    monkeypatch.setattr(OpenAIServiceHub, "from_environment", lambda: hub)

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
    vector_db: WeaviateClient,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from uuid import uuid4

    from langfuse import Langfuse
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    from coffee_curator.recommendation.adapters import langfuse as lf_adapter

    vec = [1.0] + [0.0] * 1023
    WeaviateIndex.from_environment().replace([_doc(1, vec)])
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "true")

    exporter = InMemorySpanExporter()
    client = Langfuse(
        public_key=f"pk-lf-test-{uuid4().hex}",
        secret_key="sk-lf-test-12345678",
        base_url="http://127.0.0.1:1",
        tracer_provider=TracerProvider(),
        span_exporter=exporter,
        mask=lf_adapter.mask_sensitive,
        release="testsha",
    )
    monkeypatch.setattr(
        lf_adapter, "_connect_client", lambda _version: (client, "testsha")
    )

    def respond(request: httpx2.Request) -> httpx2.Response:
        if str(request.url).endswith("/embeddings"):
            return httpx2.Response(200, json={"data": [{"index": 0, "embedding": vec}]})
        return httpx2.Response(
            200,
            json={"choices": [{"message": {"content": "원두 1을 추천합니다."}}]},
        )

    hub = OpenAIServiceHub(
        "https://hub.test/v1",
        "bge-m3",
        "exaone-4.0-32b",
        "secret-key",
        transport=httpx2.MockTransport(respond),
    )
    monkeypatch.setattr(OpenAIServiceHub, "from_environment", lambda: hub)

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
    vector_db: WeaviateClient,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vec = [1.0] + [0.0] * 1023
    WeaviateIndex.from_environment().replace([_doc(1, vec)])
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "true")
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_BASE_URL", raising=False)

    def respond(request: httpx2.Request) -> httpx2.Response:
        if str(request.url).endswith("/embeddings"):
            return httpx2.Response(200, json={"data": [{"index": 0, "embedding": vec}]})
        return httpx2.Response(
            200,
            json={"choices": [{"message": {"content": "원두 1을 추천합니다."}}]},
        )

    hub = OpenAIServiceHub(
        "https://hub.test/v1",
        "bge-m3",
        "exaone-4.0-32b",
        "secret-key",
        transport=httpx2.MockTransport(respond),
    )
    monkeypatch.setattr(OpenAIServiceHub, "from_environment", lambda: hub)

    status = cli.main(["ask", "고소한 원두"])

    assert status == 0
    captured = capsys.readouterr()
    assert captured.out == "원두 1을 추천합니다.\n"
    logs = [json.loads(line) for line in captured.err.splitlines()]
    assert any(
        entry["level"] == "WARNING" and entry["event"] == "langfuse_missing_config"
        for entry in logs
    )
