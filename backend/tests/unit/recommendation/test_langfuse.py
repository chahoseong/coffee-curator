import json
import logging
import subprocess
import sys
from contextlib import contextmanager
from typing import Any
from unittest.mock import Mock
from uuid import uuid4

import pytest
from langfuse import Langfuse
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from coffee_curator.log_context import bind_run_id, current_run_id
from coffee_curator.recommendation.adapters import langfuse as lf_adapter
from coffee_curator.recommendation.adapters.langfuse import (
    LangfuseTracer,
    mask_sensitive,
)
from coffee_curator.recommendation.models import RecommendationError, RetrievedBean


def _in_memory_langfuse(
    *, release: str = "abc1234"
) -> tuple[Langfuse, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    client = Langfuse(
        public_key=f"pk-lf-test-{uuid4().hex}",
        secret_key="sk-lf-test-12345678",
        base_url="http://127.0.0.1:1",
        tracer_provider=TracerProvider(),
        span_exporter=exporter,
        mask=mask_sensitive,
        release=release,
    )
    return client, exporter


def _bean(idx: int) -> RetrievedBean:
    return RetrievedBean(
        product_no=100 + idx,
        code=f"bean-{idx}",
        snapshot_id="snap-2026",
        page_url=f"https://unspecialty.com/product/detail.html?product_no={100 + idx}",
        text=f"상품명: 원두 {idx}\n컵 노트: 견과류",
        distance=0.1 * idx,
    )


def _adapters() -> tuple[Mock, Mock, Mock]:
    embedder = Mock()
    embedder.embed_query.return_value = [0.5] * 1024
    retriever = Mock()
    retriever.search.return_value = [_bean(1), _bean(2)]
    generator = Mock()
    generator.generate.return_value = "원두 1을 추천합니다."
    return embedder, retriever, generator


def _span_map(exporter: InMemorySpanExporter) -> dict[str, ReadableSpan]:
    return {span.name: span for span in exporter.get_finished_spans()}


def _attr(span: ReadableSpan, key: str) -> Any:
    assert span.attributes is not None
    return span.attributes.get(key)


@contextmanager
def _capture_events() -> Any:
    events: list[tuple[str, str | None]] = []

    class _Recorder(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            run_id = getattr(record, "run_id", None) or current_run_id()
            events.append((record.getMessage(), run_id))

    handler = _Recorder()
    root_logger = logging.getLogger("coffee_curator")
    previous_level = root_logger.level
    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(handler)
    try:
        yield events
    finally:
        root_logger.removeHandler(handler)
        root_logger.setLevel(previous_level)


def test_traced_recommendation_records_hierarchy_and_all_required_fields() -> None:
    client, exporter = _in_memory_langfuse(release="abc1234")
    embedder, retriever, generator = _adapters()

    with LangfuseTracer(
        client,
        embedding_model="bge-m3",
        chat_model="exaone-4.0-32b",
        version="abc1234",
    ) as tracer:
        assert tracer.enabled
        result = tracer.recommend(
            "고소한 라테용 원두",
            embedder=embedder,
            retriever=retriever,
            generator=generator,
            top_k=5,
        )
        assert tracer.trace_id is not None

    assert result.answer == "원두 1을 추천합니다."
    spans = _span_map(exporter)
    assert set(spans) == {
        "recommendation",
        "query-embedding",
        "weaviate-vector-search",
        "answer-generation",
    }

    root = spans["recommendation"]
    root_id = root.context.span_id if root.context else None
    assert root.parent is None
    assert _attr(root, "langfuse.observation.type") == "span"
    assert _attr(root, "langfuse.version") == "abc1234"
    assert _attr(root, "langfuse.release") == "abc1234"
    assert json.loads(_attr(root, "langfuse.observation.input")) == {
        "query": "고소한 라테용 원두"
    }
    assert json.loads(_attr(root, "langfuse.observation.output")) == {
        "answer": "원두 1을 추천합니다."
    }

    emb = spans["query-embedding"]
    assert emb.parent is not None and emb.parent.span_id == root_id
    assert _attr(emb, "langfuse.observation.type") == "embedding"
    assert _attr(emb, "langfuse.observation.model.name") == "bge-m3"
    assert _attr(emb, "langfuse.observation.input") == "고소한 라테용 원두"
    assert json.loads(_attr(emb, "langfuse.observation.output")) == {"dimensions": 1024}

    ret = spans["weaviate-vector-search"]
    assert ret.parent is not None and ret.parent.span_id == root_id
    assert _attr(ret, "langfuse.observation.type") == "retriever"
    assert json.loads(_attr(ret, "langfuse.observation.input")) == {
        "search_method": "cosine_vector",
        "top_k": 5,
    }
    assert json.loads(_attr(ret, "langfuse.observation.output")) == {
        "candidates": [
            {
                "rank": 1,
                "productNo": 101,
                "code": "bean-1",
                "name": "원두 1",
                "distance": 0.1,
                "text": "상품명: 원두 1\n컵 노트: 견과류",
                "pageUrl": "https://unspecialty.com/product/detail.html?product_no=101",
                "snapshotId": "snap-2026",
            },
            {
                "rank": 2,
                "productNo": 102,
                "code": "bean-2",
                "name": "원두 2",
                "distance": 0.2,
                "text": "상품명: 원두 2\n컵 노트: 견과류",
                "pageUrl": "https://unspecialty.com/product/detail.html?product_no=102",
                "snapshotId": "snap-2026",
            },
        ]
    }

    gen = spans["answer-generation"]
    assert gen.parent is not None and gen.parent.span_id == root_id
    assert _attr(gen, "langfuse.observation.type") == "generation"
    assert _attr(gen, "langfuse.observation.model.name") == "exaone-4.0-32b"
    gen_input = json.loads(_attr(gen, "langfuse.observation.input"))
    assert [m["role"] for m in gen_input] == ["system", "user"]
    assert "고소한 라테용 원두" in gen_input[1]["content"]
    assert _attr(gen, "langfuse.observation.output") == "원두 1을 추천합니다."


def test_observation_update_failure_still_closes_span_and_preserves_hierarchy(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    client, exporter = _in_memory_langfuse()
    embedder, retriever, generator = _adapters()
    original_start = client.start_as_current_observation

    @contextmanager
    def fail_retriever_update(*args: Any, **kwargs: Any) -> Any:
        with original_start(*args, **kwargs) as obs:
            if kwargs.get("name") == "weaviate-vector-search":
                monkeypatch.setattr(
                    obs, "update", Mock(side_effect=RuntimeError("update failed"))
                )
            yield obs

    monkeypatch.setattr(client, "start_as_current_observation", fail_retriever_update)

    with (
        caplog.at_level(logging.WARNING),
        LangfuseTracer(
            client,
            embedding_model="bge-m3",
            chat_model="exaone-4.0-32b",
            version="abc1234",
        ) as tracer,
    ):
        result = tracer.recommend(
            "고소한 원두", embedder=embedder, retriever=retriever, generator=generator
        )

    assert result.answer == "원두 1을 추천합니다."
    embedder.embed_query.assert_called_once_with("고소한 원두")
    retriever.search.assert_called_once()
    generator.generate.assert_called_once()

    spans = _span_map(exporter)
    assert set(spans) == {
        "recommendation",
        "query-embedding",
        "weaviate-vector-search",
        "answer-generation",
    }
    root_id = spans["recommendation"].context.span_id
    assert spans["weaviate-vector-search"].parent is not None
    assert spans["weaviate-vector-search"].parent.span_id == root_id
    # Generation must remain a direct child of recommendation, not the failed retriever.
    assert spans["answer-generation"].parent is not None
    assert spans["answer-generation"].parent.span_id == root_id
    assert any(
        r.getMessage() == "langfuse_observation_update_failed" for r in caplog.records
    )


def test_root_observation_start_failure_skips_child_traces_and_keeps_fallback_run_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, exporter = _in_memory_langfuse()
    embedder, retriever, generator = _adapters()
    original_start = client.start_as_current_observation

    def fail_root_only(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("name") == "recommendation":
            raise RuntimeError("root start failed")
        return original_start(*args, **kwargs)

    monkeypatch.setattr(client, "start_as_current_observation", fail_root_only)

    with (
        _capture_events() as events,
        bind_run_id("fallback-run-id"),
        LangfuseTracer(
            client,
            embedding_model="bge-m3",
            chat_model="exaone-4.0-32b",
            version="abc1234",
        ) as tracer,
    ):
        result = tracer.recommend(
            "고소한 원두", embedder=embedder, retriever=retriever, generator=generator
        )
        assert tracer.trace_id is None

    assert result.answer == "원두 1을 추천합니다."
    assert exporter.get_finished_spans() == ()
    embedder.embed_query.assert_called_once_with("고소한 원두")
    retriever.search.assert_called_once()
    generator.generate.assert_called_once()
    by_event = dict(events)
    assert by_event["langfuse_observation_start_failed"] == "fallback-run-id"
    assert by_event["beans_retrieved"] == "fallback-run-id"
    assert current_run_id() is None


@pytest.mark.parametrize(
    ("failure_point", "expected_warning"),
    [
        ("update", "langfuse_observation_update_failed"),
        ("exit", "langfuse_observation_end_failed"),
        ("flush", "langfuse_flush_failed"),
    ],
    ids=["root-update", "root-exit", "flush"],
)
def test_root_lifecycle_warnings_keep_trace_id_and_restore_context_after_exit(
    failure_point: str,
    expected_warning: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = _in_memory_langfuse()
    embedder, retriever, generator = _adapters()
    original_start = client.start_as_current_observation

    @contextmanager
    def fault_on_root(*args: Any, **kwargs: Any) -> Any:
        with original_start(*args, **kwargs) as obs:
            if kwargs.get("name") == "recommendation" and failure_point == "update":
                monkeypatch.setattr(
                    obs, "update", Mock(side_effect=RuntimeError("root update failed"))
                )
            yield obs
            if kwargs.get("name") == "recommendation" and failure_point == "exit":
                raise RuntimeError("root exit failed")

    if failure_point in {"update", "exit"}:
        monkeypatch.setattr(client, "start_as_current_observation", fault_on_root)
    if failure_point == "flush":
        monkeypatch.setattr(
            client, "flush", Mock(side_effect=RuntimeError("flush failed"))
        )

    with _capture_events() as events, bind_run_id("outer-fallback-id"):
        with LangfuseTracer(
            client,
            embedding_model="bge-m3",
            chat_model="exaone-4.0-32b",
            version="abc1234",
        ) as tracer:
            result = tracer.recommend(
                "고소한 원두",
                embedder=embedder,
                retriever=retriever,
                generator=generator,
            )
            trace_id = tracer.trace_id
        assert current_run_id() == "outer-fallback-id"

    assert current_run_id() is None
    assert result.answer == "원두 1을 추천합니다."
    assert trace_id is not None and trace_id != "outer-fallback-id"
    by_event = dict(events)
    assert by_event["recommendation_traced"] == trace_id
    assert by_event["beans_retrieved"] == trace_id
    assert by_event[expected_warning] == trace_id


def test_start_exit_and_flush_failures_never_duplicate_inner_calls(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    client, _ = _in_memory_langfuse()
    embedder, retriever, generator = _adapters()
    original_start = client.start_as_current_observation

    @contextmanager
    def flaky_start(*args: Any, **kwargs: Any) -> Any:
        name = kwargs.get("name")
        if name == "query-embedding":
            raise RuntimeError("start failed")
        with original_start(*args, **kwargs) as obs:
            yield obs
            if name == "answer-generation":
                raise RuntimeError("exit failed")

    monkeypatch.setattr(client, "start_as_current_observation", flaky_start)
    monkeypatch.setattr(client, "flush", Mock(side_effect=RuntimeError("flush failed")))

    with (
        caplog.at_level(logging.WARNING),
        LangfuseTracer(
            client,
            embedding_model="bge-m3",
            chat_model="exaone-4.0-32b",
            version="abc",
        ) as tracer,
    ):
        result = tracer.recommend(
            "고소한 원두", embedder=embedder, retriever=retriever, generator=generator
        )

    assert result.answer == "원두 1을 추천합니다."
    embedder.embed_query.assert_called_once_with("고소한 원두")
    retriever.search.assert_called_once()
    generator.generate.assert_called_once()
    events = {r.getMessage() for r in caplog.records}
    assert "langfuse_observation_start_failed" in events
    assert "langfuse_observation_end_failed" in events
    assert "langfuse_flush_failed" in events


def test_recommendation_error_propagates_and_closes_spans_with_error_level() -> None:
    client, exporter = _in_memory_langfuse()
    embedder, retriever, generator = _adapters()
    generator.generate.side_effect = RecommendationError(
        "generate", "http_error", status=503
    )

    with (
        LangfuseTracer(
            client,
            embedding_model="bge-m3",
            chat_model="exaone-4.0-32b",
            version="abc",
        ) as tracer,
        pytest.raises(RecommendationError) as caught,
    ):
        tracer.recommend(
            "고소한 원두", embedder=embedder, retriever=retriever, generator=generator
        )

    assert caught.value.stage == "generate"
    spans = _span_map(exporter)
    assert _attr(spans["answer-generation"], "langfuse.observation.level") == "ERROR"
    assert _attr(spans["recommendation"], "langfuse.observation.level") == "ERROR"


def test_disabled_tracing_skips_sdk_import_and_git_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LANGFUSE_TRACING_ENABLED", raising=False)
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_BASE_URL", raising=False)

    git_mock = Mock(side_effect=AssertionError("git should not be called"))
    monkeypatch.setattr(lf_adapter, "_git_commit", git_mock)
    embedder, retriever, generator = _adapters()

    with LangfuseTracer.from_environment(
        embedding_model="bge-m3", chat_model="exaone-4.0-32b"
    ) as tracer:
        assert not tracer.enabled
        result = tracer.recommend(
            "고소한 원두", embedder=embedder, retriever=retriever, generator=generator
        )

    assert result.answer == "원두 1을 추천합니다."
    git_mock.assert_not_called()

    # Verify in a fresh interpreter that importing the adapter and disabling tracing
    # never imports the langfuse SDK at runtime.
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from coffee_curator.recommendation.adapters.langfuse import LangfuseTracer; "
                "t = LangfuseTracer.from_environment(embedding_model='bge-m3', chat_model='exaone-4.0-32b'); "
                "assert not t.enabled and 'langfuse' not in sys.modules"
            ),
        ],
        check=True,
        timeout=15,
    )


def test_missing_credentials_warns_and_skips_git_and_sdk(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "true")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://localhost:3000")
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)

    git_mock = Mock(side_effect=AssertionError("git should not be called"))
    monkeypatch.setattr(lf_adapter, "_git_commit", git_mock)
    embedder, retriever, generator = _adapters()

    with (
        caplog.at_level(logging.WARNING),
        LangfuseTracer.from_environment(
            embedding_model="bge-m3", chat_model="exaone-4.0-32b"
        ) as tracer,
    ):
        assert not tracer.enabled
        result = tracer.recommend(
            "고소한 원두", embedder=embedder, retriever=retriever, generator=generator
        )

    assert result.answer == "원두 1을 추천합니다."
    git_mock.assert_not_called()
    assert any(r.getMessage() == "langfuse_missing_config" for r in caplog.records)


@pytest.mark.parametrize(
    ("auth_side_effect", "expected_event"),
    [
        (lambda: False, "langfuse_auth_failed"),
        (Mock(side_effect=ConnectionError("refused")), "langfuse_unavailable"),
    ],
    ids=["invalid-auth", "unreachable"],
)
def test_startup_connection_or_auth_failure_warns_and_falls_back(
    auth_side_effect: Any,
    expected_event: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "true")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://127.0.0.1:39999")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test-12345678")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test-12345678")

    stub_client = Mock()
    stub_client.auth_check.side_effect = auth_side_effect
    monkeypatch.setattr("langfuse.Langfuse", Mock(return_value=stub_client))
    embedder, retriever, generator = _adapters()

    with (
        caplog.at_level(logging.WARNING),
        LangfuseTracer.from_environment(
            embedding_model="bge-m3", chat_model="exaone-4.0-32b", version="abc1234"
        ) as tracer,
    ):
        assert not tracer.enabled
        result = tracer.recommend(
            "산미 원두", embedder=embedder, retriever=retriever, generator=generator
        )

    assert result.answer == "원두 1을 추천합니다."
    stub_client.shutdown.assert_called_once()
    assert any(r.getMessage() == expected_event for r in caplog.records)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("dev@example.com으로 연락주세요", "[REDACTED_EMAIL]으로 연락주세요"),
        ("이메일dev@example.com입니다", "이메일[REDACTED_EMAIL]입니다"),
        ("010-0000-0000입니다", "[REDACTED_PHONE]입니다"),
        ("연락처01012345678로 주세요", "연락처[REDACTED_PHONE]로 주세요"),
        ("sk-test-0000000000입니다", "[REDACTED_KEY]입니다"),
        ("키pk-lf-abcdefgh1234로 인증", "키[REDACTED_KEY]로 인증"),
        ("Bearer secret.token입니다", "Bearer [REDACTED]입니다"),
        (
            "https://unspecialty.com/product/detail.html?product_no=1148",
            "https://unspecialty.com/product/detail.html?product_no=1148",
        ),
        (
            "산미 4/5, 아그트론 98.8, 고도 2,000m, 코코아와 견과류",
            "산미 4/5, 아그트론 98.8, 고도 2,000m, 코코아와 견과류",
        ),
    ],
)
def test_mask_sensitive_handles_korean_particles_and_preserves_coffee_data(
    raw: str, expected: str
) -> None:
    assert mask_sensitive(data=raw) == expected


def test_mask_sensitive_is_applied_to_exported_langfuse_spans() -> None:
    client, exporter = _in_memory_langfuse()
    embedder, retriever, generator = _adapters()
    query = "dev@example.com으로 010-0000-0000입니다 sk-test-0000000000입니다 추천해줘"

    with LangfuseTracer(
        client, embedding_model="bge-m3", chat_model="exaone-4.0-32b", version="abc"
    ) as tracer:
        tracer.recommend(
            query, embedder=embedder, retriever=retriever, generator=generator
        )

    spans = _span_map(exporter)
    root_query = json.loads(
        _attr(spans["recommendation"], "langfuse.observation.input")
    )["query"]
    emb_input = _attr(spans["query-embedding"], "langfuse.observation.input")
    for recorded in (root_query, emb_input):
        assert "dev@example.com" not in recorded
        assert "010-0000-0000" not in recorded
        assert "sk-test-0000000000" not in recorded
        assert "[REDACTED_EMAIL]으로" in recorded
        assert "[REDACTED_PHONE]입니다" in recorded
        assert "[REDACTED_KEY]입니다" in recorded
    ret_output = _attr(spans["weaviate-vector-search"], "langfuse.observation.output")
    assert "https://unspecialty.com/product/detail.html?product_no=101" in ret_output
