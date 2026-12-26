import logging
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import Mock

import pytest

from coffee_curator.recommendation.adapters.langfuse import (
    LangfuseTracer,
    mask_sensitive,
)
from coffee_curator.recommendation.models import RecommendationError, RetrievedBean


@dataclass
class RecordedObservation:
    name: str
    as_type: str
    parent: str | None
    input: Any
    model: str | None
    version: str | None
    output: Any = None
    metadata: Any = None
    level: str | None = None
    status_message: str | None = None
    closed: bool = False

    def update(
        self,
        *,
        output: Any | None = None,
        metadata: Any | None = None,
        level: str | None = None,
        status_message: str | None = None,
    ) -> None:
        if output is not None:
            self.output = output
        if metadata is not None:
            self.metadata = metadata
        if level is not None:
            self.level = level
        if status_message is not None:
            self.status_message = status_message


@dataclass
class FakeLangfuseClient:
    trace_id: str = "trace-abc123"
    auth_ok: bool = True
    auth_error: Exception | None = None
    fail_on_start: set[str] = field(default_factory=set)
    fail_on_update: set[str] = field(default_factory=set)
    fail_on_exit: set[str] = field(default_factory=set)
    fail_on_flush: bool = False
    observations: list[RecordedObservation] = field(default_factory=list)
    _stack: list[str] = field(default_factory=list)
    flushed: int = 0
    shut_down: int = 0

    def auth_check(self) -> bool:
        if self.auth_error is not None:
            raise self.auth_error
        return self.auth_ok

    def get_current_trace_id(self) -> str | None:
        return self.trace_id if self._stack else None

    @contextmanager
    def start_as_current_observation(
        self,
        *,
        name: str,
        as_type: Any = "span",
        input: Any | None = None,
        output: Any | None = None,
        metadata: Any | None = None,
        version: str | None = None,
        model: str | None = None,
    ) -> Any:
        if name in self.fail_on_start:
            raise RuntimeError(f"start failed: {name}")
        parent = self._stack[-1] if self._stack else None
        obs = RecordedObservation(
            name=name,
            as_type=str(as_type),
            parent=parent,
            input=input,
            model=model,
            version=version,
            output=output,
            metadata=metadata,
        )
        if name in self.fail_on_update:
            obs.update = Mock(side_effect=RuntimeError(f"update failed: {name}"))  # type: ignore[method-assign]
        self.observations.append(obs)
        self._stack.append(name)
        try:
            yield obs
            if name in self.fail_on_exit:
                raise RuntimeError(f"exit failed: {name}")
        finally:
            obs.closed = True
            self._stack.pop()

    def flush(self) -> None:
        self.flushed += 1
        if self.fail_on_flush:
            raise RuntimeError("flush failed")

    def shutdown(self) -> None:
        self.shut_down += 1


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


def test_traced_recommendation_records_hierarchy_and_all_required_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "true")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://localhost:3000")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test-12345678")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test-12345678")

    fake = FakeLangfuseClient()
    factory = Mock(return_value=fake)
    embedder, retriever, generator = _adapters()

    with LangfuseTracer.from_environment(
        embedding_model="bge-m3",
        chat_model="exaone-4.0-32b",
        client_factory=factory,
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
        assert tracer.trace_id == "trace-abc123"

    assert result.answer == "원두 1을 추천합니다."
    assert fake.flushed == 1
    assert fake.shut_down == 1
    assert factory.call_args.kwargs["release"] == "abc1234"

    by_name = {o.name: o for o in fake.observations}
    assert list(by_name) == [
        "recommendation",
        "query-embedding",
        "weaviate-vector-search",
        "answer-generation",
    ]

    root = by_name["recommendation"]
    assert root.as_type == "span"
    assert root.parent is None
    assert root.version == "abc1234"
    assert root.input == {"query": "고소한 라테용 원두"}
    assert root.output == {"answer": "원두 1을 추천합니다."}
    assert root.closed

    emb = by_name["query-embedding"]
    assert emb.as_type == "embedding"
    assert emb.parent == "recommendation"
    assert emb.model == "bge-m3"
    assert emb.input == "고소한 라테용 원두"
    assert emb.output == {"dimensions": 1024}

    ret = by_name["weaviate-vector-search"]
    assert ret.as_type == "retriever"
    assert ret.parent == "recommendation"
    assert ret.input == {"search_method": "cosine_vector", "top_k": 5}
    assert ret.output == {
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

    gen = by_name["answer-generation"]
    assert gen.as_type == "generation"
    assert gen.parent == "recommendation"
    assert gen.model == "exaone-4.0-32b"
    assert [m["role"] for m in gen.input] == ["system", "user"]
    assert "고소한 라테용 원두" in gen.input[1]["content"]
    assert gen.output == "원두 1을 추천합니다."


def test_disabled_tracing_skips_client_initialization_without_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LANGFUSE_TRACING_ENABLED", raising=False)
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_BASE_URL", raising=False)

    factory = Mock()
    embedder, retriever, generator = _adapters()

    with LangfuseTracer.from_environment(
        embedding_model="bge-m3",
        chat_model="exaone-4.0-32b",
        client_factory=factory,
        version="abc1234",
    ) as tracer:
        assert not tracer.enabled
        result = tracer.recommend(
            "고소한 원두", embedder=embedder, retriever=retriever, generator=generator
        )

    assert result.answer == "원두 1을 추천합니다."
    factory.assert_not_called()


def test_missing_credentials_warns_and_runs_recommendation_normally(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "true")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://localhost:3000")
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)

    factory = Mock()
    embedder, retriever, generator = _adapters()

    with (
        caplog.at_level(logging.WARNING),
        LangfuseTracer.from_environment(
            embedding_model="bge-m3",
            chat_model="exaone-4.0-32b",
            client_factory=factory,
            version="abc1234",
        ) as tracer,
    ):
        assert not tracer.enabled
        result = tracer.recommend(
            "고소한 원두", embedder=embedder, retriever=retriever, generator=generator
        )

    assert result.answer == "원두 1을 추천합니다."
    factory.assert_not_called()
    assert any(r.getMessage() == "langfuse_missing_config" for r in caplog.records)


@pytest.mark.parametrize(
    ("auth_ok", "auth_error", "expected_event"),
    [
        (False, None, "langfuse_auth_failed"),
        (True, ConnectionError("refused"), "langfuse_unavailable"),
    ],
    ids=["invalid-auth", "unreachable"],
)
def test_startup_connection_or_auth_failure_warns_and_falls_back(
    auth_ok: bool,
    auth_error: Exception | None,
    expected_event: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "true")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://127.0.0.1:39999")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test-12345678")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test-12345678")

    fake = FakeLangfuseClient(auth_ok=auth_ok, auth_error=auth_error)
    embedder, retriever, generator = _adapters()

    with (
        caplog.at_level(logging.WARNING),
        LangfuseTracer.from_environment(
            embedding_model="bge-m3",
            chat_model="exaone-4.0-32b",
            client_factory=lambda **_: fake,
            version="abc1234",
        ) as tracer,
    ):
        assert not tracer.enabled
        result = tracer.recommend(
            "산미 원두", embedder=embedder, retriever=retriever, generator=generator
        )

    assert result.answer == "원두 1을 추천합니다."
    assert fake.shut_down == 1
    assert any(r.getMessage() == expected_event for r in caplog.records)


def test_runtime_observability_errors_never_duplicate_inner_calls_or_fail_recommendation(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake = FakeLangfuseClient(
        fail_on_start={"query-embedding"},
        fail_on_update={"weaviate-vector-search"},
        fail_on_exit={"answer-generation"},
        fail_on_flush=True,
    )
    embedder, retriever, generator = _adapters()

    with (
        caplog.at_level(logging.WARNING),
        LangfuseTracer(
            fake, embedding_model="bge-m3", chat_model="exaone-4.0-32b", version="abc"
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


def test_recommendation_error_propagates_and_marks_observations_as_error() -> None:
    fake = FakeLangfuseClient()
    embedder, retriever, generator = _adapters()
    generator.generate.side_effect = RecommendationError(
        "generate", "http_error", status=503
    )

    with (
        LangfuseTracer(
            fake, embedding_model="bge-m3", chat_model="exaone-4.0-32b", version="abc"
        ) as tracer,
        pytest.raises(RecommendationError) as caught,
    ):
        tracer.recommend(
            "고소한 원두", embedder=embedder, retriever=retriever, generator=generator
        )

    assert caught.value.stage == "generate"
    by_name = {o.name: o for o in fake.observations}
    assert by_name["answer-generation"].level == "ERROR"
    assert by_name["recommendation"].level == "ERROR"
    assert by_name["recommendation"].closed


def test_mask_sensitive_redacts_secrets_and_pii_while_preserving_product_urls() -> None:
    sample = {
        "Authorization": "Bearer super-secret-value",
        "query": "내 이메일 user@example.com, 연락처 010-1234-5678, 키 sk-lf-1234567890",
        "pageUrl": "https://unspecialty.com/product/detail.html?product_no=1148",
        "nested": ["Bearer token-xyz", "pk-lf-abcdefghij", "고소한 아몬드"],
    }

    masked = mask_sensitive(data=sample)

    assert masked["Authorization"] == "[REDACTED]"
    assert "user@example.com" not in masked["query"]
    assert "010-1234-5678" not in masked["query"]
    assert "sk-lf-1234567890" not in masked["query"]
    assert (
        masked["pageUrl"]
        == "https://unspecialty.com/product/detail.html?product_no=1148"
    )
    assert masked["nested"] == ["Bearer [REDACTED]", "[REDACTED_KEY]", "고소한 아몬드"]
