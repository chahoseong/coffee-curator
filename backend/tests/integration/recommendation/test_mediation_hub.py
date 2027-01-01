"""Integration tests for Mediation Hub adapter, HUB_CHAT_MODEL unification, and curate CLI."""

import httpx2
import pytest

from coffee_curator.recommendation.mediation.adapters.openai_service_hub import (
    EMBEDDING_DIMENSIONS,
)
from coffee_curator.recommendation.mediation.adapters.openai_service_hub import (
    OpenAIServiceHub as MediationHub,
)
from coffee_curator.recommendation.mediation.models import MediationError
from coffee_curator.understanding.adapters.openai_service_hub import (
    OpenAIServiceHub as UnderstandingHub,
)
from coffee_curator.understanding.adapters.openai_service_hub import RequestPacer


def test_hub_blocks_external_http_and_unifies_on_hub_chat_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(MediationError) as exc_info:
        MediationHub(
            "http://example.com/v1", "qwen3-next-80b", "bge-m3", "sk-secret-key"
        )
    assert exc_info.value.stage == "configure"
    assert exc_info.value.kind == "input"
    assert "sk-secret-key" not in str(exc_info.value)

    monkeypatch.setenv("HUB_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setenv("HUB_CHAT_MODEL", "qwen3-next-80b")
    monkeypatch.setenv("HUB_EMBEDDING_MODEL", "bge-m3")
    monkeypatch.setenv("HUB_API_KEY", "sk-secret")
    monkeypatch.setenv("HUB_UNDERSTANDING_MODEL", "should-be-ignored")

    with (
        UnderstandingHub.from_environment() as u_hub,
        MediationHub.from_environment() as m_hub,
    ):
        assert u_hub.model_name == "qwen3-next-80b"
        assert m_hub.model_name == "qwen3-next-80b"
        assert m_hub.embedding_model == "bge-m3"


def test_batch_embeddings_and_shared_pacer_across_all_stages() -> None:
    now = 0.0
    sleeps: list[float] = []

    def fake_clock() -> float:
        return now

    def fake_sleep(seconds: float) -> None:
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal now
        now += 1.0
        if request.url.path.endswith("/embeddings"):
            return httpx2.Response(
                200,
                json={
                    "data": [
                        {"index": 1, "embedding": [0.2] * EMBEDDING_DIMENSIONS},
                        {"index": 0, "embedding": [0.1] * EMBEDDING_DIMENSIONS},
                    ]
                },
            )
        return httpx2.Response(
            200,
            json={
                "choices": [
                    {"finish_reason": "stop", "message": {"content": '{"ok": true}'}}
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            },
        )

    pacer = RequestPacer(6.0, clock=fake_clock, sleep=fake_sleep)
    with MediationHub(
        "http://127.0.0.1:8000/v1",
        "qwen3-next-80b",
        "bge-m3",
        "sk-secret",
        pacer=pacer,
        transport=httpx2.MockTransport(handler),
    ) as hub:
        resp = hub.complete_json("sys", "user")
        vectors = hub.embed_queries(["q1", "q2"])

    assert resp.content == '{"ok": true}'
    assert len(vectors) == 2
    assert vectors[0][0] == pytest.approx(0.1)
    assert vectors[1][0] == pytest.approx(0.2)
    assert sleeps == [pytest.approx(5.0)]
