"""HTTP contracts of the current query embedder and mediation writer."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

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


def test_chat_and_batch_embeddings_share_pacing_and_restore_input_order() -> None:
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
        payload = json.loads(request.content)
        assert request.headers["Authorization"] == "Bearer sk-secret"
        if request.url.path.endswith("/embeddings"):
            assert payload == {"model": "bge-m3", "input": ["q1", "q2"]}
            return httpx2.Response(
                200,
                json={
                    "data": [
                        {"index": 1, "embedding": [0.2] * EMBEDDING_DIMENSIONS},
                        {"index": 0, "embedding": [0.1] * EMBEDDING_DIMENSIONS},
                    ]
                },
            )
        assert request.url.path == "/v1/chat/completions"
        assert payload["response_format"] == {"type": "json_object"}
        assert payload["messages"] == [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "user"},
        ]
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


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        pytest.param([], "unexpected_embedding_count", id="missing"),
        pytest.param(
            [{"index": 0, "embedding": [1.0] * 1024}] * 2,
            "invalid_embedding_index",
            id="duplicate-index",
        ),
        pytest.param(
            [{"index": 0, "embedding": [1.0]}] * 2,
            "unexpected_dimensions",
            id="short-vector",
        ),
        pytest.param(
            [{"index": 0, "embedding": [0.0] * 1024}] * 2,
            "invalid_vector",
            id="zero-vector",
        ),
    ],
)
def test_invalid_embedding_batch_is_rejected_without_retry(
    data: object, reason: str
) -> None:
    send = Mock(return_value=httpx2.Response(200, json={"data": data}))
    with (
        MediationHub(
            "https://hub.test/v1",
            "chat",
            "embed",
            "dummy",
            transport=httpx2.MockTransport(send),
        ) as hub,
        pytest.raises(MediationError, match=reason),
    ):
        hub.embed_queries(["a", "b"])
    send.assert_called_once()


@pytest.mark.parametrize(
    ("content", "finish", "reason"),
    [
        ("", "length", "max_tokens_exhausted"),
        ("{}", "length", "truncated_completion"),
        ("  ", "stop", "empty_completion_content"),
    ],
)
def test_incomplete_chat_output_is_never_treated_as_a_draft(
    content: str, finish: str, reason: str
) -> None:
    reply = {"choices": [{"message": {"content": content}, "finish_reason": finish}]}
    with (
        MediationHub(
            "https://hub.test/v1",
            "chat",
            "embed",
            "dummy",
            transport=httpx2.MockTransport(lambda _: httpx2.Response(200, json=reply)),
        ) as hub,
        pytest.raises(MediationError, match=reason),
    ):
        hub.complete_json("system", "request")


@pytest.mark.parametrize(("status", "attempts"), [(403, 1), (429, 3)])
def test_retry_budget_and_failure_do_not_expose_provider_body(
    status: int, attempts: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "coffee_curator.recommendation.mediation.adapters.openai_service_hub.time",
        SimpleNamespace(sleep=Mock()),
    )
    send = Mock(side_effect=lambda _: httpx2.Response(status, text="private-response"))
    with (
        MediationHub(
            "https://hub.test/v1",
            "chat",
            "embed",
            "secret-key",
            transport=httpx2.MockTransport(send),
        ) as hub,
        pytest.raises(MediationError) as caught,
    ):
        hub.complete_json("system", "request")
    assert caught.value.status == status and send.call_count == attempts
    assert "private-response" not in str(caught.value) and "secret-key" not in str(
        caught.value
    )
