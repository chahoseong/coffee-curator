import json
from types import SimpleNamespace
from unittest.mock import Mock

import httpx2
import pytest

from coffee_curator.recommendation.adapters.openai_service_hub import OpenAIServiceHub
from coffee_curator.recommendation.models import RecommendationError

URL = "https://hub.test/v1"
VECTOR = [0.1] * 1024


def test_embed_query_and_generate_use_configured_models_and_bearer_auth() -> None:
    def respond(request: httpx2.Request) -> httpx2.Response:
        assert request.method == "POST"
        assert request.headers["Authorization"] == "Bearer test-secret"
        payload = json.loads(request.content)
        if str(request.url) == URL + "/embeddings":
            assert payload == {"model": "bge-m3", "input": ["고소한 라테"]}
            return httpx2.Response(
                200, json={"data": [{"index": 0, "embedding": VECTOR}]}
            )
        if str(request.url) == URL + "/chat/completions":
            assert payload == {
                "model": "exaone-4.0-32b",
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "usr"},
                ],
            }
            return httpx2.Response(
                200,
                json={"choices": [{"message": {"content": "  추천 답변입니다.  "}}]},
            )
        raise AssertionError(f"Unexpected URL: {request.url}")

    with OpenAIServiceHub(
        URL,
        "bge-m3",
        "exaone-4.0-32b",
        "test-secret",
        transport=httpx2.MockTransport(respond),
    ) as hub:
        assert hub.embed_query("고소한 라테") == VECTOR
        assert hub.generate("sys", "usr") == "추천 답변입니다."


def test_transient_generation_error_retries_and_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wait = Mock()
    monkeypatch.setattr(
        "coffee_curator.recommendation.adapters.openai_service_hub.time",
        SimpleNamespace(sleep=wait),
    )
    send = Mock(
        side_effect=[
            httpx2.Response(503),
            httpx2.ReadTimeout("timeout"),
            httpx2.Response(200, json={"choices": [{"message": {"content": "완료"}}]}),
        ]
    )

    with OpenAIServiceHub(
        URL,
        "bge-m3",
        "exaone-4.0-32b",
        "dummy",
        transport=httpx2.MockTransport(send),
    ) as hub:
        assert hub.generate("sys", "usr") == "완료"

    assert [c.args[0] for c in wait.call_args_list] == [1.0, 2.0]


@pytest.mark.parametrize(
    "payload",
    [
        {"choices": []},
        {"choices": [{"message": {"content": "   "}}]},
        {"choices": [{"message": {}}]},
    ],
    ids=["empty-choices", "blank-content", "missing-content"],
)
def test_invalid_completion_response_is_rejected(payload: object) -> None:
    send = Mock(return_value=httpx2.Response(200, json=payload))
    with (
        OpenAIServiceHub(
            URL,
            "bge-m3",
            "exaone-4.0-32b",
            "dummy",
            transport=httpx2.MockTransport(send),
        ) as hub,
        pytest.raises(RecommendationError) as caught,
    ):
        hub.generate("sys", "usr")
    assert caught.value.stage == "generate"
    send.assert_called_once()


@pytest.mark.parametrize(
    "url",
    [
        "",
        "http://open.hasa.re.kr/v1",
        "https://user:pass@hub.test/v1",
        "https://hub.test/v1?key=secret",
    ],
)
def test_external_http_and_unsafe_urls_are_rejected(url: str) -> None:
    with pytest.raises(RecommendationError) as caught:
        OpenAIServiceHub(url, "bge-m3", "exaone-4.0-32b", "secret-key")
    assert caught.value.stage == "configure"
    assert caught.value.kind == "input"
    assert "secret-key" not in str(caught.value)


@pytest.mark.parametrize(
    "url",
    ["http://127.0.0.1:8000/v1", "http://localhost:8000/v1", "http://[::1]:8000/v1"],
)
def test_loopback_http_urls_are_allowed(url: str) -> None:
    send = Mock(
        return_value=httpx2.Response(
            200, json={"choices": [{"message": {"content": "ok"}}]}
        )
    )
    with OpenAIServiceHub(
        url,
        "bge-m3",
        "exaone-4.0-32b",
        "dummy",
        transport=httpx2.MockTransport(send),
    ) as hub:
        assert hub.generate("sys", "usr") == "ok"
    send.assert_called_once()


def test_http_error_does_not_leak_response_body() -> None:
    send = Mock(return_value=httpx2.Response(401, text="private-token-leak"))
    with (
        OpenAIServiceHub(
            URL,
            "bge-m3",
            "exaone-4.0-32b",
            "dummy",
            transport=httpx2.MockTransport(send),
        ) as hub,
        pytest.raises(RecommendationError) as caught,
    ):
        hub.generate("sys", "usr")
    assert caught.value.status == 401
    assert "private-token-leak" not in str(caught.value)
