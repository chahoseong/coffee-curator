import json
from unittest.mock import Mock

import httpx2
import pytest

from coffee_curator.ingestion.adapters.openai_service_hub import OpenAIServiceHub
from coffee_curator.ingestion.ports import IndexFailure

URL = "https://hub.test/v1"
VECTOR = [0.1] * 1024


def test_hub_embeds_document_with_configured_model_and_bearer_key() -> None:
    def respond(request: httpx2.Request) -> httpx2.Response:
        assert request.method == "POST"
        assert str(request.url) == URL + "/embeddings"
        assert request.headers["Authorization"] == "Bearer only-test-key"
        assert json.loads(request.content) == {
            "model": "bge-m3",
            "input": "Bean\n한글 문단",
        }
        return httpx2.Response(200, json={"data": [{"index": 0, "embedding": VECTOR}]})

    with OpenAIServiceHub(
        URL, "bge-m3", "only-test-key", transport=httpx2.MockTransport(respond)
    ) as hub:
        assert hub.embed("Bean\n한글 문단") == VECTOR


@pytest.mark.parametrize(
    "data",
    [
        [],
        [{"embedding": VECTOR, "index": 1}],
        [{"embedding": [1.0]}],
        [{"embedding": [0] * 1024}],
        [{"embedding": ["1"] * 1024}],
    ],
    ids=["empty", "wrong-index", "wrong-length", "all-zero", "numeric-string"],
)
def test_unusable_embedding_response_is_rejected_without_retrying(
    data: object,
) -> None:
    send = Mock(return_value=httpx2.Response(200, json={"data": data}))
    with (
        OpenAIServiceHub(
            URL, "bge-m3", "dummy", transport=httpx2.MockTransport(send)
        ) as hub,
        pytest.raises(IndexFailure),
    ):
        hub.embed("text")
    send.assert_called_once()


def test_transient_errors_retry_with_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    wait = Mock()
    monkeypatch.setattr(
        "coffee_curator.ingestion.adapters.openai_service_hub.time.sleep", wait
    )
    send = Mock(
        side_effect=[
            httpx2.Response(429),
            httpx2.ReadTimeout("timeout"),
            httpx2.Response(200, json={"data": [{"embedding": VECTOR}]}),
        ]
    )

    with OpenAIServiceHub(
        URL, "bge-m3", "dummy", transport=httpx2.MockTransport(send)
    ) as hub:
        assert hub.embed("test") == VECTOR

    assert [c.args[0] for c in wait.call_args_list] == [1.0, 2.0]


@pytest.mark.parametrize(("status", "attempts"), [(401, 1), (403, 1), (503, 3)])
def test_permanent_and_exhausted_http_errors_do_not_leak_response_body(
    status: int,
    attempts: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "coffee_curator.ingestion.adapters.openai_service_hub.time.sleep", Mock()
    )
    send = Mock(
        side_effect=lambda request: httpx2.Response(status, text="private response")
    )
    with (
        OpenAIServiceHub(
            URL, "bge-m3", "dummy", transport=httpx2.MockTransport(send)
        ) as hub,
        pytest.raises(IndexFailure) as failed,
    ):
        hub.embed("test")

    assert send.call_count == attempts
    assert failed.value.status == status
    assert "private" not in str(failed.value)


@pytest.mark.parametrize(
    ("url", "key"),
    [("", "dummy"), ("https://user:pass@server/v1", "dummy"), (URL, "")],
)
def test_invalid_hub_configuration_fails_fast(url: str, key: str) -> None:
    with pytest.raises(IndexFailure) as failed:
        OpenAIServiceHub(url, "bge-m3", key)
    assert failed.value.stage == "configure"
    assert failed.value.kind == "input"
