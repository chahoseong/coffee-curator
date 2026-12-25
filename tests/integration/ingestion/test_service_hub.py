import json
from unittest.mock import Mock

import httpx
import pytest

from coffee_curator.ingestion.ports import IndexFailure
from coffee_curator.ingestion.service_hub import Hub

URL = "https://hub.test/v1"
VECTOR = [0.1] * 1024


def test_hub_embeds_the_whole_document_with_the_configured_model_and_bearer_key() -> (
    None
):
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert str(request.url) == URL + "/embeddings"
        assert request.headers["Authorization"] == "Bearer only-test-key"
        assert json.loads(request.content) == {
            "model": "bge-m3",
            "input": "Bean\n한글 문단",
        }
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": VECTOR}]})

    with Hub(
        URL, "bge-m3", "only-test-key", transport=httpx.MockTransport(respond)
    ) as hub:
        assert hub.embed("Bean\n한글 문단") == VECTOR


@pytest.mark.parametrize(
    "data",
    [
        [],
        [{"embedding": VECTOR, "index": 1}],
        [{"embedding": VECTOR}, {"embedding": VECTOR}],
        [{"embedding": [1.0]}],
        [{"embedding": [0] * 1024}],
        [{"embedding": [True] * 1024}],
        [{"embedding": ["1"] * 1024}],
    ],
    ids=[
        "empty",
        "wrong-index",
        "extra",
        "wrong-length",
        "all-zero",
        "bool",
        "numeric-string",
    ],
)
def test_an_unusable_dense_vector_rejects_the_product_without_retrying(
    data: object,
) -> None:
    send = Mock(return_value=httpx.Response(200, json={"data": data}))
    with (
        Hub(URL, "bge-m3", "dummy", transport=httpx.MockTransport(send)) as hub,
        pytest.raises(IndexFailure),
    ):
        hub.embed("text")
    send.assert_called_once()


def test_throttling_honors_retry_after_then_a_timeout_uses_bounded_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wait = Mock()
    monkeypatch.setattr("coffee_curator.ingestion.service_hub.time.sleep", wait)
    send = Mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "4"}),
            httpx.ReadTimeout("timeout"),
            httpx.Response(200, json={"data": [{"embedding": VECTOR}]}),
        ]
    )

    with Hub(URL, "bge-m3", "dummy", transport=httpx.MockTransport(send)) as hub:
        assert hub.embed("test") == VECTOR

    assert [c.args[0] for c in wait.call_args_list] == [4, 2]


@pytest.mark.parametrize(
    ("status", "wait", "attempts"),
    [(401, "", 1), (403, "", 1), (429, "120", 1), (503, "", 3)],
)
def test_permanent_errors_and_exhausted_retry_budgets_stop_requests(
    status: int,
    wait: str,
    attempts: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("coffee_curator.ingestion.service_hub.time.sleep", Mock())
    send = Mock(
        side_effect=lambda request: httpx.Response(
            status, headers={"Retry-After": wait}, text="private response"
        )
    )
    with (
        Hub(URL, "bge-m3", "dummy", transport=httpx.MockTransport(send)) as hub,
        pytest.raises(IndexFailure) as failed,
    ):
        hub.embed("test")

    assert send.call_count == attempts == failed.value.attempts
    assert failed.value.status == status
    assert "private" not in str(failed.value)


@pytest.mark.parametrize(
    "url",
    [
        "http://remote.invalid/v1",
        "https://user:password@server/v1",
        "https://host/v1?key=abc",
        "",
    ],
)
def test_the_key_cannot_be_sent_over_plaintext_to_a_remote_host_or_in_the_url(
    url: str,
) -> None:
    with pytest.raises(IndexFailure):
        Hub(url, "bge-m3", "dummy")
