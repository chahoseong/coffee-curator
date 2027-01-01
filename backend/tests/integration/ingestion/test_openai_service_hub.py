import json
from types import SimpleNamespace
from unittest.mock import Mock

import httpx2
import pytest

from coffee_curator.ingestion.adapters.openai_service_hub import OpenAIServiceHub
from coffee_curator.ingestion.ports import IndexFailure

URL = "https://hub.test/v1"
VEC_A = [0.1] * 1024
VEC_B = [0.2] * 1024
VEC_C = [0.3] * 1024


def test_hub_embeds_batch_and_aligns_vectors_by_response_index() -> None:
    def respond(request: httpx2.Request) -> httpx2.Response:
        assert request.method == "POST"
        assert str(request.url) == URL + "/embeddings"
        assert request.headers["Authorization"] == "Bearer only-test-key"
        assert json.loads(request.content) == {
            "model": "bge-m3",
            "input": ["Bean A", "Bean B\n한글", "Bean C"],
        }
        # Deliberately return rows out of order to verify index-based alignment.
        return httpx2.Response(
            200,
            json={
                "data": [
                    {"index": 2, "embedding": VEC_C},
                    {"index": 0, "embedding": VEC_A},
                    {"index": 1, "embedding": VEC_B},
                ]
            },
        )

    with OpenAIServiceHub(
        URL, "bge-m3", "only-test-key", transport=httpx2.MockTransport(respond)
    ) as hub:
        assert hub.embed_batch(["Bean A", "Bean B\n한글", "Bean C"]) == [
            VEC_A,
            VEC_B,
            VEC_C,
        ]


def test_empty_batch_is_rejected_without_sending_an_http_request() -> None:
    send = Mock()
    with (
        OpenAIServiceHub(
            URL, "bge-m3", "dummy", transport=httpx2.MockTransport(send)
        ) as hub,
        pytest.raises(IndexFailure) as failed,
    ):
        hub.embed_batch([])
    assert failed.value.reason == "empty_batch"
    send.assert_not_called()


@pytest.mark.parametrize(
    "data",
    [
        [],
        [{"index": 0, "embedding": VEC_A}],
        [{"index": 0, "embedding": VEC_A}, {"index": 0, "embedding": VEC_B}],
        [{"index": 0, "embedding": VEC_A}, {"index": 2, "embedding": VEC_B}],
        [{"embedding": VEC_A}, {"embedding": VEC_B}],
        [{"index": 0, "embedding": [1.0]}, {"index": 1, "embedding": VEC_B}],
        [{"index": 0, "embedding": [0] * 1024}, {"index": 1, "embedding": VEC_B}],
        [{"index": 0, "embedding": ["1"] * 1024}, {"index": 1, "embedding": VEC_B}],
    ],
    ids=[
        "empty",
        "too-few",
        "duplicate-index",
        "out-of-range-index",
        "missing-index",
        "wrong-length",
        "all-zero",
        "numeric-string",
    ],
)
def test_unusable_batch_response_is_rejected_without_retrying(data: object) -> None:
    send = Mock(return_value=httpx2.Response(200, json={"data": data}))
    with (
        OpenAIServiceHub(
            URL, "bge-m3", "dummy", transport=httpx2.MockTransport(send)
        ) as hub,
        pytest.raises(IndexFailure),
    ):
        hub.embed_batch(["first", "second"])
    send.assert_called_once()


def test_transient_errors_retry_with_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    wait = Mock()
    monkeypatch.setattr(
        "coffee_curator.ingestion.adapters.openai_service_hub.time",
        SimpleNamespace(sleep=wait),
    )
    send = Mock(
        side_effect=[
            httpx2.Response(429),
            httpx2.ReadTimeout("timeout"),
            httpx2.Response(200, json={"data": [{"index": 0, "embedding": VEC_A}]}),
        ]
    )

    with OpenAIServiceHub(
        URL, "bge-m3", "dummy", transport=httpx2.MockTransport(send)
    ) as hub:
        assert hub.embed_batch(["test"]) == [VEC_A]

    assert [c.args[0] for c in wait.call_args_list] == [1.0, 2.0]


@pytest.mark.parametrize(("status", "attempts"), [(401, 1), (403, 1), (503, 3)])
def test_permanent_and_exhausted_http_errors_do_not_leak_response_body(
    status: int,
    attempts: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "coffee_curator.ingestion.adapters.openai_service_hub.time",
        SimpleNamespace(sleep=Mock()),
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
        hub.embed_batch(["test"])

    assert send.call_count == attempts
    assert failed.value.status == status
    assert "private" not in str(failed.value)


@pytest.mark.parametrize(
    "url",
    [
        "",
        "http://open.hasa.re.kr/v1",
        "http://example.com:8080/v1",
        "https://user:pass@hub.test/v1",
        "https://hub.test/v1?api_key=secret",
        "https://hub.test/v1#frag",
        "ftp://hub.test/v1",
    ],
    ids=[
        "empty",
        "external-http",
        "external-http-port",
        "userinfo",
        "query",
        "fragment",
        "non-http-scheme",
    ],
)
def test_external_http_and_unsafe_urls_are_rejected_before_any_request(
    url: str,
) -> None:
    send = Mock()
    with pytest.raises(IndexFailure) as failed:
        OpenAIServiceHub(
            url, "bge-m3", "secret-key", transport=httpx2.MockTransport(send)
        )
    assert failed.value.stage == "configure"
    assert failed.value.kind == "input"
    assert "secret-key" not in str(failed.value)
    send.assert_not_called()


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8000/v1",
        "http://localhost:8000/v1",
        "http://[::1]:8000/v1",
        "https://open.hasa.re.kr/v1",
    ],
    ids=["ipv4-loopback", "localhost", "ipv6-loopback", "external-https"],
)
def test_loopback_http_and_external_https_urls_are_allowed(url: str) -> None:
    send = Mock(
        return_value=httpx2.Response(
            200, json={"data": [{"index": 0, "embedding": VEC_A}]}
        )
    )
    with OpenAIServiceHub(
        url, "bge-m3", "dummy", transport=httpx2.MockTransport(send)
    ) as hub:
        assert hub.embed_batch(["ok"]) == [VEC_A]
    send.assert_called_once()


def test_missing_key_or_model_fails_fast() -> None:
    with pytest.raises(IndexFailure) as failed:
        OpenAIServiceHub(URL, "bge-m3", "   ")
    assert failed.value.stage == "configure"
    assert failed.value.kind == "input"
