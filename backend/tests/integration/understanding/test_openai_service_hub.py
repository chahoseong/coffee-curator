"""Integration tests for the Request Understanding Open AI Service Hub adapter."""

import json

import httpx2
import pytest

from coffee_curator.evaluation.understanding.dataset import load_judge_config
from coffee_curator.evaluation.understanding.judge import (
    OpenAIServiceHubUnderstandingJudge,
)
from coffee_curator.evaluation.understanding.models import (
    DEFAULT_UNDERSTANDING_JUDGE_PATH,
)
from coffee_curator.understanding.adapters.openai_service_hub import (
    OpenAIServiceHub,
    RequestPacer,
)
from coffee_curator.understanding.models import UnderstandingClaim, UnderstandingError


def test_blocks_external_http_and_allows_loopback_http() -> None:
    with pytest.raises(UnderstandingError) as exc_info:
        OpenAIServiceHub("http://example.com/v1", "exaone-4.0-32b", "sk-test-secret")
    assert exc_info.value.stage == "configure"
    assert exc_info.value.kind == "input"
    assert "sk-test-secret" not in str(exc_info.value)

    transport = httpx2.MockTransport(
        lambda request: httpx2.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": '{"claims": []}'},
                    }
                ],
                "usage": {
                    "prompt_tokens": 12,
                    "completion_tokens": 5,
                    "total_tokens": 17,
                },
            },
        )
    )
    with OpenAIServiceHub(
        "http://127.0.0.1:8000/v1",
        "exaone-4.0-32b",
        "sk-test-secret",
        transport=transport,
    ) as hub:
        response = hub.understand("sys", "user")

    assert response.content == '{"claims": []}'
    assert response.usage is not None
    assert response.usage.total_tokens == 17


def test_sends_json_object_and_temperature_zero_and_detects_truncation() -> None:
    captured: list[dict[str, object]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx2.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"content": '{"claims": [{"id": 1'},
                    }
                ]
            },
        )

    with (
        OpenAIServiceHub(
            "https://open.hasa.re.kr/v1",
            "exaone-4.0-32b",
            "sk-secret",
            temperature=0.0,
            max_tokens=2048,
            transport=httpx2.MockTransport(handler),
        ) as hub,
        pytest.raises(UnderstandingError) as exc_info,
    ):
        hub.understand("system prompt", "user prompt")

    assert exc_info.value.reason == "truncated_completion"
    assert len(captured) == 1
    assert captured[0]["model"] == "exaone-4.0-32b"
    assert captured[0]["temperature"] == 0.0
    assert captured[0]["max_tokens"] == 2048
    assert captured[0]["response_format"] == {"type": "json_object"}
    assert "reasoning_effort" not in captured[0]


def test_shared_pacer_enforces_start_to_start_interval_across_understanding_and_judge() -> (
    None
):
    now = 100.0
    sleeps: list[float] = []

    def fake_clock() -> float:
        return now

    def fake_sleep(seconds: float) -> None:
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal now
        payload = json.loads(request.content.decode("utf-8"))
        if payload["model"] == "exaone-4.0-32b":
            now += 2.0  # Fast understanding call (2s) -> judge must wait 4s
            content = '{"claims": []}'
        else:
            now += 8.0  # Slow judge call (8s >= 6s) -> next call waits 0s
            content = json.dumps({"rows": [{"id": 1, "verdict": 1, "reason": "ok"}]})
        return httpx2.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": content}}]
            },
        )

    pacer = RequestPacer(6.0, clock=fake_clock, sleep=fake_sleep)
    judge_cfg = load_judge_config(DEFAULT_UNDERSTANDING_JUDGE_PATH)
    claim = UnderstandingClaim(
        id=1,
        epistemic_type="explicit",
        aspect="goal",
        statement="고소한 원두를 찾는다.",
        evidence_quotes=("고소한 원두",),
        knowledge_ids=(),
        reasoning="원문 명시",
    )

    with (
        OpenAIServiceHub(
            "http://127.0.0.1:8000/v1",
            "exaone-4.0-32b",
            "sk-secret",
            pacer=pacer,
            transport=httpx2.MockTransport(handler),
        ) as hub,
        OpenAIServiceHubUnderstandingJudge(
            "http://127.0.0.1:8000/v1",
            "sk-secret",
            judge_cfg,
            pacer=pacer,
            transport=httpx2.MockTransport(handler),
        ) as judge,
    ):
        hub.understand("sys", "user")  # starts at 100.0, ends at 102.0
        judge.evaluate_completeness(
            rubric="r", required=("req",), claims=(claim,)
        )  # waits 4.0 -> starts at 106.0, ends at 114.0
        hub.understand("sys", "user")  # elapsed 8.0 >= 6.0 -> waits 0.0

    assert sleeps == [pytest.approx(4.0)]
