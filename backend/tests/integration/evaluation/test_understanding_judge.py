"""Verify the scoring adapter with scripted HTTP responses."""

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
from coffee_curator.knowledge import DEFAULT_KNOWLEDGE_DIR, load_knowledge
from tests.fixtures.curation import claim, parsed


def test_judge_handles_empty_claims_as_zero_completeness_and_unscoreable_validity() -> (
    None
):
    cfg = load_judge_config(DEFAULT_UNDERSTANDING_JUDGE_PATH)
    calls = 0

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        return httpx2.Response(500)

    with OpenAIServiceHubUnderstandingJudge(
        "http://127.0.0.1:9000/v1",
        "sk-test",
        cfg,
        request_delay_seconds=0.0,
        transport=httpx2.MockTransport(handler),
    ) as judge:
        comp = judge.evaluate_completeness(
            rubric="r", required=("req1", "req2"), claims=()
        )
        val = judge.evaluate_validity(
            rubric="r", query="q", claims=(), knowledge_units=()
        )

    assert calls == 0
    assert comp.status == "scored"
    assert comp.score == 0.0
    assert len(comp.verdicts) == 2
    assert all(v.verdict == 0 for v in comp.verdicts)

    assert val.status == "unscoreable"
    assert val.score is None
    assert val.error_reason == "no_claims_to_evaluate"


def test_judge_computes_exact_scores_and_preserves_zero_score_distinct_from_failure() -> (
    None
):
    cfg = load_judge_config(DEFAULT_UNDERSTANDING_JUDGE_PATH)
    knowledge = load_knowledge(DEFAULT_KNOWLEDGE_DIR)
    claims = parsed(
        "아라용 원두",
        claim("goal"),
        claim("domain_interpretation", epistemic_type="inferred"),
    ).claims
    sent_payloads: list[dict[str, object]] = []

    responses = [
        # Completeness: 1/2 = 0.5
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": json.dumps(
                            {
                                "rows": [
                                    {"id": 2, "verdict": 0, "reason": "누락"},
                                    {"id": 1, "verdict": 1, "reason": "충족"},
                                ]
                            },
                            ensure_ascii=False,
                        )
                    },
                }
            ],
            "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
        },
        # Validity: 0/2 = 0.0 (normal zero score, NOT failed)
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": json.dumps(
                            {
                                "rows": [
                                    {"id": 1, "verdict": 0, "reason": "근거 부족"},
                                    {"id": 2, "verdict": 0, "reason": "추론 부당"},
                                ]
                            },
                            ensure_ascii=False,
                        )
                    },
                }
            ],
            "usage": {"prompt_tokens": 60, "completion_tokens": 25, "total_tokens": 85},
        },
    ]

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx2.Response(200, json=responses.pop(0))

    with OpenAIServiceHubUnderstandingJudge(
        "http://127.0.0.1:9000/v1",
        "sk-test",
        cfg,
        request_delay_seconds=0.0,
        transport=httpx2.MockTransport(handler),
    ) as judge:
        comp = judge.evaluate_completeness(
            rubric="r", required=("req1", "req2"), claims=claims
        )
        val = judge.evaluate_validity(
            rubric="r",
            query="아라용 원두",
            claims=claims,
            knowledge_units=knowledge.select(["DRK-04"]),
        )

    assert sent_payloads[0]["model"] == "deepseek-v4-flash"
    assert sent_payloads[0]["reasoning_effort"] == "low"
    assert sent_payloads[0]["temperature"] == 0.0
    assert sent_payloads[0]["max_tokens"] == 8192

    assert comp.status == "scored"
    assert comp.score == pytest.approx(0.5)
    assert [v.id for v in comp.verdicts] == [1, 2]

    assert val.status == "scored"
    assert val.score == pytest.approx(0.0)
    assert val.llm_calls == 1
