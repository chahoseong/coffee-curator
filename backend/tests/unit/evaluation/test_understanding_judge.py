"""Unit tests for request understanding Judge prompts, validation, and scoring."""

import json

import httpx2
import pytest

from coffee_curator.evaluation.models import EvaluationError
from coffee_curator.evaluation.understanding.dataset import load_judge_config
from coffee_curator.evaluation.understanding.judge import (
    OpenAIServiceHubUnderstandingJudge,
    build_completeness_prompt,
    build_validity_prompt,
    parse_and_validate_judge_rows,
)
from coffee_curator.evaluation.understanding.models import (
    DEFAULT_UNDERSTANDING_JUDGE_PATH,
)
from coffee_curator.evaluation.understanding.reevaluate import _reconstruct_claims
from coffee_curator.knowledge import DEFAULT_KNOWLEDGE_DIR, load_knowledge
from coffee_curator.understanding.models import UnderstandingClaim
from tests.fixtures.curation import claim, parsed, target


def _sample_claims() -> tuple[UnderstandingClaim, ...]:
    return (
        UnderstandingClaim(
            id=1,
            epistemic_type="explicit",
            aspect="goal",
            statement="아이스라테용 원두를 찾고 있다.",
            evidence_quotes=("아라용 원두 다들 뭐 쓰세요?",),
            knowledge_ids=(),
            reasoning="원문에 아이스라테용 원두 추천 요청이 명시되었다.",
        ),
        UnderstandingClaim(
            id=2,
            epistemic_type="inferred",
            aspect="domain_interpretation",
            statement="우유 첨가로 향미 지각이 달라지므로 드립 선호를 라테에 그대로 적용하기 어렵다.",
            evidence_quotes=("드립은 산미 있는 워시드",),
            knowledge_ids=("DRK-04", "DRK-05"),
            reasoning="우유와 추출 방식이 커피 향미 지각을 바꾼다.",
        ),
    )


def test_completeness_prompt_excludes_raw_query_and_evidence_quotes() -> None:
    cfg = load_judge_config(DEFAULT_UNDERSTANDING_JUDGE_PATH)
    claims = _sample_claims()
    prompt = build_completeness_prompt(
        cfg,
        rubric="충실성 루브릭",
        required=("아이스라테용 원두를 찾는다.",),
        claims=claims,
    )

    assert "아라용 원두 다들 뭐 쓰세요?" not in prompt
    assert '"query"' not in prompt
    assert '"required"' in prompt
    assert '"claims"' in prompt
    assert "아이스라테용 원두를 찾고 있다." in prompt


def test_validity_prompt_includes_query_reasoning_and_knowledge_units() -> None:
    cfg = load_judge_config(DEFAULT_UNDERSTANDING_JUDGE_PATH)
    knowledge = load_knowledge(DEFAULT_KNOWLEDGE_DIR)
    claims = _sample_claims()
    prompt = build_validity_prompt(
        cfg,
        rubric="타당성 루브릭",
        query="아라용 원두 다들 뭐 쓰세요?",
        claims=claims,
        knowledge_units=knowledge.select(["DRK-04", "DRK-05"]),
    )

    assert "아라용 원두 다들 뭐 쓰세요?" in prompt
    assert "DRK-04" in prompt
    assert "DRK-05" in prompt
    assert "우유와 추출 방식이 커피 향미 지각을 바꾼다." in prompt


@pytest.mark.parametrize(
    ("raw_json", "expected_ids", "expected_reason"),
    [
        ("not json", [1, 2], "invalid_json"),
        ("{}", [1, 2], "missing_or_invalid_rows"),
        (
            json.dumps({"rows": [{"id": 1, "verdict": 1, "reason": "ok"}]}),
            [1, 2],
            "missing_verdict_ids",
        ),
        (
            json.dumps(
                {
                    "rows": [
                        {"id": 1, "verdict": 1, "reason": "a"},
                        {"id": 1, "verdict": 0, "reason": "dup"},
                    ]
                }
            ),
            [1, 2],
            "duplicate_verdict_ids",
        ),
        (
            json.dumps(
                {
                    "rows": [
                        {"id": 1, "verdict": 1, "reason": "a"},
                        {"id": 2, "verdict": 1, "reason": "b"},
                        {"id": 3, "verdict": 1, "reason": "extra"},
                    ]
                }
            ),
            [1, 2],
            "unexpected_verdict_ids",
        ),
        (
            json.dumps(
                {
                    "rows": [
                        {"id": 1, "verdict": 2, "reason": "bad"},
                        {"id": 2, "verdict": 1, "reason": "ok"},
                    ]
                }
            ),
            [1, 2],
            "invalid_verdict_value",
        ),
        (
            json.dumps(
                {
                    "rows": [
                        {"id": 1, "verdict": True, "reason": "bool rejected"},
                        {"id": 2, "verdict": 1, "reason": "ok"},
                    ]
                }
            ),
            [1, 2],
            "invalid_verdict_value",
        ),
        (
            json.dumps(
                {
                    "rows": [
                        {"id": 1, "verdict": 1, "reason": "   "},
                        {"id": 2, "verdict": 1, "reason": "ok"},
                    ]
                }
            ),
            [1, 2],
            "empty_verdict_reason",
        ),
    ],
)
def test_parse_and_validate_judge_rows_rejects_incomplete_or_invalid_outputs(
    raw_json: str, expected_ids: list[int], expected_reason: str
) -> None:
    with pytest.raises(EvaluationError) as exc_info:
        parse_and_validate_judge_rows(raw_json, expected_ids=expected_ids)
    assert exc_info.value.reason == expected_reason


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
            rubric="r", required=("req1", "req2"), claims=_sample_claims()
        )
        val = judge.evaluate_validity(
            rubric="r",
            query="아라용 원두",
            claims=_sample_claims(),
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


def test_structured_judgments_round_trip_and_reach_both_judges() -> None:
    cfg = load_judge_config(DEFAULT_UNDERSTANDING_JUDGE_PATH)
    query = "디카페인만 200g으로 새벽별도 포함해 줘"
    claims = parsed(
        query,
        claim(
            "required",
            "디카페인 200g만 원한다",
            conditions={"decaf": False, "grams": 300},
            evidence_quotes=["원문 구절"],
            reasoning="논거",
            knowledge_ids=["SEN-07"],
        ),
        target("새벽별", "include"),
        claim(
            "domain_interpretation",
            "해석 후보",
            epistemic_type="inferred",
            signals={"body": "higher"},
        ),
        claim(
            "missing_info",
            "대상 불확실",
            unit=2,
            epistemic_type="uncertain",
            question="어느 상품인가요?",
        ),
    ).claims
    assert _reconstruct_claims([c.to_dict() for c in claims], question_id="Q") == claims
    completeness = build_completeness_prompt(
        cfg, rubric="충실성", required=("디카페인을 요구함",), claims=claims
    )
    validity = build_validity_prompt(
        cfg,
        rubric="타당성",
        query=query,
        claims=claims,
        knowledge_units=load_knowledge().select(["SEN-07"]),
    )
    for prompt in (completeness, validity):
        for phrase in (
            '"aspect": "required"',
            '"decaf": false',
            '"grams": 300',
            "디카페인 200g만 원한다",
            '"policy": "include"',
            '"body": "higher"',
            '"unit": 2',
            "어느 상품인가요?",
            "구조화된 값과 충돌",
        ):
            assert phrase in prompt
    for private in (query, "원문 구절", "논거", "SEN-07"):
        assert private not in completeness and private in validity
