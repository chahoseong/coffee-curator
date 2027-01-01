"""Unit tests for request understanding orchestration, parsing, and grounding."""

import json

import pytest

from coffee_curator.knowledge import DEFAULT_KNOWLEDGE_DIR, load_knowledge
from coffee_curator.understanding.models import (
    ModelResponse,
    TokenUsage,
    UnderstandingError,
)
from coffee_curator.understanding.service import parse_claims, understand_request
from tests.fixtures.curation import claim, response


class _FakeModel:
    def __init__(self, content: str, *, model_name: str = "fake-model") -> None:
        self._content = content
        self._model_name = model_name
        self.calls: list[tuple[str, str]] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    def understand(self, system_prompt: str, user_prompt: str) -> ModelResponse:
        self.calls.append((system_prompt, user_prompt))
        return ModelResponse(
            content=self._content,
            usage=TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
        )


def test_understand_request_parses_grounded_claims_and_separates_layers() -> None:
    knowledge = load_knowledge(DEFAULT_KNOWLEDGE_DIR)
    payload = {
        "claims": [
            {
                "unit": 1,
                "epistemic_type": "explicit",
                "aspect": "goal",
                "statement": "아이스라테용 원두를 찾고 있다.",
                "evidence_quotes": ["아라용 원두 다들 뭐 쓰세요?"],
                "knowledge_ids": [],
                "reasoning": "사용자가 아이스라테용 원두를 직접 요청했다.",
                "missing_info_cause": None,
            },
            {
                "unit": 1,
                "epistemic_type": "inferred",
                "aspect": "domain_interpretation",
                "statement": "우유 첨가로 향미 지각이 달라지므로 드립 선호를 라테에 그대로 적용하기 어렵다.",
                "evidence_quotes": [
                    "드립은 산미 있는 워시드",
                    "아이스라떼는 몇 봉째 정착을 못 하네요",
                ],
                "knowledge_ids": ["DRK-05", "DRK-04"],
                "reasoning": "우유와 추출 방식에 따라 커피 향미 표현이 달라진다.",
                "missing_info_cause": None,
            },
            {
                "unit": 1,
                "epistemic_type": "uncertain",
                "aspect": "missing_info",
                "statement": "아이스라테에서도 산미를 원하는지는 알 수 없다.",
                "evidence_quotes": ["아이스라떼는 몇 봉째 정착을 못 하네요"],
                "knowledge_ids": ["DRK-04"],
                "reasoning": "라테에서의 선호 풍미가 명시되지 않았다.",
                "missing_info_cause": "user_context",
            },
        ]
    }
    model = _FakeModel(json.dumps(payload, ensure_ascii=False))

    result = understand_request("아라용 원두 추천해주세요.", model, knowledge)

    assert len(model.calls) == 1
    _, user_prompt = model.calls[0]
    assert "[DRK-04]" in user_prompt
    assert "아라용 원두 추천해주세요." in user_prompt

    assert len(result.claims) == 3
    assert [c.id for c in result.claims] == [1, 2, 3]
    assert len(result.explicit_claims) == 1
    assert len(result.inferred_claims) == 1
    assert len(result.uncertain_claims) == 1
    assert result.uncertain_claims[0].missing_info_cause == "user_context"
    assert result.cited_knowledge_ids == ("DRK-04", "DRK-05")
    assert result.unknown_knowledge_ids == ()
    assert result.usage == TokenUsage(
        prompt_tokens=100, completion_tokens=50, total_tokens=150
    )

    # Completeness claim omits raw evidence_quotes; validity claim retains grounding.
    comp_claim = result.claims[1].to_completeness_claim()
    assert "evidence_quotes" not in comp_claim
    assert comp_claim["statement"] == result.claims[1].statement

    val_claim = result.claims[1].to_validity_claim()
    assert val_claim["knowledge_ids"] == ["DRK-05", "DRK-04"]
    assert val_claim["reasoning"] == result.claims[1].reasoning


def test_preserve_repeated_statements_and_flag_unknown_knowledge() -> None:
    knowledge = load_knowledge(DEFAULT_KNOWLEDGE_DIR)
    payload = {
        "claims": [
            {
                "unit": 1,
                "epistemic_type": "explicit",
                "aspect": "goal",
                "statement": "  콜드브루용   원두를 찾는다. ",
                "evidence_quotes": ["콜드브루"],
                "knowledge_ids": ["DRK-03", "FAKE-99"],
                "reasoning": "원문에 콜드브루가 명시되었다.",
                "missing_info_cause": None,
            },
            {
                "unit": 1,
                "epistemic_type": "explicit",
                "aspect": "goal",
                "statement": "콜드브루용 원두를 찾는다.",
                "evidence_quotes": ["콜드브루"],
                "knowledge_ids": [],
                "reasoning": "중복 주장",
                "missing_info_cause": None,
            },
        ]
    }
    model = _FakeModel(f"```json\n{json.dumps(payload, ensure_ascii=False)}\n```")

    result = understand_request("콜드브루 원두 추천", model, knowledge)

    assert len(result.claims) == 2
    assert result.claims[0].id == 1
    assert result.claims[0].statement == "콜드브루용   원두를 찾는다."
    # Unknown ID is preserved on the claim for honest evaluation and tracked separately.
    assert result.claims[0].knowledge_ids == ("DRK-03", "FAKE-99")
    assert result.cited_knowledge_ids == ("DRK-03",)
    assert result.unknown_knowledge_ids == ("FAKE-99",)


def test_understand_request_rejects_empty_query() -> None:
    knowledge = load_knowledge(DEFAULT_KNOWLEDGE_DIR)
    model = _FakeModel('{"claims": []}')

    with pytest.raises(UnderstandingError) as exc_info:
        understand_request("   ", model, knowledge)

    assert exc_info.value.stage == "input"
    assert exc_info.value.kind == "input"
    assert exc_info.value.reason == "empty_query"
    assert not model.calls


@pytest.mark.parametrize(
    ("raw_content", "expected_reason"),
    [
        ("not json", "invalid_json"),
        ("[]", "invalid_json_root"),
        ("{}", "missing_or_invalid_claims"),
        ('{"claims":[],"summary":"extra"}', "missing_or_invalid_claims"),
        ('{"claims":[null]}', "invalid_claim_entry"),
        ('{"claims":[{"id": 99}]}', "invalid_claim_entry"),
        (
            '{"claims":[{"epistemic_type":"explicit","aspect":"goal","statement":"x","reasoning":"y"}]}',
            "missing_unit",
        ),
    ],
)
def test_parse_claims_rejects_malformed_envelopes_and_provider_ids(
    raw_content: str, expected_reason: str
) -> None:
    with pytest.raises(UnderstandingError) as exc_info:
        parse_claims(raw_content)
    assert exc_info.value.stage == "parse" and exc_info.value.reason == expected_reason


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"epistemic_type": "guess"}, "epistemic_type"),
        ({"statement": "  "}, "statement"),
        ({"unit": 0}, "unit"),
        ({"conditions": {"grams": 0}}, "conditions.grams"),
        ({"conditions": {"max_price": True}}, "conditions.max_price"),
        ({"conditions": {"decaf": "false"}}, "conditions.decaf"),
        ({"conditions": {"acidity_max": 6}}, "conditions.acidity_max"),
        ({"signals": {"body": "unknown"}}, "signals.body"),
        ({"reference": {"name": "봄날", "policy": "maybe"}}, "reference.policy"),
    ],
)
def test_invalid_second_claim_reports_its_field_without_returning_partial_claims(
    change: dict[str, object], field: str
) -> None:
    with pytest.raises(UnderstandingError) as caught:
        parse_claims(json.dumps(response(claim(), {**claim(), **change})))
    assert caught.value.reason == "invalid_claim"
    assert caught.value.detail and caught.value.detail.startswith(f"2.{field} ")
