"""Unit tests for Curatorial Mediation orchestration, parsing, URL binding, and ablation."""

import json
from decimal import Decimal

import pytest

from coffee_curator.ingestion import documents
from coffee_curator.ingestion.models import (
    CoffeeProduct,
    Curation,
    Roastery,
    RoastingProfile,
    SensoryProfile,
    Source,
)
from coffee_curator.knowledge import load_knowledge
from coffee_curator.recommendation.mediation.models import (
    CuratorialMediation,
    MediationError,
    ProductConstraints,
    RetrievalOutcome,
    RetrievalPlan,
    RetrievedCandidate,
    SearchTrack,
)
from coffee_curator.recommendation.mediation.service import (
    DomainRequestUnderstander,
    LLMCuratorialMediator,
    LLMRetrievalPlanner,
    curate_recommend,
    parse_mediation_json,
    parse_retrieval_plan_json,
)
from coffee_curator.recommendation.prompt import build_prompts as build_naive_prompts
from coffee_curator.understanding.models import (
    ModelResponse,
    RequestUnderstanding,
    TokenUsage,
    UnderstandingClaim,
)


def _sample_product(
    pno: int, code: str, name: str, *, roast: str = "Dark"
) -> CoffeeProduct:
    return CoffeeProduct(
        source=Source(
            snapshot_id="snap-2026",
            path="categories/blend.json",
            index=pno,
            url="https://api.unspecialty.com/ai/blend.json",
            product_no=pno,
            code=code,
            page_url=f"https://unspecialty.com/products/{pno}",
        ),
        roastery=Roastery("roastery", "스티머스 커피"),
        name=name,
        category="blend",
        is_decaffeinated=None,
        components=(),
        sensory=SensoryProfile(("다크 초콜릿", "헤이즐넛"), 1, 4, 1),
        roasting=RoastingProfile(roast, Decimal(65)),
        curation=Curation(("깊고 진한 단맛",), ("긴 여운이 이어집니다.",), ()),
    )


def _candidate(rank: int, product: CoffeeProduct) -> RetrievedCandidate:
    return RetrievedCandidate(
        rank=rank,
        product_id=f"{product.source.product_no}:{product.source.code}",
        product=product,
        document=documents.build(product),
        role="constraint_match",
        matched_paths=("structured", "semantic"),
        selection_rationale="track=constraint_match",
        semantic_distance=0.18,
    )


class _StubUnderstandingModel:
    model_name = "test-model"

    def understand(self, system_prompt: str, user_prompt: str) -> ModelResponse:
        del system_prompt, user_prompt
        return ModelResponse(
            content=json.dumps(
                {
                    "claims": [
                        {
                            "epistemic_type": "explicit",
                            "aspect": "constraint",
                            "statement": "다크 로스팅 원두만 추천받기를 원한다.",
                            "evidence_quotes": ["다크 로스팅 원두만"],
                            "knowledge_ids": [],
                            "reasoning": "원문에 명시됨",
                            "missing_info_cause": None,
                        }
                    ]
                },
                ensure_ascii=False,
            ),
            usage=TokenUsage(100, 30, 130),
        )


class _SequentialJsonModel:
    model_name = "test-model"

    def __init__(self, responses: list[ModelResponse]) -> None:
        self._responses = list(responses)
        self.prompts: list[tuple[str, str]] = []

    def complete_json(self, system_prompt: str, user_prompt: str) -> ModelResponse:
        self.prompts.append((system_prompt, user_prompt))
        return self._responses.pop(0)


class _FixedRetriever:
    def __init__(self, outcome: RetrievalOutcome) -> None:
        self._outcome = outcome
        self.received_plans: list[RetrievalPlan] = []

    def retrieve(self, plan: RetrievalPlan, *, top_k: int) -> RetrievalOutcome:
        del top_k
        self.received_plans.append(plan)
        return self._outcome


def test_curate_recommend_runs_four_stages_passes_all_knowledge_and_binds_urls() -> (
    None
):
    knowledge = load_knowledge()
    dark_bean = _sample_product(1245, "no6", "올드네이버", roast="Dark")
    cand = _candidate(1, dark_bean)
    outcome = RetrievalOutcome(
        skipped=False,
        skip_reason=None,
        top_k=5,
        snapshot_id="snap-2026",
        catalog_size=118,
        path_hits=(),
        hard_filter_excluded_ids=(),
        candidates=(cand,),
    )

    plan_json = json.dumps(
        {
            "mediation_strategy": "direct_recommend",
            "strategy_reason": "명확한 강배전 조건",
            "hard_constraints": {"roast_levels": ["Dark"]},
            "tracks": [
                {
                    "role": "constraint_match",
                    "semantic_query": "묵직하고 여운이 긴 다크 로스팅",
                    "soft_preferences": {"body_min": 4},
                    "lexical_keywords": [],
                    "rationale": "다크 로스팅 및 바디감",
                }
            ],
            "avoid_notes": ["탄 맛"],
            "reference_product_names": [],
            "requested_knowledge_ids": ["RST-02"],
        },
        ensure_ascii=False,
    )
    mediate_json = json.dumps(
        {
            "assessments": [
                {
                    "product_id": "1245:no6",
                    "curation_understanding": "깊고 진한 단맛과 긴 여운의 클래식 다크 블렌드",
                    "fit_points": ["Dark 로스팅", "바디감 4/5"],
                    "mismatches_or_gaps": [],
                    "decision": "recommended",
                    "priority": 1,
                    "decision_reason": "강배전 조건과 묵직한 여운에 정확히 부합",
                }
            ],
            "recommended_product_ids": ["1245:no6"],
            "alternative_product_ids": [],
            "comparison_product_ids": [],
            "used_knowledge_ids": ["RST-02", "RST-03"],
            "constraint_conflict_note": None,
            "missing_information_guidance": None,
            "answer_body": "올드네이버는 깊은 단맛과 긴 여운을 가진 다크 로스팅 원두입니다.",
        },
        ensure_ascii=False,
    )
    json_model = _SequentialJsonModel(
        [
            ModelResponse(plan_json, TokenUsage(200, 50, 250)),
            ModelResponse(mediate_json, TokenUsage(500, 120, 620)),
        ]
    )
    retriever = _FixedRetriever(outcome)

    result = curate_recommend(
        "다크 로스팅 원두만 추천해주세요.",
        understander=DomainRequestUnderstander(_StubUnderstandingModel(), knowledge),
        planner=LLMRetrievalPlanner(json_model),
        retriever=retriever,
        mediator=LLMCuratorialMediator(json_model),
        knowledge=knowledge,
        top_k=5,
    )

    assert result.snapshot_id == "snap-2026"
    assert result.plan.hard_constraints.roast_levels == ("Dark",)
    assert result.plan.avoid_notes == ("탄 맛",)
    assert result.mediation.recommended_product_ids == ("1245:no6",)
    assert result.mediation.used_knowledge_ids == ("RST-02", "RST-03")
    assert len(result.mediation.verified_links) == 1
    assert (
        result.mediation.verified_links[0].page_url
        == "https://unspecialty.com/products/1245"
    )
    assert "https://unspecialty.com/products/1245" in result.answer
    assert result.total_usage == TokenUsage(800, 200, 1000)

    # Verify Stage 4 prompt received ALL 20 coffee domain knowledge units (not just Stage 1/2 cited IDs!)
    mediator_user_prompt = json_model.prompts[1][1]
    for unit in knowledge.units:
        assert f"[{unit.id}]" in mediator_user_prompt


def test_parse_mediation_rejects_hallucinated_product_id() -> None:
    knowledge = load_knowledge()
    cand = _candidate(1, _sample_product(1245, "no6", "올드네이버"))
    bad_json = json.dumps(
        {
            "assessments": [],
            "recommended_product_ids": ["9999:fake"],
            "alternative_product_ids": [],
            "comparison_product_ids": [],
            "used_knowledge_ids": [],
            "answer_body": "없는 원두 추천",
        },
        ensure_ascii=False,
    )
    with pytest.raises(MediationError) as exc_info:
        parse_mediation_json(
            bad_json, candidates=(cand,), knowledge=knowledge, model_name="test"
        )
    assert exc_info.value.stage == "mediate_parse"
    assert exc_info.value.reason == "unknown_recommended_product_id"


def test_parse_retrieval_plan_allows_empty_tracks_only_for_clarify_only() -> None:
    knowledge = load_knowledge()
    clarify_plan = parse_retrieval_plan_json(
        json.dumps(
            {
                "mediation_strategy": "clarify_only",
                "strategy_reason": "기준 상품 정보 없음",
                "hard_constraints": {},
                "tracks": [],
            },
            ensure_ascii=False,
        ),
        model_name="test",
        knowledge=knowledge,
    )
    assert clarify_plan.mediation_strategy == "clarify_only"
    assert clarify_plan.tracks == ()

    with pytest.raises(MediationError) as exc_info:
        parse_retrieval_plan_json(
            json.dumps(
                {
                    "mediation_strategy": "direct_recommend",
                    "hard_constraints": {},
                    "tracks": [],
                }
            ),
            model_name="test",
            knowledge=knowledge,
        )
    assert exc_info.value.reason == "missing_tracks_for_recommendation"


def test_ports_support_ablation_with_raw_query_and_naive_answer_generator() -> None:
    """Demonstrates Review Point #1: swap planner/mediator ports without touching curate_recommend."""
    knowledge = load_knowledge()
    dark_bean = _sample_product(1245, "no6", "올드네이버")
    outcome = RetrievalOutcome(
        skipped=False,
        skip_reason=None,
        top_k=5,
        snapshot_id="snap-2026",
        catalog_size=118,
        path_hits=(),
        hard_filter_excluded_ids=(),
        candidates=(_candidate(1, dark_bean),),
    )

    class _NoKnowledgeUnderstander:
        def understand(self, query: str) -> RequestUnderstanding:
            return RequestUnderstanding(
                query=query,
                claims=(
                    UnderstandingClaim(
                        1, "explicit", "goal", query, (query,), (), "원문 그대로"
                    ),
                ),
                model_name="noop",
                knowledge_sha256="none",
                cited_knowledge_ids=(),
            )

    class _RawQueryPlanner:
        def plan(
            self,
            query: str,
            understanding: RequestUnderstanding,
            knowledge: object,
        ) -> RetrievalPlan:
            del understanding, knowledge
            return RetrievalPlan(
                mediation_strategy="direct_recommend",
                hard_constraints=ProductConstraints(),
                tracks=(SearchTrack(role="direct_match", semantic_query=query),),
                model_name="raw",
            )

    class _NaiveAnswerMediator:
        def mediate(
            self,
            query: str,
            understanding: RequestUnderstanding,
            plan: RetrievalPlan,
            retrieval: RetrievalOutcome,
            knowledge: object,
        ) -> CuratorialMediation:
            del understanding, plan, knowledge
            beans = [c.to_retrieved_bean() for c in retrieval.candidates]
            sys_p, user_p = build_naive_prompts(query, beans)
            assert "올드네이버" in user_p
            assert sys_p
            return CuratorialMediation(
                assessments=(),
                recommended_product_ids=(),
                alternative_product_ids=(),
                comparison_product_ids=(),
                used_knowledge_ids=(),
                unknown_knowledge_ids=(),
                constraint_conflict_note=None,
                missing_information_guidance=None,
                answer_body="Naive 답변",
                verified_links=(),
                answer="Naive 답변",
                model_name="naive-stub",
            )

    result = curate_recommend(
        "고소한 커피 추천",
        understander=_NoKnowledgeUnderstander(),
        planner=_RawQueryPlanner(),
        retriever=_FixedRetriever(outcome),
        mediator=_NaiveAnswerMediator(),
        knowledge=knowledge,
        top_k=5,
    )
    assert result.answer == "Naive 답변"
    assert result.plan.tracks[0].semantic_query == "고소한 커피 추천"


def test_curate_recommend_validates_query_and_top_k() -> None:
    knowledge = load_knowledge()
    empty_outcome = RetrievalOutcome(
        skipped=True,
        skip_reason="clarify_only",
        top_k=5,
        snapshot_id="snap-2026",
        catalog_size=1,
        path_hits=(),
        hard_filter_excluded_ids=(),
        candidates=(),
    )
    dummy_model = _SequentialJsonModel([])
    with pytest.raises(MediationError) as exc_info:
        curate_recommend(
            "   ",
            understander=DomainRequestUnderstander(
                _StubUnderstandingModel(), knowledge
            ),
            planner=LLMRetrievalPlanner(dummy_model),
            retriever=_FixedRetriever(empty_outcome),
            mediator=LLMCuratorialMediator(dummy_model),
            knowledge=knowledge,
        )
    assert exc_info.value.kind == "input"
    assert exc_info.value.reason == "empty_query"
