"""Integration tests for Mediation Hub adapter, HUB_CHAT_MODEL unification, and curate CLI."""

import json
from decimal import Decimal
from unittest.mock import patch

import httpx2
import pytest

from coffee_curator import cli
from coffee_curator.ingestion.models import (
    CoffeeProduct,
    Curation,
    Roastery,
    RoastingProfile,
    SensoryProfile,
    Source,
)
from coffee_curator.recommendation.mediation.adapters.openai_service_hub import (
    EMBEDDING_DIMENSIONS,
)
from coffee_curator.recommendation.mediation.adapters.openai_service_hub import (
    OpenAIServiceHub as MediationHub,
)
from coffee_curator.recommendation.mediation.models import MediationError
from coffee_curator.recommendation.models import RetrievedBean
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


def test_batch_embeddings_and_shared_pacer_across_all_stages() -> None:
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
        if request.url.path.endswith("/embeddings"):
            return httpx2.Response(
                200,
                json={
                    "data": [
                        {"index": 1, "embedding": [0.2] * EMBEDDING_DIMENSIONS},
                        {"index": 0, "embedding": [0.1] * EMBEDDING_DIMENSIONS},
                    ]
                },
            )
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


def test_curate_cli_outputs_clean_answer_and_json_mode(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("HUB_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setenv("HUB_CHAT_MODEL", "qwen3-next-80b")
    monkeypatch.setenv("HUB_EMBEDDING_MODEL", "bge-m3")
    monkeypatch.setenv("HUB_API_KEY", "sk-secret")
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "false")

    sample_product = CoffeeProduct(
        source=Source(
            snapshot_id="snap-cli",
            path="categories/blend.json",
            index=1,
            url="https://api.unspecialty.com/ai/blend.json",
            product_no=1245,
            code="no6",
            page_url="https://unspecialty.com/products/1245",
        ),
        roastery=Roastery("steamers", "스티머스 커피"),
        name="올드네이버",
        category="blend",
        is_decaffeinated=None,
        components=(),
        sensory=SensoryProfile(("다크 초콜릿", "헤이즐넛"), 1, 4, 1),
        roasting=RoastingProfile("Dark", Decimal(65)),
        curation=Curation(("깊고 진한 단맛",), ("여운이 길게 이어집니다.",), ()),
    )

    responses = [
        json.dumps(
            {
                "claims": [
                    {
                        "epistemic_type": "explicit",
                        "aspect": "constraint",
                        "statement": "다크 로스팅 원두만 추천받기를 원한다.",
                        "evidence_quotes": ["다크 로스팅 원두만"],
                        "knowledge_ids": [],
                        "reasoning": "원문 명시",
                        "missing_info_cause": None,
                    }
                ]
            },
            ensure_ascii=False,
        ),
        json.dumps(
            {
                "mediation_strategy": "direct_recommend",
                "strategy_reason": "명확한 강배전 조건",
                "hard_constraints": {"roast_levels": ["Dark"]},
                "tracks": [
                    {
                        "role": "constraint_match",
                        "semantic_query": "다크 로스팅 원두",
                        "soft_preferences": {},
                        "lexical_keywords": [],
                        "rationale": "다크 로스팅",
                    }
                ],
                "avoid_notes": [],
                "reference_product_names": [],
                "requested_knowledge_ids": ["RST-01"],
            },
            ensure_ascii=False,
        ),
        json.dumps(
            {
                "assessments": [
                    {
                        "product_id": "1245:no6",
                        "curation_understanding": "깊고 진한 단맛의 다크 블렌드",
                        "fit_points": ["Dark 로스팅"],
                        "mismatches_or_gaps": [],
                        "decision": "recommended",
                        "priority": 1,
                        "decision_reason": "조건 부합",
                    }
                ],
                "recommended_product_ids": ["1245:no6"],
                "alternative_product_ids": [],
                "comparison_product_ids": [],
                "used_knowledge_ids": ["RST-01"],
                "constraint_conflict_note": None,
                "missing_information_guidance": None,
                "answer_body": "올드네이버를 추천합니다.",
            },
            ensure_ascii=False,
        ),
    ]
    call_idx = 0

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal call_idx
        if request.url.path.endswith("/embeddings"):
            return httpx2.Response(
                200,
                json={
                    "data": [{"index": 0, "embedding": [0.5] * EMBEDDING_DIMENSIONS}]
                },
            )
        content = responses[call_idx]
        call_idx += 1
        return httpx2.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": content}}],
                "usage": {
                    "prompt_tokens": 50,
                    "completion_tokens": 20,
                    "total_tokens": 70,
                },
            },
        )

    transport = httpx2.MockTransport(handler)
    orig_u_from_env = UnderstandingHub.from_environment
    orig_m_from_env = MediationHub.from_environment

    def _u_env(*args: object, **kwargs: object) -> UnderstandingHub:
        kwargs["transport"] = transport
        return orig_u_from_env(*args, **kwargs)  # type: ignore[arg-type]

    def _m_env(*args: object, **kwargs: object) -> MediationHub:
        kwargs["transport"] = transport
        return orig_m_from_env(*args, **kwargs)  # type: ignore[arg-type]

    with (
        patch.object(UnderstandingHub, "from_environment", side_effect=_u_env),
        patch.object(MediationHub, "from_environment", side_effect=_m_env),
        patch(
            "coffee_curator.ingestion.adapters.postgres.read_products",
            return_value=[sample_product],
        ),
        patch(
            "coffee_curator.recommendation.adapters.weaviate.WeaviateRetriever.search",
            return_value=[
                RetrievedBean(
                    product_no=1245,
                    code="no6",
                    snapshot_id="snap-cli",
                    page_url="https://unspecialty.com/products/1245",
                    text="상품명: 올드네이버",
                    distance=0.12,
                )
            ],
        ),
    ):
        exit_code = cli.main(
            ["curate", "다크 로스팅 원두만 추천해주세요.", "--request-delay", "0"]
        )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "올드네이버를 추천합니다." in captured.out
    assert "https://unspecialty.com/products/1245" in captured.out
    assert captured.err == ""
