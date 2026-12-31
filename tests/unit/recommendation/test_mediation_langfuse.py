"""Unit tests for MediationLangfuseTracer using real Langfuse SDK + InMemorySpanExporter."""

import json
import logging
from contextlib import contextmanager
from decimal import Decimal
from typing import Any
from unittest.mock import Mock
from uuid import uuid4

from langfuse import Langfuse
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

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
from coffee_curator.log_context import bind_run_id, current_run_id
from coffee_curator.recommendation.adapters.langfuse import mask_sensitive
from coffee_curator.recommendation.mediation.adapters.langfuse import (
    MediationLangfuseTracer,
)
from coffee_curator.recommendation.mediation.models import (
    CandidateAssessment,
    CuratorialMediation,
    PathHit,
    ProductConstraints,
    RetrievalOutcome,
    RetrievalPlan,
    RetrievedCandidate,
    SearchTrack,
    VerifiedProductLink,
)
from coffee_curator.understanding.models import (
    RequestUnderstanding,
    TokenUsage,
    UnderstandingClaim,
)


def _in_memory_langfuse() -> tuple[Langfuse, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    client = Langfuse(
        public_key=f"pk-lf-test-{uuid4().hex}",
        secret_key="sk-lf-test-12345678",
        base_url="http://127.0.0.1:1",
        tracer_provider=TracerProvider(),
        span_exporter=exporter,
        mask=mask_sensitive,
        release="test123",
    )
    return client, exporter


def _span_map(exporter: InMemorySpanExporter) -> dict[str, ReadableSpan]:
    return {span.name: span for span in exporter.get_finished_spans()}


def _attr(span: ReadableSpan, key: str) -> Any:
    assert span.attributes is not None
    return span.attributes.get(key)


@contextmanager
def _capture_events() -> Any:
    events: list[tuple[str, str | None]] = []

    class _Recorder(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            run_id = getattr(record, "run_id", None) or current_run_id()
            events.append((record.getMessage(), run_id))

    handler = _Recorder()
    root_logger = logging.getLogger("coffee_curator")
    previous_level = root_logger.level
    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(handler)
    try:
        yield events
    finally:
        root_logger.removeHandler(handler)
        root_logger.setLevel(previous_level)


def _sample_ports() -> tuple[Mock, Mock, Mock, Mock]:
    prod = CoffeeProduct(
        source=Source(
            snapshot_id="snap-2026",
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
        sensory=SensoryProfile(("다크 초콜릿",), 1, 4, 1),
        roasting=RoastingProfile("Dark", Decimal(65)),
        curation=Curation(("깊고 진한 단맛",), (), ()),
    )
    cand = RetrievedCandidate(
        rank=1,
        product_id="1245:no6",
        product=prod,
        document=documents.build(prod),
        role="constraint_match",
        matched_paths=("structured", "semantic"),
        selection_rationale="track=constraint_match",
        semantic_distance=0.19,
    )

    understander = Mock()
    understander.understand.return_value = RequestUnderstanding(
        query="문의 dev@example.com으로 주세요",
        claims=(
            UnderstandingClaim(
                1, "explicit", "goal", "다크 로스팅 원두 요청", ("다크",), (), "명시"
            ),
        ),
        model_name="qwen3-next-80b",
        knowledge_sha256="abc",
        cited_knowledge_ids=("RST-02",),
        usage=TokenUsage(100, 20, 120),
    )

    planner = Mock()
    planner.plan.return_value = RetrievalPlan(
        mediation_strategy="direct_recommend",
        hard_constraints=ProductConstraints(roast_levels=("Dark",)),
        tracks=(SearchTrack(role="constraint_match", semantic_query="다크 로스팅"),),
        strategy_reason="명확한 다크 요청",
        model_name="qwen3-next-80b",
        usage=TokenUsage(200, 40, 240),
    )

    retriever = Mock()
    retriever.retrieve.return_value = RetrievalOutcome(
        skipped=False,
        skip_reason=None,
        top_k=5,
        snapshot_id="snap-2026",
        catalog_size=118,
        path_hits=(
            PathHit(
                "structured", "constraint_match", "1245:no6", 1, detail="roast=Dark"
            ),
        ),
        hard_filter_excluded_ids=(),
        candidates=(cand,),
    )

    mediator = Mock()
    mediator.mediate.return_value = CuratorialMediation(
        assessments=(
            CandidateAssessment(
                product_id="1245:no6",
                curation_understanding="깊고 진한 단맛의 다크 블렌드",
                fit_points=("Dark 로스팅",),
                mismatches_or_gaps=(),
                decision="recommended",
                priority=1,
                decision_reason="정확히 부합",
            ),
        ),
        recommended_product_ids=("1245:no6",),
        alternative_product_ids=(),
        comparison_product_ids=(),
        used_knowledge_ids=("RST-02",),
        unknown_knowledge_ids=(),
        constraint_conflict_note=None,
        missing_information_guidance=None,
        answer_body="올드네이버를 추천합니다.",
        verified_links=(
            VerifiedProductLink(
                product_id="1245:no6",
                name="올드네이버",
                roastery="스티머스 커피",
                decision="recommended",
                page_url="https://unspecialty.com/products/1245",
            ),
        ),
        answer="올드네이버를 추천합니다.\n\n---\n### 상품 페이지\n- 올드네이버 (스티머스 커피): https://unspecialty.com/products/1245",
        model_name="qwen3-next-80b",
        usage=TokenUsage(300, 80, 380),
    )
    return understander, planner, retriever, mediator


def test_records_four_stage_trace_masks_pii_and_preserves_usage_and_run_id() -> None:
    knowledge = load_knowledge()
    client, exporter = _in_memory_langfuse()
    understander, planner, retriever, mediator = _sample_ports()

    with (
        _capture_events() as events,
        bind_run_id("fallback-id"),
        MediationLangfuseTracer(
            client,
            understanding_model="qwen3-next-80b",
            mediation_model="qwen3-next-80b",
            embedding_model="bge-m3",
            version="test123",
        ) as tracer,
    ):
        result = tracer.recommend(
            "다크 원두 추천, 연락은 dev@example.com으로 주세요",
            understander=understander,
            planner=planner,
            retriever=retriever,
            mediator=mediator,
            knowledge=knowledge,
            top_k=5,
        )
        trace_id = tracer.trace_id

    assert trace_id is not None
    assert result.mediation.recommended_product_ids == ("1245:no6",)

    spans = _span_map(exporter)
    assert set(spans) == {
        "curatorial-recommendation",
        "request-understanding",
        "retrieval-planning",
        "hybrid-retrieval",
        "curatorial-mediation",
    }
    root = spans["curatorial-recommendation"]
    for child_name in (
        "request-understanding",
        "retrieval-planning",
        "hybrid-retrieval",
        "curatorial-mediation",
    ):
        child = spans[child_name]
        assert child.parent is not None
        assert root.context is not None
        assert child.parent.span_id == root.context.span_id

    # PII masked while public page_url and usage_summary counts are NOT redacted!
    root_input = str(_attr(root, "langfuse.observation.input"))
    assert "dev@example.com" not in root_input
    assert "[REDACTED_EMAIL]" in root_input

    root_output = str(_attr(root, "langfuse.observation.output"))
    assert "https://unspecialty.com/products/1245" in root_output

    root_meta_raw = str(_attr(root, "langfuse.observation.metadata.usage_summary"))
    meta_usage = json.loads(root_meta_raw)
    assert meta_usage == {"input_count": 600, "output_count": 140, "total_count": 740}

    # Log correlation uses Langfuse trace_id consistently
    logged_by_event = dict(events)
    assert logged_by_event["curatorial_recommendation_traced"] == trace_id
    assert logged_by_event["curatorial_recommendation_finished"] == trace_id


def test_root_observation_start_failure_skips_child_traces_without_repeating_work() -> (
    None
):
    knowledge = load_knowledge()
    client, exporter = _in_memory_langfuse()
    understander, planner, retriever, mediator = _sample_ports()

    original_start = client.start_as_current_observation

    def fail_root(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("name") == "curatorial-recommendation":
            raise RuntimeError("otel down")
        return original_start(*args, **kwargs)

    client.start_as_current_observation = fail_root  # type: ignore[method-assign]

    with MediationLangfuseTracer(
        client,
        understanding_model="qwen3-next-80b",
        mediation_model="qwen3-next-80b",
        embedding_model="bge-m3",
    ) as tracer:
        result = tracer.recommend(
            "다크 원두 추천",
            understander=understander,
            planner=planner,
            retriever=retriever,
            mediator=mediator,
            knowledge=knowledge,
        )

    assert result.mediation.recommended_product_ids == ("1245:no6",)
    assert exporter.get_finished_spans() == ()
    assert understander.understand.call_count == 1
    assert planner.plan.call_count == 1
    assert retriever.retrieve.call_count == 1
    assert mediator.mediate.call_count == 1
