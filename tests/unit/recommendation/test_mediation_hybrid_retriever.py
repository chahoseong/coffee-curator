"""Unit tests for PostgresWeaviateHybridRetriever: multi-path hits, hard constraints, and ablation."""

from collections.abc import Sequence
from decimal import Decimal

from coffee_curator.ingestion.models import (
    CoffeeProduct,
    Curation,
    Roastery,
    RoastingProfile,
    SensoryProfile,
    Source,
)
from coffee_curator.recommendation.mediation.adapters.hybrid_retriever import (
    PostgresWeaviateHybridRetriever,
)
from coffee_curator.recommendation.mediation.models import (
    ProductConstraints,
    RetrievalPlan,
    SearchTrack,
)
from coffee_curator.recommendation.models import RetrievedBean


def _product(
    pno: int,
    code: str,
    name: str,
    *,
    roast: str | None = "Light",
    decaf: bool | None = None,
    acidity: int | None = 3,
    body: int | None = 3,
    cup_notes: tuple[str, ...] = ("견과류",),
    headline: tuple[str, ...] = ("소개",),
    story: tuple[str, ...] = (),
) -> CoffeeProduct:
    return CoffeeProduct(
        source=Source(
            snapshot_id="snap-test",
            path="categories/blend.json",
            index=pno,
            url="https://api.unspecialty.com/ai/blend.json",
            product_no=pno,
            code=code,
            page_url=f"https://unspecialty.com/products/{pno}",
        ),
        roastery=Roastery("roastery", "테스트 로스터리"),
        name=name,
        category="blend",
        is_decaffeinated=decaf,
        components=(),
        sensory=SensoryProfile(cup_notes, acidity, body, 1)
        if acidity is not None or body is not None
        else None,
        roasting=RoastingProfile(roast, Decimal(75)) if roast is not None else None,
        curation=Curation(headline, (), story) if headline or story else None,
    )


class _StubEmbedder:
    embedding_model = "bge-m3"

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[float(idx + 1)] * 4 for idx, _ in enumerate(texts)]


class _StubVectorRetriever:
    def __init__(self, responses: list[list[RetrievedBean]]) -> None:
        self._responses = list(responses)
        self.calls: int = 0

    def search(self, vector: list[float], *, limit: int) -> list[RetrievedBean]:
        del vector, limit
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        return list(self._responses[idx]) if self._responses else []


def _rb(product: CoffeeProduct, distance: float) -> RetrievedBean:
    return RetrievedBean(
        product_no=product.source.product_no,
        code=product.source.code,
        snapshot_id=product.source.snapshot_id,
        page_url=product.source.page_url,
        text=f"상품명: {product.name}",
        distance=distance,
    )


def test_hard_constraints_stay_enforced_under_recommend_with_alternatives() -> None:
    decaf_med_dark = _product(
        1148,
        "no17",
        "클라리멘토 디카페인",
        roast="Medium Dark",
        decaf=True,
        acidity=1,
        body=2,
        cup_notes=("카카오 닙스", "꿀"),
    )
    decaf_light = _product(
        1148,
        "no21",
        "에티오피아 디카페인",
        roast="Light",
        decaf=True,
        acidity=3,
        body=2,
        cup_notes=("복숭아",),
    )
    regular_dark = _product(
        1245,
        "no6",
        "올드네이버",
        roast="Dark",
        decaf=None,  # unknown decaf must NEVER pass decaf=True hard constraint!
        acidity=1,
        body=4,
    )

    embedder = _StubEmbedder()
    vector_retriever = _StubVectorRetriever(
        [
            [_rb(regular_dark, 0.10), _rb(decaf_med_dark, 0.20)],
            [
                _rb(regular_dark, 0.12),
                _rb(decaf_light, 0.18),
                _rb(decaf_med_dark, 0.22),
            ],
        ]
    )
    retriever = PostgresWeaviateHybridRetriever(
        embedder,
        vector_retriever,
        products=[decaf_med_dark, decaf_light, regular_dark],
    )

    plan = RetrievalPlan(
        mediation_strategy="recommend_with_alternatives",
        hard_constraints=ProductConstraints(is_decaffeinated=True),
        tracks=(
            SearchTrack(
                role="constraint_match",
                semantic_query="고소한 다크 로스팅 디카페인",
                soft_preferences=ProductConstraints(roast_levels=("Dark",)),
            ),
            SearchTrack(
                role="experience_alternative",
                semantic_query="부드럽고 쓴맛 적은 고소한 디카페인",
                soft_preferences=ProductConstraints(
                    roast_levels=("Medium Dark", "Light")
                ),
            ),
        ),
    )

    outcome = retriever.retrieve(plan, top_k=5)

    assert not outcome.skipped
    assert len(embedder.calls) == 1  # single batch call for 2 tracks
    assert len(embedder.calls[0]) == 2
    assert "1245:no6" not in outcome.candidate_product_ids
    assert "1245:no6" in outcome.hard_filter_excluded_ids
    assert set(outcome.candidate_product_ids) == {"1148:no17", "1148:no21"}
    # Semantic path hit for regular_dark is still recorded for diagnosis!
    assert any(
        h.path == "semantic" and h.product_id == "1245:no6" for h in outcome.path_hits
    )


def test_clarify_only_skips_embedding_and_vector_search() -> None:
    bean = _product(1245, "no6", "올드네이버", roast="Dark")
    embedder = _StubEmbedder()
    vector_retriever = _StubVectorRetriever([])
    retriever = PostgresWeaviateHybridRetriever(
        embedder, vector_retriever, products=[bean]
    )

    plan = RetrievalPlan(
        mediation_strategy="clarify_only",
        hard_constraints=ProductConstraints(),
        tracks=(),
        strategy_reason="기준 상품명과 선호 향미 정보가 모두 부족함",
    )

    outcome = retriever.retrieve(plan, top_k=5)

    assert outcome.skipped is True
    assert outcome.skip_reason == "기준 상품명과 선호 향미 정보가 모두 부족함"
    assert outcome.candidates == ()
    assert embedder.calls == []
    assert vector_retriever.calls == 0


def test_multi_track_round_robin_preserves_both_roles_and_resolves_reference() -> None:
    dark_bean = _product(1245, "no6", "올드네이버", roast="Dark", acidity=1, body=4)
    alt_bean = _product(
        1148,
        "no15",
        "누베그리스",
        roast="Medium Dark",
        acidity=2,
        body=2,
        cup_notes=("아몬드 초콜릿", "부드러운"),
    )
    light_bean = _product(
        1148,
        "no5",
        "크리스마스 블렌드",
        roast="Light",
        acidity=3,
        body=2,
        story=("올해를 마무리하기 좋은 방법",),
    )

    embedder = _StubEmbedder()
    vector_retriever = _StubVectorRetriever(
        [
            [_rb(dark_bean, 0.15), _rb(light_bean, 0.30)],
            [_rb(alt_bean, 0.14), _rb(light_bean, 0.25)],
        ]
    )
    retriever = PostgresWeaviateHybridRetriever(
        embedder,
        vector_retriever,
        products=[dark_bean, alt_bean, light_bean],
    )

    plan = RetrievalPlan(
        mediation_strategy="recommend_with_alternatives",
        hard_constraints=ProductConstraints(),
        tracks=(
            SearchTrack(
                role="constraint_match",
                semantic_query="다크 로스팅 원두",
                soft_preferences=ProductConstraints(roast_levels=("Dark",)),
            ),
            SearchTrack(
                role="experience_alternative",
                semantic_query="고소하고 부드러운 아몬드 초콜릿",
                soft_preferences=ProductConstraints(roast_levels=("Medium Dark",)),
                lexical_keywords=("아몬드 초콜릿",),
            ),
        ),
        reference_product_names=("올드네이버",),
    )

    outcome = retriever.retrieve(plan, top_k=2)

    assert len(outcome.candidates) == 2
    roles = {c.role for c in outcome.candidates}
    assert roles == {"constraint_match", "experience_alternative"}
    assert [p.name for p in outcome.reference_products] == ["올드네이버"]
    # Lossless bridge to RetrievedBean for Naive RAG ablation
    naive_bean = outcome.candidates[0].to_retrieved_bean()
    assert naive_bean.page_url.startswith("https://unspecialty.com/products/")
    assert "상품명:" in naive_bean.text
