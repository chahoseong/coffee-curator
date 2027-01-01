from unittest.mock import Mock

import pytest

from coffee_curator.recommendation import service
from coffee_curator.recommendation.models import RecommendationError, RetrievedBean


def _bean(idx: int) -> RetrievedBean:
    return RetrievedBean(
        product_no=100 + idx,
        code=f"bean-{idx}",
        snapshot_id="snap-1",
        page_url=f"https://unspecialty.com/product/detail.html?product_no={100 + idx}",
        text=f"상품명: 테스트 원두 {idx}\n컵 노트: 견과류",
        distance=0.1 * idx,
    )


def test_default_recommendation_uses_five_results_and_the_trimmed_query() -> None:
    embedder = Mock()
    embedder.embed_query.return_value = [0.25] * 1024
    candidates = [_bean(i) for i in range(1, 6)]
    retriever = Mock()
    retriever.search.return_value = candidates
    generator = Mock()
    generator.generate.return_value = "테스트 원두 1을 추천합니다."

    result = service.recommend(
        "  산미가 적은 라테용 원두  ", embedder, retriever, generator
    )

    assert result.query == "산미가 적은 라테용 원두"
    assert result.answer == "테스트 원두 1을 추천합니다."
    assert result.candidates == tuple(candidates)
    embedder.embed_query.assert_called_once_with("산미가 적은 라테용 원두")
    retriever.search.assert_called_once_with([0.25] * 1024, limit=5)
    generator.generate.assert_called_once()
    _, user_prompt = generator.generate.call_args.args
    assert result.query in user_prompt


def test_empty_search_returns_a_message_without_generation() -> None:
    embedder = Mock()
    embedder.embed_query.return_value = [0.1] * 1024
    retriever = Mock()
    retriever.search.return_value = []
    generator = Mock()

    result = service.recommend("특이한 원두", embedder, retriever, generator)

    assert result.candidates == ()
    assert result.answer == service.NO_RESULTS_MESSAGE
    generator.generate.assert_not_called()


@pytest.mark.parametrize(
    ("query", "top_k", "reason"),
    [("   ", 5, "empty_query"), ("라테", 0, "invalid_top_k")],
)
def test_invalid_requests_fail_before_embedding(
    query: str, top_k: int, reason: str
) -> None:
    embedder, retriever, generator = Mock(), Mock(), Mock()

    with pytest.raises(RecommendationError) as caught:
        service.recommend(query, embedder, retriever, generator, top_k=top_k)

    assert caught.value.kind == "input"
    assert caught.value.reason == reason
    embedder.embed_query.assert_not_called()


def test_display_name_reads_product_name_from_document_or_falls_back() -> None:
    assert _bean(1).display_name == "테스트 원두 1"
    fallback = RetrievedBean(42, "no7", "snap", "https://example.test", "본문만 있음")
    assert fallback.display_name == "42/no7"
