from coffee_curator.recommendation.models import RetrievedBean
from coffee_curator.recommendation.prompt import build_prompts


def test_prompt_pairs_each_candidate_with_its_source_in_retrieval_order() -> None:
    candidates = [
        RetrievedBean(
            product_no=101,
            code="nutty-blend",
            snapshot_id="snap-1",
            page_url="https://unspecialty.com/product/detail.html?product_no=101",
            text="상품명: 너티 블렌드\n컵 노트: 아몬드, 다크 초콜릿",
            distance=0.12,
        ),
        RetrievedBean(
            product_no=102,
            code="choco-blend",
            snapshot_id="snap-1",
            page_url="https://unspecialty.com/product/detail.html?product_no=102",
            text="상품명: 초코 블렌드\n컵 노트: 헤이즐넛, 카카오",
            distance=0.18,
        ),
    ]

    system_prompt, user_prompt = build_prompts("고소한 라테용 원두 추천", candidates)

    assert "원두" in system_prompt
    assert "출처" in system_prompt
    assert "고소한 라테용 원두 추천" in user_prompt
    first, second = candidates
    assert (
        user_prompt.index(first.text)
        < user_prompt.index(first.page_url)
        < user_prompt.index(second.text)
        < user_prompt.index(second.page_url)
    )
