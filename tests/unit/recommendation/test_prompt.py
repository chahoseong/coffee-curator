from coffee_curator.recommendation.models import RetrievedBean
from coffee_curator.recommendation.prompt import build_prompts


def test_build_prompts_includes_query_candidate_text_and_page_urls() -> None:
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
    for idx, bean in enumerate(candidates, start=1):
        assert f"[후보 {idx}]" in user_prompt
        assert bean.text in user_prompt
        assert bean.page_url in user_prompt
