"""Zero-shot prompt builder for coffee bean recommendation."""

from collections.abc import Sequence

from .models import RetrievedBean

SYSTEM_PROMPT = (
    "당신은 홈브루잉 사용자를 돕는 원두 추천 어시스턴트 Coffee Curator입니다.\n"
    "반드시 제공된 원두 상품 자료만을 근거로 사용자의 취향과 마실 음료 또는 추출 방식에 맞는 원두 후보를 추천하고 비교해 설명하세요.\n"
    "상품 자료에서 직접 확인한 특성(컵 노트, 산미, 바디감, 로스팅, 구성 원료, 상품 설명 등)과 이를 바탕으로 내린 추천 판단을 구분해 설명하고, 자료에 없는 내용은 추측해 단정하지 마세요.\n"
    "추천하는 각 원두의 판매 페이지 URL을 출처로 함께 안내하세요."
)


def build_prompts(query: str, candidates: Sequence[RetrievedBean]) -> tuple[str, str]:
    blocks: list[str] = []
    for idx, bean in enumerate(candidates, start=1):
        blocks.append(f"[후보 {idx}]\n{bean.text}\n출처 URL: {bean.page_url}")
    context = "\n\n".join(blocks)
    user_prompt = f"사용자 질문:\n{query}\n\n검색된 원두 상품 자료:\n{context}"
    return SYSTEM_PROMPT, user_prompt
