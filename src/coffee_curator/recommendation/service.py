"""Core Naive RAG orchestration: embed query -> retrieve top-K beans -> generate answer."""

import logging

from . import prompt
from .models import RecommendationError, RecommendationResult
from .ports import AnswerGenerator, BeanRetriever, QueryEmbedder

DEFAULT_TOP_K = 5
NO_RESULTS_MESSAGE = "조건에 맞는 원두 상품을 찾지 못했습니다."
logger = logging.getLogger(__name__)


def recommend(
    query: str,
    embedder: QueryEmbedder,
    retriever: BeanRetriever,
    generator: AnswerGenerator,
    *,
    top_k: int = DEFAULT_TOP_K,
) -> RecommendationResult:
    normalized_query = query.strip()
    if not normalized_query:
        raise RecommendationError("input", "empty_query", kind="input")
    if top_k < 1:
        raise RecommendationError("input", "invalid_top_k", kind="input")

    vector = embedder.embed_query(normalized_query)
    candidates = retriever.search(vector, limit=top_k)
    logger.info(
        "beans_retrieved",
        extra={"context": {"top_k": top_k, "retrieved": len(candidates)}},
    )
    if not candidates:
        return RecommendationResult(
            query=normalized_query, answer=NO_RESULTS_MESSAGE, candidates=()
        )

    system_prompt, user_prompt = prompt.build_prompts(normalized_query, candidates)
    answer = generator.generate(system_prompt, user_prompt)
    return RecommendationResult(
        query=normalized_query, answer=answer, candidates=tuple(candidates)
    )
