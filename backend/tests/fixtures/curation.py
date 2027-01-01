import json
from collections.abc import Sequence

from coffee_curator.catalog.repository import Bean, Catalog, Offer
from coffee_curator.ingestion.documents import build
from coffee_curator.ingestion.models import (
    CoffeeProduct,
    Curation,
    Roastery,
    RoastingProfile,
    SensoryProfile,
    Source,
)
from coffee_curator.knowledge import load_knowledge
from coffee_curator.recommendation.models import RetrievedBean
from coffee_curator.recommendation.pipeline import Pipeline
from coffee_curator.understanding.models import (
    ModelResponse,
    RequestUnderstanding,
    TokenUsage,
)
from coffee_curator.understanding.service import understand_request


def bean(
    i: int = 1,
    *,
    name: str = "",
    story: str = "고소한 곡물과 초콜릿",
    decaf: bool | None = None,
    body: int = 3,
    available: bool = True,
) -> Bean:
    p = CoffeeProduct(
        Source(
            "snapshot",
            "file",
            i,
            "url",
            11,
            str(i),
            "https://unspecialty.com/product/detail.html?product_no=11",
        ),
        Roastery("roastery", "로스터리"),
        name or f"원두 {i}",
        "blend",
        decaf,
        (),
        SensoryProfile(("곡물",), 2, body, 1),
        RoastingProfile("Dark", None),
        Curation(("원두 소개",), (), (story,)),
    )
    return Bean(
        p,
        p.name + " (원두)",
        "",
        "2026-12-24T08:13:28+00:00",
        [
            Offer(label="100g", grams=100, price=9500),
            Offer(label="200g", grams=200, price=22000),
        ]
        if available
        else [],
        {"컵 노트": "곡물"},
    )


def catalog(*items: Bean) -> Catalog:
    return {b.id: b for b in items}


def claim(
    aspect: str = "preference",
    statement: str = "고소한 커피",
    *,
    unit: int = 1,
    epistemic_type: str = "explicit",
    **kwargs: object,
) -> dict[str, object]:
    return {
        "unit": unit,
        "epistemic_type": epistemic_type,
        "aspect": aspect,
        "statement": statement,
        "reasoning": "요청 근거",
        "evidence_quotes": [statement],
        **kwargs,
    }


def target(name: str, policy: str = "exclude") -> dict[str, object]:
    return claim("reference", name, reference={"name": name, "policy": policy})


def response(*claims: dict[str, object]) -> dict[str, object]:
    return {"claims": list(claims)}


def parsed(query: str, *claims: dict[str, object]) -> RequestUnderstanding:
    return understand_request(query, FakeHub(response(*claims)), load_knowledge())


def choice(pid: str = "11:1") -> dict[str, object]:
    return {
        "name": f"원두 {pid.split(':')[1]}",
        "roastery": "로스터리",
        "title": "고소한 맛",
        "reason": "곡물과 초콜릿 향이 어울려요.",
        "experience": "고소한 여운",
        "evidence": ["S1", "F1"],
    }


def draft(*choices: dict[str, object]) -> dict[str, object]:
    return {
        "mode": "pick",
        "summary": "취향에 따른 추천",
        "cards": choices or [choice()],
    }


GUIDE = {
    "title": "컵 속의 곡물",
    "paragraphs": ["한 모금의 여운", "선정 배경과 풍미"],
    "focus": "단맛에 주목해요.",
    "evidence": ["S1", "SEN-06"],
}


class FakeHub:
    model_name = "test"
    embedding_model = "test-embedding"

    def __init__(self, *outputs: object):
        self.outputs = iter(outputs)
        self.calls: list[str] = []
        self.embeddings: list[list[str]] = []
        self.rows: list[RetrievedBean] = []
        self.limits: list[int] = []

    def understand(self, system_prompt: str, user_prompt: str) -> ModelResponse:
        return self.complete_json(system_prompt, user_prompt)

    def complete_json(self, system_prompt: str, user_prompt: str) -> ModelResponse:
        self.calls.append(user_prompt)
        return ModelResponse(json.dumps(next(self.outputs)), TokenUsage(10, 2, 12))

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        self.embeddings.append(list(texts))
        return [[1.0] for text in texts]

    def search(self, vector: list[float], *, limit: int) -> list[RetrievedBean]:
        self.limits.append(limit)
        return self.rows[:limit]

    def pipeline(self, items: Catalog) -> Pipeline:
        for i, b in enumerate(items.values()):
            doc = build(b.product)
            self.rows.append(
                RetrievedBean(
                    doc.product_no,
                    doc.code,
                    doc.snapshot_id,
                    doc.page_url,
                    doc.text,
                    i / 100,
                )
            )
        return Pipeline(items, load_knowledge(), self, self, self, self)
