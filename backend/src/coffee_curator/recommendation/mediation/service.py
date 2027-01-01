from typing import Literal

from pydantic import Field

from ...catalog.repository import Bean, Catalog, compact
from ...knowledge import KnowledgeRepository
from ...tracing import Trace
from ...understanding.fields import Contract
from ..result import Card, Product, Result
from ..search.planning import SearchRequest
from ..search.service import SearchResult
from .ports import MediationChatModel
from .prompts import RECOMMEND


class Choice(Contract):
    name: str
    roastery: str
    title: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    experience: str = Field(min_length=1)
    caution: str = ""
    evidence: list[str] = Field(min_length=1)


class Draft(Contract):
    mode: Literal["pick", "peers", "none"]
    summary: str = Field(min_length=1)
    cards: list[Choice] = Field(max_length=3)


def validate_evidence(
    b: Bean, keys: list[str], ids: list[str], knowledge: dict[str, str]
) -> dict[str, str]:
    facts = {**b.paragraphs, **b.facts}
    if (
        not set(keys).intersection(b.paragraphs)
        or set(keys) - facts.keys()
        or set(ids) - knowledge.keys()
    ):
        raise InvalidRecommendation("invalid_evidence")
    return {key: facts[key] for key in keys}


def identify(item: Choice, selected: list[str], catalog: Catalog) -> str | None:
    """Resolve the exact seller and name inside this candidate set, never by rank."""
    matches = [
        key
        for key in selected
        if compact(item.roastery) == compact(catalog[key].product.roastery.name)
        and compact(item.name)
        in {compact(catalog[key].sale_name), compact(catalog[key].product.name)}
    ]
    return matches[0] if len(matches) == 1 else None


def assemble(
    req: SearchRequest, found: SearchResult, catalog: Catalog, knowledge: dict[str, str]
) -> dict[str, object]:
    return {
        "understanding": req.understanding.to_dict(),
        "reference": {**req.reference.evidence(), "policy": req.target.policy}
        if req.reference and req.target
        else None,
        "candidates": [
            {
                **catalog[k].evidence(),
                "options": [o.model_dump() for o in found.scope.options[k]],
            }
            for k in found.selected
        ],
        "knowledge": knowledge,
        "request": req.understanding.query,
        "task": "후보를 전부 비교하고 사용자가 직접 선택할 수 있도록 mode, summary, cards를 작성하세요. 카드별 evidence는 해당 원두의 원천 큐레이션 (H, D, S로 시작하는 실제 키)을 포함하세요.",
    }


def comparison(bean: Bean, reference: Bean | None) -> str:
    if not reference or reference.id == bean.id:
        return ""
    fields = []
    for key, label in (("acidity", "산미"), ("body", "바디감")):
        before = getattr(reference.product.sensory, key, None)
        after = getattr(bean.product.sensory, key, None)
        if before and after:
            fields.append(f"{label} {before}/5 → {after}/5")
    if not fields:
        return ""
    return f"{reference.product.name}와 비교 · " + " / ".join(fields)


def mediate(
    req: SearchRequest,
    found: SearchResult,
    catalog: Catalog,
    repo: KnowledgeRepository,
    chat: MediationChatModel,
    trace: Trace,
) -> Result:
    knowledge = {
        u.id: u.format_for_prompt()
        for u in repo.select(req.understanding.cited_knowledge_ids)
    }
    draft = trace.generate(
        "mediation", chat, RECOMMEND, assemble(req, found, catalog, knowledge), Draft
    )
    with trace.span("validation", {"selected": found.selected}) as record:
        return _validate(draft, req, found, catalog, knowledge, repo, trace.id, record)


class InvalidRecommendation(ValueError):
    """Stable failure codes without copying arbitrary provider text to the trace."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _validate(
    draft: Draft,
    req: SearchRequest,
    found: SearchResult,
    catalog: Catalog,
    knowledge: dict[str, str],
    repo: KnowledgeRepository,
    run_id: str,
    record: dict[str, object],
) -> Result:
    ids = [identify(item, found.selected, catalog) for item in draft.cards]
    record["resolved_cards"] = ids
    if (
        len(set(ids) - {None}) != sum(key is not None for key in ids)
        or (draft.mode == "none") != (not ids)
        or (draft.mode == "peers" and len(ids) < 2)
    ):
        raise InvalidRecommendation("invalid_selection")
    # A partial response could change the chosen order, comparison or recommendation.
    # Withhold invalid drafts instead of writing a new summary or supplying citations.
    cards = []
    presented: dict[str, list[str]] = {}
    record["presented_evidence"] = presented
    for item, key in zip(draft.cards, ids, strict=True):
        if key is None:
            record["unresolved_selection"] = item.name
            raise InvalidRecommendation("unresolved_selection")
        bean = catalog[key]
        ids_used = [k for k in item.evidence if k in knowledge]
        selected = [k for k in item.evidence if k not in knowledge]
        try:
            evidence = validate_evidence(bean, selected, ids_used, knowledge)
        except ValueError:
            record["invalid_evidence"] = {"id": key, "keys": item.evidence}
            raise
        presented[bean.id] = item.evidence
        cards.append(
            Card(
                product=Product.from_bean(bean),
                matching=found.scope.options[bean.id],
                title=item.title,
                comparison=comparison(bean, req.reference),
                reason=item.reason,
                experience=item.experience,
                caution=item.caution,
                evidence=evidence,
                knowledge=[u.title for u in repo.select(ids_used)],
            )
        )
    notices = []
    required = req.requested_reference_id
    if required is not None:
        if required not in found.scope.options:
            reasons = ", ".join(found.scope.excluded[required])
            notices.append(
                f"기준 원두를 추천에 포함할 수 없어요. 제외 사유 · {reasons}"
            )
        elif not any(card.product.id == required for card in cards):
            raise InvalidRecommendation("missing_requested_reference")
    if found.degraded:
        exception = (
            "포함을 요청하신 기준 원두 외에는 " if required in found.selected else ""
        )
        notices.append(
            f"의미 검색을 사용할 수 없었어요. {exception}"
            "상품 정보나 원문에서 요청과 직접 일치하는 원두만 후보로 골랐어요."
        )
    if req.target and not req.reference:
        notices.append("기준 원두를 특정하지 못해 말씀하신 경험만 반영했어요.")
    return Result(
        run_id=run_id,
        mode=draft.mode,
        summary=draft.summary,
        cards=cards,
        notices=notices,
    )
