from typing import Literal

from pydantic import Field

from ...catalog.repository import Bean, Catalog, compact
from ...knowledge import KnowledgeRepository
from ...tracing import Trace
from ...understanding.intent import Contract
from ..result import Card, Product, Result
from ..search.planning import SearchRequest, mentions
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
        raise ValueError("invalid_evidence")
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
        "intent": req.intent.model_dump(exclude_defaults=True),
        "reference": req.reference.evidence() if req.reference else None,
        "candidates": [
            {
                **catalog[k].evidence(),
                "options": [o.model_dump() for o in found.scope.options[k]],
            }
            for k in found.selected
        ],
        "knowledge": knowledge,
        "request": req.original,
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
        for u in repo.select([*req.intent.knowledge[:3], "SEN-06"])
    }
    draft = trace.generate(
        "mediation", chat, RECOMMEND, assemble(req, found, catalog, knowledge), Draft
    )
    trace.stage = "validation"
    ids = [identify(item, found.selected, catalog) for item in draft.cards]
    trace.data["resolved_cards"] = ids
    if (
        len(set(ids) - {None}) != sum(key is not None for key in ids)
        or (draft.mode == "none") != (not ids)
        or (draft.mode == "peers" and len(ids) < 2)
    ):
        raise ValueError("invalid_selection")
    summary_ids = {b.id for b in mentions(draft.summary, catalog)}
    if req.reference:
        summary_ids.discard(req.reference.id)
    # A summary can name a different bean even when the card uses a paraphrase.
    unexpected = summary_ids - set(ids)
    cards = []
    rejected: list[str] = []
    for item, key in zip(draft.cards, ids, strict=True):
        if key is None:
            rejected.append(item.name)
            continue
        bean = catalog[key]
        # A valid ID alone does not guarantee that the prose describes that bean.
        named = {
            b.id
            for b in mentions(f"{item.title} {item.reason} {item.experience}", catalog)
        }
        if req.reference:
            named.discard(req.reference.id)
        if unexpected and bean.id not in summary_ids and bean.id not in named:
            named.update(unexpected)
        if named and bean.id not in named:
            trace.data.setdefault("name_conflicts", {})[bean.id] = sorted(named)
            rejected.append(bean.id)
            continue
        ids_used = [k for k in item.evidence if k in knowledge]
        selected = [k for k in item.evidence if k not in knowledge]
        # If only product facts are cited, also show a verified description as context.
        if selected and set(selected) <= bean.facts.keys():
            selected.append(next(iter(bean.paragraphs)))
        try:
            evidence = validate_evidence(bean, selected, ids_used, knowledge)
        except ValueError:
            # Never pass along the comparison if any of its products was discarded.
            rejected.append(bean.id)
            continue
        trace.data.setdefault("presented_evidence", {})[bean.id] = list(evidence)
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
    if rejected:
        trace.data["invalid_evidence"] = rejected
        if not cards:
            raise ValueError("no_grounded_cards")
        notices.append(
            "일부 원두의 근거를 확인하지 못해 해당 원두와 비교 요약을 제외했어요."
        )
        draft.mode = "peers" if len(cards) > 1 else "pick"
    required = req.requested_reference_id
    if required is not None:
        if required not in found.scope.options:
            reasons = ", ".join(found.scope.excluded[required])
            notices.append(
                f"기준 원두를 추천에 포함할 수 없어요. 제외 사유 · {reasons}"
            )
        elif not any(card.product.id == required for card in cards):
            raise ValueError("missing_requested_reference")
    if rejected or (cards and unexpected):
        draft.summary = " ".join(
            f"{card.product.name} · {card.title}" for card in cards
        )
    if found.degraded:
        notices.append(
            "의미 검색이 지연되어 상품 정보와 원문에서 직접 확인되는 후보만 비교했어요."
        )
    if req.intent.reference and not req.reference:
        notices.append("기준 원두를 특정하지 못해 말씀하신 경험만 반영했어요.")
    return Result(
        run_id=trace.id,
        mode=draft.mode,
        summary=draft.summary,
        cards=cards,
        notices=notices,
    )
