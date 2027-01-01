import re
from dataclasses import dataclass

from ...catalog.repository import Bean, Catalog, Offer, compact
from ...understanding.fields import Conditions
from .planning import SearchRequest


@dataclass
class Scope:
    options: dict[str, list[Offer]]
    excluded: dict[str, list[str]]


def matching_offers(bean: Bean, c: Conditions) -> list[Offer]:
    return [
        o
        for o in bean.offers
        if (not c.grams or o.grams == c.grams)
        and (
            not c.max_price
            or o.price * (c.per_grams or o.grams) <= c.max_price * o.grams
        )
    ]


def _matches_term(condition: str, value: str) -> bool:
    """Allow complete terms in compound labels, never fragments of a word."""
    wanted = compact(condition)
    words = re.findall(r"[^\W_]+", value.casefold())
    return any(
        "".join(words[start:end]) == wanted
        for start in range(len(words))
        for end in range(start + 1, len(words) + 1)
    )


def violations(b: Bean, c: Conditions) -> list[str]:
    p = b.product
    missing = []
    if not b.offers:
        missing.append("판매 종료")
    if not b.paragraphs:
        missing.append("원천 큐레이션 없음")
    if c.decaf is not None and p.is_decaffeinated != c.decaf:
        missing.append("카페인 조건")
    if c.kind and (c.kind == "blend") != (p.category in ("blend", "unspecialty-blend")):
        missing.append("원두 유형")
    if c.roast and (
        not p.roasting
        or not p.roasting.roast_level
        or compact(p.roasting.roast_level) not in {compact(r) for r in c.roast}
    ):
        missing.append("로스팅")
    if c.roaster and compact(c.roaster) not in b.roaster_aliases:
        missing.append("로스터리")
    if c.acidity_max and (
        not p.sensory or not p.sensory.acidity or p.sensory.acidity > c.acidity_max
    ):
        missing.append("산미")
    if c.body_min and (
        not p.sensory or not p.sensory.body or p.sensory.body < c.body_min
    ):
        missing.append("바디감")
    if (c.country or c.process or c.variety) and not any(
        (
            not c.country
            or (
                part.origin and compact(c.country) == compact(part.origin.country or "")
            )
        )
        and (not c.process or _matches_term(c.process, part.processing_method or ""))
        and (not c.variety or any(_matches_term(c.variety, v) for v in part.varieties))
        for part in p.components
    ):
        missing.append("산지·가공·품종")
    if b.offers and not matching_offers(b, c):
        missing.append(
            "용량"
            if c.grams and not any(o.grams == c.grams for o in b.offers)
            else "가격"
        )
    return missing


def eligible(request: SearchRequest, catalog: Catalog) -> Scope:
    scope = Scope({}, {})
    for pid, b in catalog.items():
        reasons = violations(b, request.conditions)
        if (
            request.reference
            and request.reference.id == pid
            and request.target
            and request.target.policy == "exclude"
        ):
            reasons.append("기준 원두")
        if reasons:
            scope.excluded[pid] = reasons
        else:
            scope.options[pid] = matching_offers(b, request.conditions)
    return scope


def no_match(request: SearchRequest, scope: Scope, catalog: Catalog) -> str:
    c = request.conditions
    other_sizes = sorted(
        {
            o.grams
            for pid, reasons in scope.excluded.items()
            if reasons == ["용량"]
            for o in matching_offers(catalog[pid], c.model_copy(update={"grams": None}))
        }
    )
    if c.grams and other_sizes:
        sizes = ", ".join(f"{n}g" for n in other_sizes[:4])
        return f"다른 필수 조건까지 맞는 {c.grams}g 상품은 없어요. {sizes} 옵션은 있으니 용량을 바꿔 다시 요청해 보세요."
    if c.max_price and any(r == ["가격"] for r in scope.excluded.values()):
        return f"다른 필수 조건을 충족하는 상품 중 {c.max_price:,}원 이내의 옵션은 없어요. 예산을 조정해 보세요."
    return "수집 당시 판매 가능한 원두 중 필수 조건을 모두 확인할 수 있는 상품이 없어요. 꼭 필요한 조건만 남겨 다시 요청해 보세요."
