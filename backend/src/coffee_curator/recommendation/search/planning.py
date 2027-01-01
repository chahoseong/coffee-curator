import re
from dataclasses import dataclass

from ...catalog.repository import Bean, Catalog, compact
from ...understanding.intent import Goal, Intent


@dataclass(frozen=True)
class Query:
    goal: Goal
    text: str
    keywords: tuple[str, ...]


@dataclass(frozen=True)
class SearchRequest:
    original: str
    intent: Intent
    reference: Bean | None
    queries: tuple[Query, ...]
    clarification: str = ""

    @property
    def requested_reference_id(self) -> str | None:
        if self.reference and not self.intent.exclude_reference:
            return self.reference.id
        return None


def resolve(name: str, catalog: Catalog) -> Bean | None:
    target = compact(name)
    if len(target) < 2:
        return None
    matches: dict[int, list[Bean]] = {}
    for b in catalog.values():
        aliases = {
            compact(s)
            for s in (
                b.product.name,
                b.english,
                b.sale_name,
                b.product.roastery.name + b.product.name,
            )
        }
        aliases.discard("")
        if target in aliases:
            matches.setdefault(1, []).append(b)
        elif any(target in v or (len(v) > 2 and v in target) for v in aliases):
            matches.setdefault(2, []).append(b)
    best = matches[min(matches)] if matches else []
    return best[0] if len(best) == 1 else None


def _names(bean: Bean) -> tuple[str, ...]:
    return tuple(
        compact(n) for n in (bean.product.name, bean.english, bean.sale_name) if n
    )


def mentions(original: str, catalog: Catalog) -> list[Bean]:
    """Names in the actual request only, including unavailable products."""
    text = compact(original)
    return [
        b
        for b in catalog.values()
        if any(len(name) >= 3 and name in text for name in _names(b))
    ]


def _recover_inclusion(original: str, bean: Bean) -> bool:
    # A false flag without a parsed reference can be an unrelated default.
    # Require an inclusion cue attached to the recovered name.
    text = compact(original)
    cue = r"(?:(?:도|까지|을|를)?(?:포함|넣)|도(?:함께|같이|추천))"
    return any(re.search(re.escape(name) + cue, text) for name in _names(bean) if name)


def plan(original: str, intent: Intent, catalog: Catalog) -> SearchRequest:
    # A model may supply false as a default. Unknown caffeine content is not
    # equivalent to regular coffee. Do not create a filter without user evidence.
    conditions = intent.conditions
    if conditions.decaf is not None and not re.search(
        r"카페인|디카프|디카페|디캡|일반원두|decaf|caffein", compact(original)
    ):
        conditions = conditions.model_copy(update={"decaf": None})
        intent = intent.model_copy(update={"conditions": conditions})
    ref = resolve(intent.reference, catalog)
    # Comparison words help recover a missing name. They do not override the
    # inclusion policy of a reference already identified by the interpreter.
    if not ref and re.search(
        r"보다|대신|비슷|다른|말고|같은|마셨|먹었|마시던|더\s|포함|제외|빼고", original
    ):
        named = mentions(original, catalog)
        if len(named) == 1:
            ref = named[0]
            intent = intent.model_copy(
                update={
                    "reference": ref.product.name,
                    "exclude_reference": intent.exclude_reference
                    or not _recover_inclusion(original, ref),
                }
            )
    question = intent.question
    if not any(
        (
            ref,
            intent.goals,
            intent.avoid,
            intent.context,
            conditions.model_dump(exclude_defaults=True),
            question,
        )
    ):
        question = "좋아하는 맛이나 평소 마시는 방법을 한 가지만 알려주세요."
    if intent.unsupported:
        question = f"이 자료로는 ‘{intent.unsupported}’ 조건을 확인할 수 없어요. 이 조건을 빼도 괜찮다면 요청을 수정해 주세요."
    if (
        not ref
        and intent.reference
        and not any(
            g.keywords or g.experience or g.acidity or g.body for g in intent.goals
        )
    ):
        question = "기준 원두를 하나로 확인하기 어려워요. 로스터리와 상품명 또는 기억에 남은 맛을 적어 주세요."
    if intent.conditions.per_grams and not intent.conditions.max_price:
        question = "단가를 비교하려면 기준 용량과 최대 금액을 함께 적어 주세요."
    queries = []
    for goal in intent.goals or [Goal()]:
        words = list(goal.keywords)
        if (
            ref
            and ref.product.sensory
            and not any(
                (
                    words,
                    intent.avoid,
                    goal.body,
                    goal.acidity,
                    goal.fermentation,
                    goal.roast,
                )
            )
        ):
            words.extend(ref.product.sensory.cup_notes)
        avoid = {compact(a) for a in intent.avoid}
        keywords = tuple(
            dict.fromkeys(w for w in words if compact(w) and compact(w) not in avoid)
        )
        parts = [goal.experience, *keywords]
        for field, label in (
            (goal.body, "바디감"),
            (goal.acidity, "산미"),
            (goal.fermentation, "발효도"),
        ):
            if field:
                parts.append(("낮은 " if field.startswith("low") else "높은 ") + label)
        text = " ".join(filter(None, parts)) if (goal.experience or keywords) else ""
        queries.append(Query(goal, re.sub(r"\s+", " ", text), keywords))
    return SearchRequest(original, intent, ref, tuple(queries), question)
