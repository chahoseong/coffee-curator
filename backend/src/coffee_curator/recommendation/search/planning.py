"""Compile structured claims. Only the interpreter reads the request for intent."""

import re
from dataclasses import asdict, dataclass, field
from typing import Literal

from ...catalog.repository import Bean, Catalog, compact
from ...understanding.fields import Conditions, Reference, Signals
from ...understanding.models import (
    ClaimAspect,
    EpistemicType,
    RequestUnderstanding,
    UnderstandingClaim,
)

type Source = Literal["direct", "hypothesis", "avoidance"]


@dataclass
class ClaimUsage:
    """How a claim reached the plan, including partial or unusable inputs."""

    claim_id: int
    unit: int | None
    aspect: ClaimAspect
    epistemic_type: EpistemicType
    uses: list[str] = field(default_factory=list)
    issues: dict[str, str] = field(default_factory=dict)
    fallback: str = ""


@dataclass(frozen=True)
class Query:
    claim_id: int
    unit: int | None
    source: Source
    signals: Signals
    conditions: Conditions
    text: str
    keywords: tuple[str, ...]

    def describe(self) -> dict[str, object]:
        return {
            **asdict(self),
            "signals": self.signals.model_dump(exclude_defaults=True),
            "conditions": self.conditions.model_dump(exclude_defaults=True),
        }


@dataclass(frozen=True)
class SearchRequest:
    understanding: RequestUnderstanding
    conditions: Conditions
    required_claims: tuple[int, ...]
    target: Reference | None
    reference: Bean | None
    queries: tuple[Query, ...]
    clarification: str = ""
    claim_usage: tuple[ClaimUsage, ...] = ()

    @property
    def requested_reference_id(self) -> str | None:
        if self.reference and self.target and self.target.policy == "include":
            return self.reference.id
        return None

    def describe(self) -> dict[str, object]:
        return {
            "conditions": self.conditions.model_dump(exclude_defaults=True),
            "required_claims": list(self.required_claims),
            "target": self.target.model_dump() if self.target else None,
            "resolved_reference": self.reference.id if self.reference else None,
            "queries": [q.describe() for q in self.queries],
            "claim_usage": [asdict(usage) for usage in self.claim_usage],
            "clarification": self.clarification,
        }


def resolve(name: str, catalog: Catalog) -> Bean | None:
    bean, _ = _resolve(name, catalog)
    return bean


def _resolve(
    name: str, catalog: Catalog, roasters: tuple[str, ...] = ()
) -> tuple[Bean | None, str]:
    target = compact(name)
    if len(target) < 2:
        return None, "reference_name_too_short"
    matches = []
    for b in catalog.values():
        sellers = b.roaster_aliases
        if any(compact(roaster) not in sellers for roaster in roasters):
            continue
        # A catalogue number may prefix the title. Keep the entire product name.
        title = re.sub(r"^#\d+\s+", "", b.product.name)
        names = {compact(s) for s in (b.product.name, title, b.english, b.sale_name)}
        names.discard("")
        if target in names or any(
            target == seller + product for seller in sellers for product in names
        ):
            matches.append(b)
    if not matches:
        return None, "reference_not_found"
    if len(matches) > 1:
        return None, "ambiguous_reference"
    return matches[0], ""


def _usable_conditions(c: Conditions, usage: ClaimUsage) -> Conditions:
    # Conditions in one claim are a conjunction. Never match just part of it.
    issues = {}
    if c.per_grams and not c.max_price:
        issues["conditions.per_grams"] = "missing_max_price"
    for key in ("country", "process", "variety", "roaster"):
        value = getattr(c, key)
        if value and not compact(value):
            issues[f"conditions.{key}"] = "empty_match_value"
    if any(not compact(level) for level in c.roast):
        issues["conditions.roast"] = "empty_match_value"
    usage.issues.update(issues)
    return Conditions() if issues else c


def _add_required(
    claim: UnderstandingClaim, usage: ClaimUsage, values: dict[str, object]
) -> str:
    """Merge one required conjunction or return the reason to withhold search."""
    fields = _usable_conditions(claim.conditions, usage).model_dump(
        exclude_defaults=True
    )
    if not fields:
        if claim.conditions == Conditions():
            usage.issues["conditions"] = "missing_required_conditions"
        if claim.conditions.per_grams and not claim.conditions.max_price:
            return "단가 기준 용량과 최대 금액을 함께 알려주세요."
        return f"필수 조건을 상품 정보와 대조하기 어려워요. {claim.statement}"

    conflicts = {k for k in fields if k in values and fields[k] != values[k]}
    # Even equal amounts have different meanings per bag and per unit weight.
    if (
        "max_price" in fields
        and "max_price" in values
        and (fields.get("per_grams") != values.get("per_grams"))
    ):
        conflicts.add("per_grams")
    if conflicts:
        for key in sorted(conflicts):
            usage.issues[f"conditions.{key}"] = "conflicting_required_conditions"
        return "하나의 검색에 적용할 필수 조건이 서로 달라요. 조건을 구분해 주세요."
    values.update(fields)
    usage.uses.append("required")
    return ""


def _search_signals(
    signals: Signals, ref: Bean | None, usage: ClaimUsage
) -> tuple[Signals, list[str]]:
    """Resolve only the comparisons for which the catalog supplies a baseline."""
    sensory = ref.product.sensory if ref else None
    changes: dict[str, object] = {}
    words = [w for w in signals.keywords if compact(w)]
    if len(words) != len(signals.keywords):
        usage.issues["signals.keywords"] = "empty_match_value"
        changes["keywords"] = words.copy()
    if signals.experience and not compact(signals.experience):
        usage.issues["signals.experience"] = "empty_match_value"
        changes["experience"] = ""
    for axis in ("acidity", "body"):
        if getattr(signals, axis) in ("lower", "higher") and not getattr(
            sensory, axis, None
        ):
            usage.issues[f"signals.{axis}"] = (
                "missing_reference_value" if ref else "no_resolved_reference"
            )
            changes[axis] = ""
    if signals.like_reference:
        notes = [w for w in sensory.cup_notes if compact(w)] if sensory else []
        if not notes:
            usage.issues["signals.like_reference"] = (
                "missing_cup_notes" if ref else "no_resolved_reference"
            )
            changes["like_reference"] = False
        words.extend(notes)
    return signals.model_copy(update=changes), words


def _query(
    claim: UnderstandingClaim, ref: Bean | None, usage: ClaimUsage
) -> Query | None:
    source: Source
    if claim.aspect == "avoidance":
        source = "avoidance"
    elif claim.aspect in ("domain_interpretation", "means"):
        source = "hypothesis"
    else:
        source = "direct"

    # Required conditions already determine eligibility. Reference attributes
    # describe the comparison product, not a preference for matching products.
    if claim.aspect in ("required", "reference"):
        fields = Conditions()
        if claim.aspect == "reference" and claim.conditions != Conditions():
            usage.issues["conditions"] = "reference_attributes_only"
    else:
        fields = _usable_conditions(claim.conditions, usage)
    signals, words = _search_signals(claim.signals, ref, usage)
    text = ""
    # Keep the whole phrase as a literal match. Never split, negate or embed it.
    if source == "avoidance" and not signals.keywords and signals.experience:
        words.insert(0, signals.experience)
        usage.fallback = "experience_as_keyword"
        usage.issues.setdefault("signals.keywords", "missing_avoidance_keywords")
    keywords = tuple(dict.fromkeys(words))
    if source != "avoidance":
        text = " ".join(filter(None, [signals.experience, *keywords]))
        if (
            claim.aspect
            in ("preference", "drinking_context", "goal", "domain_interpretation")
            and claim.conditions == Conditions()
            and claim.signals == Signals()
            and compact(claim.statement)
        ):
            text = claim.statement
            usage.fallback = "statement_as_text"

    if not (
        text
        or keywords
        or signals.acidity
        or signals.body
        or signals.fermentation
        or fields != Conditions()
    ):
        if claim.aspect not in ("required", "reference") and not usage.issues:
            usage.issues["signals"] = "no_search_input"
        return None
    usage.uses.append(source)
    return Query(claim.id, claim.unit, source, signals, fields, text, keywords)


def _expected_type(aspect: ClaimAspect) -> EpistemicType | None:
    if aspect in ("domain_interpretation", "conflict"):
        return "inferred"
    if aspect == "missing_info":
        return "uncertain"
    if aspect == "constraint":  # archived evaluation only
        return None
    return "explicit"


def plan(understanding: RequestUnderstanding, catalog: Catalog) -> SearchRequest:
    values: dict[str, object] = {}
    required = []
    targets: list[Reference] = []
    questions = []
    usages = []
    searchable = []
    for claim in understanding.claims:
        usage = ClaimUsage(claim.id, claim.unit, claim.aspect, claim.epistemic_type)
        usages.append(usage)
        if claim.question:
            questions.append(claim.question)
            usage.uses.append("clarification")
        if claim.reference and claim.aspect != "reference":
            usage.issues["reference"] = "misplaced_reference"
        if claim.epistemic_type != _expected_type(claim.aspect):
            usage.issues["aspect"] = "unsupported_role"
            continue
        if claim.aspect in (
            "experience",
            "permission",
            "inquiry",
            "missing_info",
            "conflict",
        ):
            if not claim.question:
                usage.uses.append("mediation_only")
            continue
        if claim.aspect == "unsupported":
            if not claim.question:
                usage.uses.append("clarification")
            questions.append(
                f"이 자료로 확인할 수 없는 조건이 있어요. {claim.statement}"
            )
            continue
        searchable.append((claim, usage))
        if claim.aspect == "reference":
            if not claim.reference:
                usage.issues["reference"] = "missing_reference"
            elif claim.reference not in targets:
                targets.append(claim.reference)
        elif claim.aspect == "required":
            required.append(claim.id)
            if question := _add_required(claim, usage, values):
                questions.append(question)
                if not claim.question:
                    usage.uses.append("clarification")

    conditions = Conditions.model_validate(values)
    if len(targets) > 1:
        questions.append("비교할 기준 원두를 한 가지로 지정해 주세요.")
    target = targets[0] if len(targets) == 1 else None
    roasters = tuple(
        claim.conditions.roaster
        for claim, _ in searchable
        if claim.aspect == "reference" and claim.reference and claim.conditions.roaster
    )
    ref, issue = (
        _resolve(target.name, catalog, roasters)
        if target
        else (None, "multiple_references")
    )
    queries = []
    for claim, usage in searchable:
        if claim.aspect == "reference" and claim.reference:
            if ref:
                usage.uses.append("reference")
            else:
                usage.issues["reference"] = issue
        if query := _query(claim, ref, usage):
            queries.append(query)
    if target and not ref and (target.policy != "neutral" or not queries):
        questions.append(
            "기준 원두를 하나로 확인하기 어려워요. 로스터리와 상품명을 적어 주세요."
        )
    if not understanding.claims:
        questions.append("좋아하는 맛이나 평소 마시는 방법을 한 가지 알려주세요.")
    return SearchRequest(
        understanding,
        conditions,
        tuple(required),
        target,
        ref,
        tuple(queries),
        " ".join(dict.fromkeys(questions)),
        tuple(usages),
    )
