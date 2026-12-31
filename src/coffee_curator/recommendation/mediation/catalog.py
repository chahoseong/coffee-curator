"""Deterministic catalog filtering, lexical matching, dossier formatting, and URL binding."""

from collections.abc import Sequence

from ...ingestion import documents
from ...ingestion.models import CoffeeProduct
from .models import (
    AssessmentDecision,
    ProductConstraints,
    RetrievedCandidate,
    VerifiedProductLink,
)


def product_id(product: CoffeeProduct) -> str:
    """Canonical stable product identifier matching evaluation datasets."""
    return f"{product.source.product_no}:{product.source.code}"


def _norm(text: str) -> str:
    return " ".join(text.casefold().split())


def _compact(text: str) -> str:
    return "".join(text.casefold().split())


def matches_hard_constraints(
    product: CoffeeProduct, constraints: ProductConstraints
) -> tuple[bool, tuple[str, ...]]:
    """Return (matched, violation_reasons). Unknown/missing attributes NEVER satisfy hard constraints."""
    if constraints.is_empty():
        return True, ()

    violations: list[str] = []

    if constraints.roast_levels:
        allowed = {level.casefold() for level in constraints.roast_levels}
        actual = (
            product.roasting.roast_level.casefold()
            if product.roasting and product.roasting.roast_level
            else None
        )
        if actual is None:
            violations.append("missing_roast_level")
        elif actual not in allowed:
            violations.append(
                f"roast_level={product.roasting.roast_level if product.roasting else None}"
            )

    if constraints.is_decaffeinated is not None:
        if product.is_decaffeinated is None:
            violations.append("missing_decaf_status")
        elif product.is_decaffeinated != constraints.is_decaffeinated:
            violations.append(f"is_decaffeinated={product.is_decaffeinated}")

    if constraints.categories:
        allowed_cats = {cat.casefold() for cat in constraints.categories}
        if product.category.casefold() not in allowed_cats:
            violations.append(f"category={product.category}")

    if constraints.roasteries:
        wanted = [_norm(name) for name in constraints.roasteries if name.strip()]
        r_name = _norm(product.roastery.name)
        r_comp = _norm(product.roastery.company)
        if not any(w in r_name or w in r_comp for w in wanted):
            violations.append(f"roastery={product.roastery.name}")

    sensory = product.sensory
    for field_name, min_val, max_val, actual_val in (
        (
            "acidity",
            constraints.acidity_min,
            constraints.acidity_max,
            sensory.acidity if sensory else None,
        ),
        (
            "body",
            constraints.body_min,
            constraints.body_max,
            sensory.body if sensory else None,
        ),
        (
            "fermentation",
            constraints.fermentation_min,
            constraints.fermentation_max,
            sensory.fermentation if sensory else None,
        ),
    ):
        if min_val is None and max_val is None:
            continue
        if actual_val is None:
            violations.append(f"missing_{field_name}")
            continue
        if min_val is not None and actual_val < min_val:
            violations.append(f"{field_name}={actual_val}<{min_val}")
        if max_val is not None and actual_val > max_val:
            violations.append(f"{field_name}={actual_val}>{max_val}")

    return len(violations) == 0, tuple(violations)


def score_soft_preferences(
    product: CoffeeProduct, prefs: ProductConstraints
) -> tuple[int, tuple[str, ...]]:
    """Score how many soft attribute preferences a product explicitly satisfies."""
    if prefs.is_empty():
        return 0, ()

    matched: list[str] = []
    score = 0

    if prefs.roast_levels and product.roasting and product.roasting.roast_level:
        allowed = {level.casefold() for level in prefs.roast_levels}
        if product.roasting.roast_level.casefold() in allowed:
            score += 3
            matched.append(f"roast={product.roasting.roast_level}")

    if (
        prefs.is_decaffeinated is not None
        and product.is_decaffeinated == prefs.is_decaffeinated
    ):
        score += 3
        matched.append(f"decaf={product.is_decaffeinated}")

    if prefs.categories:
        allowed_cats = {cat.casefold() for cat in prefs.categories}
        if product.category.casefold() in allowed_cats:
            score += 2
            matched.append(f"category={product.category}")

    if prefs.roasteries:
        wanted = [_norm(name) for name in prefs.roasteries if name.strip()]
        r_name = _norm(product.roastery.name)
        r_comp = _norm(product.roastery.company)
        if any(w in r_name or w in r_comp for w in wanted):
            score += 2
            matched.append(f"roastery={product.roastery.name}")

    sensory = product.sensory
    for field_name, min_val, max_val, actual_val in (
        (
            "acidity",
            prefs.acidity_min,
            prefs.acidity_max,
            sensory.acidity if sensory else None,
        ),
        (
            "body",
            prefs.body_min,
            prefs.body_max,
            sensory.body if sensory else None,
        ),
        (
            "fermentation",
            prefs.fermentation_min,
            prefs.fermentation_max,
            sensory.fermentation if sensory else None,
        ),
    ):
        if (min_val is None and max_val is None) or actual_val is None:
            continue
        ok_min = min_val is None or actual_val >= min_val
        ok_max = max_val is None or actual_val <= max_val
        if ok_min and ok_max:
            score += 2
            matched.append(f"{field_name}={actual_val}")

    return score, tuple(matched)


def match_lexical(
    product: CoffeeProduct, keywords: Sequence[str]
) -> tuple[int, tuple[str, ...], tuple[str, ...]]:
    """Match lexical keywords across product metadata and source curation fields."""
    cleaned = [kw.strip() for kw in keywords if kw.strip()]
    if not cleaned:
        return 0, (), ()

    curation = product.curation
    fields: tuple[tuple[str, int, str], ...] = (
        ("name", 4, product.name),
        ("roastery", 2, product.roastery.name),
        (
            "cup_notes",
            3,
            " ".join(product.sensory.cup_notes) if product.sensory else "",
        ),
        ("headline", 3, " ".join(curation.headline) if curation else ""),
        ("description", 2, " ".join(curation.description) if curation else ""),
        ("story", 2, " ".join(curation.story) if curation else ""),
        (
            "components",
            1,
            " ".join(
                c.composition_text or " ".join(c.varieties) for c in product.components
            ),
        ),
    )

    total_score = 0
    matched_keywords: list[str] = []
    matched_fields: list[str] = []

    for keyword in cleaned:
        kw_norm = _norm(keyword)
        kw_compact = _compact(keyword)
        best_weight = 0
        hit_field: str | None = None
        for field_name, weight, text in fields:
            if not text:
                continue
            if (
                kw_norm in _norm(text)
                or (len(kw_compact) >= 2 and kw_compact in _compact(text))
            ) and weight > best_weight:
                best_weight = weight
                hit_field = field_name
        if best_weight > 0 and hit_field is not None:
            total_score += best_weight
            matched_keywords.append(keyword)
            if hit_field not in matched_fields:
                matched_fields.append(hit_field)

    return total_score, tuple(matched_keywords), tuple(matched_fields)


def find_reference_products(
    products: Sequence[CoffeeProduct], names: Sequence[str]
) -> list[CoffeeProduct]:
    """Resolve explicitly named reference products (e.g. '올드네이버') in the catalog."""
    cleaned = [name.strip() for name in names if name.strip()]
    if not cleaned:
        return []

    found: list[CoffeeProduct] = []
    seen: set[str] = set()
    for raw_name in cleaned:
        target_compact = _compact(raw_name)
        if len(target_compact) < 2:
            continue
        for product in products:
            pid = product_id(product)
            if pid in seen:
                continue
            prod_compact = _compact(product.name)
            roastery_name_compact = _compact(f"{product.roastery.name} {product.name}")
            if (
                target_compact in prod_compact
                or prod_compact in target_compact
                or target_compact in roastery_name_compact
            ):
                seen.add(pid)
                found.append(product)
    return found


def format_product_dossier(
    product: CoffeeProduct,
    *,
    role: str,
    matched_paths: Sequence[str] = (),
    selection_rationale: str = "",
) -> str:
    """Render full, untruncated product attributes and source curation for Stage 4 mediation."""
    doc = documents.build(product)
    pid = product_id(product)
    header_parts = [f"product_id: {pid}", f"후보 역할: {role}"]
    if matched_paths:
        header_parts.append(f"검색 경로: {', '.join(matched_paths)}")
    if selection_rationale:
        header_parts.append(f"선정 경위: {selection_rationale}")
    header = " | ".join(header_parts)
    return f"### [{pid}] {product.name}\n{header}\n\n{doc.text}"


def format_candidate_dossier(candidate: RetrievedCandidate) -> str:
    """Render a RetrievedCandidate's full product and source curation dossier."""
    return format_product_dossier(
        candidate.product,
        role=candidate.role,
        matched_paths=candidate.matched_paths,
        selection_rationale=candidate.selection_rationale,
    )


_DECISION_SECTION_LABEL: dict[AssessmentDecision, str] = {
    "recommended": "추천 상품",
    "alternative": "대안 상품",
    "comparison_reference": "비교 참고 상품",
    "excluded": "제외 상품",
}


def format_answer_with_sources(
    answer_body: str, links: Sequence[VerifiedProductLink]
) -> str:
    """Deterministically attach verified product page URLs strictly matching structured output."""
    body = answer_body.strip()
    if not links:
        return body

    lines: list[str] = [body, "", "---", "### 상품 페이지"]
    decisions_present = {link.decision for link in links}
    show_role_tag = len(decisions_present) > 1 or decisions_present != {"recommended"}
    for link in links:
        if show_role_tag:
            role_label = _DECISION_SECTION_LABEL.get(link.decision, link.decision)
            lines.append(
                f"- [{role_label}] {link.name} ({link.roastery}): {link.page_url}"
            )
        else:
            lines.append(f"- {link.name} ({link.roastery}): {link.page_url}")
    return "\n".join(lines)
