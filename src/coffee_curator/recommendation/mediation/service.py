"""Core 4-stage Curatorial Mediation RAG orchestration and deterministic JSON parsers."""

import json
import logging
import re
import time
from typing import Any, cast

from ...knowledge import KnowledgeRepository
from ...understanding.models import RequestUnderstanding, TokenUsage
from ...understanding.ports import RequestUnderstandingModel
from ...understanding.service import understand_request
from .catalog import format_answer_with_sources, product_id
from .models import (
    VALID_ASSESSMENT_DECISIONS,
    VALID_CATEGORIES,
    VALID_MEDIATION_STRATEGIES,
    VALID_ROAST_LEVELS,
    VALID_TRACK_ROLES,
    AssessmentDecision,
    CandidateAssessment,
    CuratorialMediation,
    MediationError,
    MediationResult,
    MediationStrategy,
    ProductConstraints,
    RetrievalOutcome,
    RetrievalPlan,
    RetrievedCandidate,
    SearchTrack,
    TrackRole,
    VerifiedProductLink,
)
from .ports import (
    CuratorialMediator,
    HybridBeanRetriever,
    MediationChatModel,
    RequestUnderstander,
    RetrievalPlanner,
)
from .prompts import build_mediator_prompts, build_planner_prompts

DEFAULT_TOP_K = 8
logger = logging.getLogger(__name__)

_FENCE_PATTERN = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)
_ROAST_CANONICAL = {level.casefold(): level for level in VALID_ROAST_LEVELS}
_CATEGORY_CANONICAL = {cat.casefold(): cat for cat in VALID_CATEGORIES}


def _strip_code_fence(content: str) -> str:
    stripped = content.strip()
    matched = _FENCE_PATTERN.match(stripped)
    if matched:
        return matched.group(1).strip()
    return stripped


def _load_json_dict(raw_content: str, *, stage: str) -> dict[str, Any]:
    cleaned = _strip_code_fence(raw_content)
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise MediationError(
            stage,
            "invalid_json",
            kind="external_dependency",
            detail=f"line={exc.lineno}, col={exc.colno}",
        ) from exc
    if not isinstance(payload, dict):
        raise MediationError(stage, "invalid_json_root", kind="external_dependency")
    return payload


def _parse_str_tuple(raw: Any, *, stage: str, field_name: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise MediationError(
            stage,
            f"invalid_{field_name}",
            kind="external_dependency",
            detail=field_name,
        )
    items: list[str] = []
    seen: set[str] = set()
    for entry in raw:
        if not isinstance(entry, str):
            raise MediationError(
                stage,
                f"invalid_{field_name}",
                kind="external_dependency",
                detail=field_name,
            )
        cleaned = " ".join(entry.split())
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            items.append(cleaned)
    return tuple(items)


def _parse_optional_score(raw: Any, *, stage: str, field_name: str) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise MediationError(
            stage,
            f"invalid_{field_name}",
            kind="external_dependency",
            detail=f"{field_name}={raw!r}",
        )
    if not (1 <= raw <= 5):
        raise MediationError(
            stage,
            f"out_of_range_{field_name}",
            kind="external_dependency",
            detail=f"{field_name}={raw}",
        )
    return raw


def _parse_constraints(raw: Any, *, stage: str, field_name: str) -> ProductConstraints:
    if raw is None:
        return ProductConstraints()
    if not isinstance(raw, dict):
        raise MediationError(
            stage,
            f"invalid_{field_name}",
            kind="external_dependency",
            detail=field_name,
        )

    raw_roasts = _parse_str_tuple(
        raw.get("roast_levels"), stage=stage, field_name=f"{field_name}.roast_levels"
    )
    roast_levels: list[str] = []
    for level in raw_roasts:
        canonical = _ROAST_CANONICAL.get(level.casefold())
        if canonical is None:
            logger.warning(
                "mediation_unknown_roast_level_ignored",
                extra={"context": {"stage": stage, "value": level}},
            )
            continue
        if canonical not in roast_levels:
            roast_levels.append(canonical)

    raw_decaf = raw.get("is_decaffeinated")
    is_decaffeinated: bool | None = None
    if raw_decaf is not None:
        if not isinstance(raw_decaf, bool):
            raise MediationError(
                stage,
                "invalid_is_decaffeinated",
                kind="external_dependency",
                detail=f"{field_name}.is_decaffeinated={raw_decaf!r}",
            )
        is_decaffeinated = raw_decaf

    raw_cats = _parse_str_tuple(
        raw.get("categories"), stage=stage, field_name=f"{field_name}.categories"
    )
    categories: list[str] = []
    for cat in raw_cats:
        canonical_cat = _CATEGORY_CANONICAL.get(cat.casefold())
        if canonical_cat is None:
            logger.warning(
                "mediation_unknown_category_ignored",
                extra={"context": {"stage": stage, "value": cat}},
            )
            continue
        if canonical_cat not in categories:
            categories.append(canonical_cat)

    roasteries = _parse_str_tuple(
        raw.get("roasteries"), stage=stage, field_name=f"{field_name}.roasteries"
    )

    return ProductConstraints(
        roast_levels=tuple(roast_levels),
        is_decaffeinated=is_decaffeinated,
        categories=tuple(categories),
        acidity_min=_parse_optional_score(
            raw.get("acidity_min"), stage=stage, field_name=f"{field_name}.acidity_min"
        ),
        acidity_max=_parse_optional_score(
            raw.get("acidity_max"), stage=stage, field_name=f"{field_name}.acidity_max"
        ),
        body_min=_parse_optional_score(
            raw.get("body_min"), stage=stage, field_name=f"{field_name}.body_min"
        ),
        body_max=_parse_optional_score(
            raw.get("body_max"), stage=stage, field_name=f"{field_name}.body_max"
        ),
        fermentation_min=_parse_optional_score(
            raw.get("fermentation_min"),
            stage=stage,
            field_name=f"{field_name}.fermentation_min",
        ),
        fermentation_max=_parse_optional_score(
            raw.get("fermentation_max"),
            stage=stage,
            field_name=f"{field_name}.fermentation_max",
        ),
        roasteries=roasteries,
    )


def parse_retrieval_plan_json(
    raw_content: str,
    *,
    model_name: str,
    knowledge: KnowledgeRepository,
    usage: TokenUsage | None = None,
) -> RetrievalPlan:
    """Parse and validate Stage 2 retrieval plan JSON."""
    stage = "plan_parse"
    payload = _load_json_dict(raw_content, stage=stage)

    raw_strategy = payload.get("mediation_strategy")
    if (
        not isinstance(raw_strategy, str)
        or raw_strategy.strip() not in VALID_MEDIATION_STRATEGIES
    ):
        raise MediationError(
            stage,
            "invalid_mediation_strategy",
            kind="external_dependency",
            detail=f"value={raw_strategy!r}",
        )
    strategy = cast(MediationStrategy, raw_strategy.strip())

    raw_reason = payload.get("strategy_reason")
    strategy_reason = (
        " ".join(raw_reason.split()) if isinstance(raw_reason, str) else ""
    )

    hard_constraints = _parse_constraints(
        payload.get("hard_constraints"), stage=stage, field_name="hard_constraints"
    )

    raw_tracks = payload.get("tracks")
    if not isinstance(raw_tracks, list):
        raise MediationError(
            stage, "missing_or_invalid_tracks", kind="external_dependency"
        )

    tracks: list[SearchTrack] = []
    if strategy != "clarify_only":
        for index, raw_track in enumerate(raw_tracks, start=1):
            if not isinstance(raw_track, dict):
                raise MediationError(
                    stage,
                    "invalid_track_entry",
                    kind="external_dependency",
                    detail=f"index={index}",
                )
            raw_role = raw_track.get("role")
            if (
                not isinstance(raw_role, str)
                or raw_role.strip() not in VALID_TRACK_ROLES
            ):
                raise MediationError(
                    stage,
                    "invalid_track_role",
                    kind="external_dependency",
                    detail=f"index={index}, value={raw_role!r}",
                )
            role = cast(TrackRole, raw_role.strip())

            raw_query = raw_track.get("semantic_query")
            semantic_query = (
                " ".join(raw_query.split()) if isinstance(raw_query, str) else ""
            )
            soft_prefs = _parse_constraints(
                raw_track.get("soft_preferences"),
                stage=stage,
                field_name=f"tracks[{index}].soft_preferences",
            )
            lexical_keywords = _parse_str_tuple(
                raw_track.get("lexical_keywords"),
                stage=stage,
                field_name=f"tracks[{index}].lexical_keywords",
            )
            raw_rationale = raw_track.get("rationale")
            rationale = (
                " ".join(raw_rationale.split())
                if isinstance(raw_rationale, str)
                else ""
            )
            if (
                not semantic_query
                and soft_prefs.is_empty()
                and not lexical_keywords
                and hard_constraints.is_empty()
            ):
                raise MediationError(
                    stage,
                    "empty_search_track",
                    kind="external_dependency",
                    detail=f"index={index}",
                )
            tracks.append(
                SearchTrack(
                    role=role,
                    semantic_query=semantic_query,
                    soft_preferences=soft_prefs,
                    lexical_keywords=lexical_keywords,
                    rationale=rationale,
                )
            )
        if not tracks:
            raise MediationError(
                stage,
                "missing_tracks_for_recommendation",
                kind="external_dependency",
                detail=f"strategy={strategy}",
            )

    avoid_notes = _parse_str_tuple(
        payload.get("avoid_notes"), stage=stage, field_name="avoid_notes"
    )
    reference_names = _parse_str_tuple(
        payload.get("reference_product_names"),
        stage=stage,
        field_name="reference_product_names",
    )
    raw_k_ids = _parse_str_tuple(
        payload.get("requested_knowledge_ids"),
        stage=stage,
        field_name="requested_knowledge_ids",
    )
    requested_knowledge_ids = tuple(unit.id for unit in knowledge.select(raw_k_ids))
    unknown_k_ids = knowledge.missing_ids(raw_k_ids)
    if unknown_k_ids:
        logger.warning(
            "mediation_plan_unknown_knowledge_ids",
            extra={"context": {"unknown_knowledge_ids": list(unknown_k_ids)}},
        )

    return RetrievalPlan(
        mediation_strategy=strategy,
        hard_constraints=hard_constraints,
        tracks=tuple(tracks),
        avoid_notes=avoid_notes,
        reference_product_names=reference_names,
        requested_knowledge_ids=requested_knowledge_ids,
        strategy_reason=strategy_reason,
        model_name=model_name,
        usage=usage,
    )


def _validate_selected_ids(
    raw_ids: tuple[str, ...],
    *,
    allowed_ids: set[str],
    stage: str,
    field_name: str,
) -> tuple[str, ...]:
    invalid = [pid for pid in raw_ids if pid not in allowed_ids]
    if invalid:
        raise MediationError(
            stage,
            f"unknown_{field_name}",
            kind="external_dependency",
            detail=", ".join(invalid),
        )
    return raw_ids


def parse_mediation_json(
    raw_content: str,
    *,
    candidates: tuple[RetrievedCandidate, ...],
    knowledge: KnowledgeRepository,
    model_name: str,
    usage: TokenUsage | None = None,
) -> CuratorialMediation:
    """Parse Stage 4 mediation JSON, validate IDs, and deterministically bind verified URLs."""
    stage = "mediate_parse"
    payload = _load_json_dict(raw_content, stage=stage)

    candidate_by_id = {product_id(c.product): c for c in candidates}
    allowed_ids = set(candidate_by_id)

    raw_assessments = payload.get("assessments")
    if not isinstance(raw_assessments, list):
        raise MediationError(
            stage, "missing_or_invalid_assessments", kind="external_dependency"
        )

    assessments: list[CandidateAssessment] = []
    seen_assessment_ids: set[str] = set()
    for index, raw_entry in enumerate(raw_assessments, start=1):
        if not isinstance(raw_entry, dict):
            raise MediationError(
                stage,
                "invalid_assessment_entry",
                kind="external_dependency",
                detail=f"index={index}",
            )
        raw_pid = raw_entry.get("product_id")
        if not isinstance(raw_pid, str) or raw_pid.strip() not in allowed_ids:
            raise MediationError(
                stage,
                "unknown_assessment_product_id",
                kind="external_dependency",
                detail=f"index={index}, value={raw_pid!r}",
            )
        pid = raw_pid.strip()
        if pid in seen_assessment_ids:
            continue
        seen_assessment_ids.add(pid)

        raw_curation = raw_entry.get("curation_understanding")
        if not isinstance(raw_curation, str) or not raw_curation.strip():
            raise MediationError(
                stage,
                "empty_curation_understanding",
                kind="external_dependency",
                detail=f"product_id={pid}",
            )
        raw_decision = raw_entry.get("decision")
        if (
            not isinstance(raw_decision, str)
            or raw_decision.strip() not in VALID_ASSESSMENT_DECISIONS
        ):
            raise MediationError(
                stage,
                "invalid_assessment_decision",
                kind="external_dependency",
                detail=f"product_id={pid}, value={raw_decision!r}",
            )
        decision = cast(AssessmentDecision, raw_decision.strip())

        raw_priority = raw_entry.get("priority")
        priority: int | None = None
        if raw_priority is not None:
            if (
                isinstance(raw_priority, bool)
                or not isinstance(raw_priority, int)
                or raw_priority < 1
            ):
                raise MediationError(
                    stage,
                    "invalid_assessment_priority",
                    kind="external_dependency",
                    detail=f"product_id={pid}, value={raw_priority!r}",
                )
            priority = raw_priority

        raw_dec_reason = raw_entry.get("decision_reason")
        if not isinstance(raw_dec_reason, str) or not raw_dec_reason.strip():
            raise MediationError(
                stage,
                "empty_decision_reason",
                kind="external_dependency",
                detail=f"product_id={pid}",
            )

        assessments.append(
            CandidateAssessment(
                product_id=pid,
                curation_understanding=" ".join(raw_curation.split()),
                fit_points=_parse_str_tuple(
                    raw_entry.get("fit_points"),
                    stage=stage,
                    field_name=f"assessments[{pid}].fit_points",
                ),
                mismatches_or_gaps=_parse_str_tuple(
                    raw_entry.get("mismatches_or_gaps"),
                    stage=stage,
                    field_name=f"assessments[{pid}].mismatches_or_gaps",
                ),
                decision=decision,
                priority=priority,
                decision_reason=" ".join(raw_dec_reason.split()),
            )
        )

    recommended_ids = _validate_selected_ids(
        _parse_str_tuple(
            payload.get("recommended_product_ids"),
            stage=stage,
            field_name="recommended_product_ids",
        ),
        allowed_ids=allowed_ids,
        stage=stage,
        field_name="recommended_product_id",
    )
    alternative_ids = _validate_selected_ids(
        _parse_str_tuple(
            payload.get("alternative_product_ids"),
            stage=stage,
            field_name="alternative_product_ids",
        ),
        allowed_ids=allowed_ids,
        stage=stage,
        field_name="alternative_product_id",
    )
    comparison_ids = _validate_selected_ids(
        _parse_str_tuple(
            payload.get("comparison_product_ids"),
            stage=stage,
            field_name="comparison_product_ids",
        ),
        allowed_ids=allowed_ids,
        stage=stage,
        field_name="comparison_product_id",
    )

    # Deduplicate across role lists preserving priority: recommended > alternative > comparison
    rec_set = set(recommended_ids)
    alternative_ids = tuple(pid for pid in alternative_ids if pid not in rec_set)
    alt_set = set(alternative_ids)
    comparison_ids = tuple(
        pid for pid in comparison_ids if pid not in rec_set and pid not in alt_set
    )

    raw_answer_body = payload.get("answer_body")
    if not isinstance(raw_answer_body, str) or not raw_answer_body.strip():
        raise MediationError(stage, "empty_answer_body", kind="external_dependency")
    answer_body = raw_answer_body.strip()

    raw_used_k = _parse_str_tuple(
        payload.get("used_knowledge_ids"), stage=stage, field_name="used_knowledge_ids"
    )
    used_knowledge_ids = tuple(unit.id for unit in knowledge.select(raw_used_k))
    unknown_knowledge_ids = knowledge.missing_ids(raw_used_k)
    if unknown_knowledge_ids:
        logger.warning(
            "mediation_unknown_knowledge_ids",
            extra={"context": {"unknown_knowledge_ids": list(unknown_knowledge_ids)}},
        )

    raw_conflict = payload.get("constraint_conflict_note")
    constraint_conflict_note = (
        " ".join(raw_conflict.split())
        if isinstance(raw_conflict, str) and raw_conflict.strip()
        else None
    )
    raw_missing = payload.get("missing_information_guidance")
    missing_information_guidance = (
        " ".join(raw_missing.split())
        if isinstance(raw_missing, str) and raw_missing.strip()
        else None
    )

    # Deterministically bind verified product URLs from validated CoffeeProducts
    verified_links: list[VerifiedProductLink] = []
    role_groups: tuple[tuple[AssessmentDecision, tuple[str, ...]], ...] = (
        ("recommended", recommended_ids),
        ("alternative", alternative_ids),
        ("comparison_reference", comparison_ids),
    )
    for role_decision, id_tuple in role_groups:
        for pid in id_tuple:
            prod = candidate_by_id[pid].product
            verified_links.append(
                VerifiedProductLink(
                    product_id=pid,
                    name=prod.name,
                    roastery=prod.roastery.name,
                    decision=role_decision,
                    page_url=prod.source.page_url,
                )
            )

    final_answer = format_answer_with_sources(answer_body, verified_links)

    return CuratorialMediation(
        assessments=tuple(assessments),
        recommended_product_ids=recommended_ids,
        alternative_product_ids=alternative_ids,
        comparison_product_ids=comparison_ids,
        used_knowledge_ids=used_knowledge_ids,
        unknown_knowledge_ids=unknown_knowledge_ids,
        constraint_conflict_note=constraint_conflict_note,
        missing_information_guidance=missing_information_guidance,
        answer_body=answer_body,
        verified_links=tuple(verified_links),
        answer=final_answer,
        model_name=model_name,
        usage=usage,
    )


def _sum_usage(*usages: TokenUsage | None) -> TokenUsage:
    prompts = [u.prompt_tokens for u in usages if u and u.prompt_tokens is not None]
    completions = [
        u.completion_tokens for u in usages if u and u.completion_tokens is not None
    ]
    totals = [u.total_tokens for u in usages if u and u.total_tokens is not None]
    return TokenUsage(
        prompt_tokens=sum(prompts) if prompts else None,
        completion_tokens=sum(completions) if completions else None,
        total_tokens=sum(totals) if totals else None,
    )


class DomainRequestUnderstander:
    """Default Stage 1 adapter reusing coffee_curator.understanding.service."""

    def __init__(
        self,
        model: RequestUnderstandingModel,
        knowledge: KnowledgeRepository,
    ) -> None:
        self._model = model
        self._knowledge = knowledge

    @property
    def model_name(self) -> str:
        return self._model.model_name

    def understand(self, query: str) -> RequestUnderstanding:
        return understand_request(query, self._model, self._knowledge)


class LLMRetrievalPlanner:
    """Default Stage 2 planner converting RequestUnderstanding into a RetrievalPlan."""

    def __init__(self, model: MediationChatModel) -> None:
        self._model = model

    @property
    def model_name(self) -> str:
        return self._model.model_name

    def plan(
        self,
        query: str,
        understanding: RequestUnderstanding,
        knowledge: KnowledgeRepository,
    ) -> RetrievalPlan:
        system_prompt, user_prompt = build_planner_prompts(
            query, understanding, knowledge
        )
        response = self._model.complete_json(system_prompt, user_prompt)
        return parse_retrieval_plan_json(
            response.content,
            model_name=self._model.model_name,
            knowledge=knowledge,
            usage=response.usage,
        )


class LLMCuratorialMediator:
    """Default Stage 4 mediator interpreting candidate curations with full domain knowledge."""

    def __init__(self, model: MediationChatModel) -> None:
        self._model = model

    @property
    def model_name(self) -> str:
        return self._model.model_name

    def mediate(
        self,
        query: str,
        understanding: RequestUnderstanding,
        plan: RetrievalPlan,
        retrieval: RetrievalOutcome,
        knowledge: KnowledgeRepository,
    ) -> CuratorialMediation:
        system_prompt, user_prompt = build_mediator_prompts(
            query, understanding, plan, retrieval, knowledge
        )
        response = self._model.complete_json(system_prompt, user_prompt)
        return parse_mediation_json(
            response.content,
            candidates=retrieval.candidates,
            knowledge=knowledge,
            model_name=self._model.model_name,
            usage=response.usage,
        )


def curate_recommend(
    query: str,
    *,
    understander: RequestUnderstander,
    planner: RetrievalPlanner,
    retriever: HybridBeanRetriever,
    mediator: CuratorialMediator,
    knowledge: KnowledgeRepository,
    top_k: int = DEFAULT_TOP_K,
) -> MediationResult:
    """Run 4-stage Curatorial Mediation RAG: understand -> plan -> retrieve -> mediate."""
    normalized_query = query.strip()
    if not normalized_query:
        raise MediationError("input", "empty_query", kind="input")
    if top_k < 1:
        raise MediationError("input", "invalid_top_k", kind="input")

    started_at = time.monotonic()
    understanding = understander.understand(normalized_query)
    plan = planner.plan(normalized_query, understanding, knowledge)
    retrieval = retriever.retrieve(plan, top_k=top_k)
    mediation = mediator.mediate(
        normalized_query, understanding, plan, retrieval, knowledge
    )
    elapsed_ms = int((time.monotonic() - started_at) * 1000)
    total_usage = _sum_usage(understanding.usage, plan.usage, mediation.usage)

    logger.info(
        "curatorial_recommendation_finished",
        extra={
            "context": {
                "strategy": plan.mediation_strategy,
                "retrieval_skipped": retrieval.skipped,
                "retrieved": len(retrieval.candidates),
                "recommended": len(mediation.recommended_product_ids),
                "alternatives": len(mediation.alternative_product_ids),
                "used_knowledge_ids": list(mediation.used_knowledge_ids),
                "elapsed_ms": elapsed_ms,
            }
        },
    )
    return MediationResult(
        query=normalized_query,
        snapshot_id=retrieval.snapshot_id,
        understanding=understanding,
        plan=plan,
        retrieval=retrieval,
        mediation=mediation,
        total_usage=total_usage,
        elapsed_ms=elapsed_ms,
    )
