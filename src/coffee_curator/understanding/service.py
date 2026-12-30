"""Core orchestration and deterministic validation for user request understanding."""

import json
import logging
import re
from typing import Any, cast

from ..knowledge import KnowledgeRepository
from .models import (
    VALID_CLAIM_ASPECTS,
    VALID_EPISTEMIC_TYPES,
    VALID_MISSING_INFO_CAUSES,
    ClaimAspect,
    EpistemicType,
    MissingInfoCause,
    RequestUnderstanding,
    UnderstandingClaim,
    UnderstandingError,
)
from .ports import RequestUnderstandingModel
from .prompt import build_prompts

logger = logging.getLogger(__name__)

_FENCE_PATTERN = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


def _strip_code_fence(content: str) -> str:
    stripped = content.strip()
    matched = _FENCE_PATTERN.match(stripped)
    if matched:
        return matched.group(1).strip()
    return stripped


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def _parse_str_tuple(raw: Any, *, field_name: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise UnderstandingError(
            "parse",
            f"invalid_{field_name}",
            kind="external_dependency",
            detail=field_name,
        )
    items: list[str] = []
    seen: set[str] = set()
    for entry in raw:
        if not isinstance(entry, str):
            raise UnderstandingError(
                "parse",
                f"invalid_{field_name}",
                kind="external_dependency",
                detail=field_name,
            )
        cleaned = entry.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            items.append(cleaned)
    return tuple(items)


def parse_understanding_json(
    raw_content: str,
    *,
    query: str,
    model_name: str,
    knowledge: KnowledgeRepository,
) -> tuple[tuple[UnderstandingClaim, ...], tuple[str, ...], tuple[str, ...]]:
    """Parse and validate structured JSON claims from model output."""
    cleaned = _strip_code_fence(raw_content)
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise UnderstandingError(
            "parse",
            "invalid_json",
            kind="external_dependency",
            detail=f"line={exc.lineno}, col={exc.colno}",
        ) from exc

    if not isinstance(payload, dict):
        raise UnderstandingError(
            "parse", "invalid_json_root", kind="external_dependency"
        )

    raw_claims = payload.get("claims")
    if not isinstance(raw_claims, list):
        raise UnderstandingError(
            "parse", "missing_or_invalid_claims", kind="external_dependency"
        )

    claims: list[UnderstandingClaim] = []
    seen_statements: set[str] = set()
    all_cited_ids: list[str] = []

    for index, raw_claim in enumerate(raw_claims, start=1):
        if not isinstance(raw_claim, dict):
            raise UnderstandingError(
                "parse",
                "invalid_claim_entry",
                kind="external_dependency",
                detail=f"index={index}",
            )

        raw_epistemic = raw_claim.get("epistemic_type")
        if (
            not isinstance(raw_epistemic, str)
            or raw_epistemic.strip() not in VALID_EPISTEMIC_TYPES
        ):
            raise UnderstandingError(
                "parse",
                "invalid_epistemic_type",
                kind="external_dependency",
                detail=f"index={index}, value={raw_epistemic!r}",
            )
        epistemic_type = cast(EpistemicType, raw_epistemic.strip())

        raw_aspect = raw_claim.get("aspect")
        if (
            not isinstance(raw_aspect, str)
            or raw_aspect.strip() not in VALID_CLAIM_ASPECTS
        ):
            raise UnderstandingError(
                "parse",
                "invalid_claim_aspect",
                kind="external_dependency",
                detail=f"index={index}, value={raw_aspect!r}",
            )
        aspect = cast(ClaimAspect, raw_aspect.strip())

        raw_statement = raw_claim.get("statement")
        if not isinstance(raw_statement, str) or not raw_statement.strip():
            raise UnderstandingError(
                "parse",
                "empty_claim_statement",
                kind="external_dependency",
                detail=f"index={index}",
            )
        statement = _normalize_whitespace(raw_statement)

        raw_reasoning = raw_claim.get("reasoning")
        if not isinstance(raw_reasoning, str) or not raw_reasoning.strip():
            raise UnderstandingError(
                "parse",
                "empty_claim_reasoning",
                kind="external_dependency",
                detail=f"index={index}",
            )
        reasoning = _normalize_whitespace(raw_reasoning)

        evidence_quotes = _parse_str_tuple(
            raw_claim.get("evidence_quotes"), field_name="evidence_quotes"
        )
        knowledge_ids = _parse_str_tuple(
            raw_claim.get("knowledge_ids"), field_name="knowledge_ids"
        )

        raw_cause = raw_claim.get("missing_info_cause")
        missing_info_cause: MissingInfoCause | None = None
        if raw_cause is not None:
            if not isinstance(raw_cause, str):
                raise UnderstandingError(
                    "parse",
                    "invalid_missing_info_cause",
                    kind="external_dependency",
                    detail=f"index={index}",
                )
            cleaned_cause = raw_cause.strip()
            if cleaned_cause and cleaned_cause.lower() != "null":
                if cleaned_cause not in VALID_MISSING_INFO_CAUSES:
                    raise UnderstandingError(
                        "parse",
                        "invalid_missing_info_cause",
                        kind="external_dependency",
                        detail=f"index={index}, value={cleaned_cause!r}",
                    )
                if epistemic_type == "uncertain":
                    missing_info_cause = cast(MissingInfoCause, cleaned_cause)

        if statement in seen_statements:
            logger.warning(
                "understanding_duplicate_claim_dropped",
                extra={"context": {"model": model_name, "index": index}},
            )
            continue
        seen_statements.add(statement)
        all_cited_ids.extend(knowledge_ids)

        claims.append(
            UnderstandingClaim(
                id=len(claims) + 1,
                epistemic_type=epistemic_type,
                aspect=aspect,
                statement=statement,
                evidence_quotes=evidence_quotes,
                knowledge_ids=knowledge_ids,
                reasoning=reasoning,
                missing_info_cause=missing_info_cause,
            )
        )

    valid_cited = tuple(unit.id for unit in knowledge.select(all_cited_ids))
    unknown_cited = knowledge.missing_ids(all_cited_ids)
    if unknown_cited:
        logger.warning(
            "understanding_unknown_knowledge_ids",
            extra={
                "context": {
                    "model": model_name,
                    "unknown_knowledge_ids": list(unknown_cited),
                }
            },
        )
    return tuple(claims), valid_cited, unknown_cited


def understand_request(
    query: str,
    model: RequestUnderstandingModel,
    knowledge: KnowledgeRepository,
) -> RequestUnderstanding:
    """Understand a user's coffee bean request using shared coffee domain knowledge."""
    normalized_query = query.strip()
    if not normalized_query:
        raise UnderstandingError("input", "empty_query", kind="input")

    system_prompt, user_prompt = build_prompts(normalized_query, knowledge)
    response = model.understand(system_prompt, user_prompt)
    claims, cited_ids, unknown_ids = parse_understanding_json(
        response.content,
        query=normalized_query,
        model_name=model.model_name,
        knowledge=knowledge,
    )
    result = RequestUnderstanding(
        query=normalized_query,
        claims=claims,
        model_name=model.model_name,
        knowledge_sha256=knowledge.content_sha256,
        cited_knowledge_ids=cited_ids,
        unknown_knowledge_ids=unknown_ids,
        usage=response.usage,
    )
    logger.info(
        "request_understood",
        extra={
            "context": {
                "model": result.model_name,
                "claims": len(result.claims),
                "explicit": len(result.explicit_claims),
                "inferred": len(result.inferred_claims),
                "uncertain": len(result.uncertain_claims),
                "cited_knowledge_ids": list(result.cited_knowledge_ids),
                "unknown_knowledge_ids": list(result.unknown_knowledge_ids),
            }
        },
    )
    return result
