"""Single understanding entry point for recommendation, CLI and evaluation."""

import json
import re
from collections.abc import MutableMapping

from pydantic import ValidationError

from ..knowledge import KnowledgeRepository
from .models import RequestUnderstanding, UnderstandingClaim, UnderstandingError
from .ports import RequestUnderstandingModel
from .prompt import PROMPT_SHA256, build_prompts

_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


def parse_claims(content: str) -> tuple[UnderstandingClaim, ...]:
    """Validate the wire format without inferring, merging or discarding claims."""
    match = _FENCE.fullmatch(content.strip())
    try:
        data = json.loads(match.group(1) if match else content)
    except json.JSONDecodeError as exc:
        raise UnderstandingError("parse", "invalid_json") from exc
    if not isinstance(data, dict):
        raise UnderstandingError("parse", "invalid_json_root")
    if set(data) != {"claims"} or not isinstance(data["claims"], list):
        raise UnderstandingError("parse", "missing_or_invalid_claims")

    claims = []
    for i, raw in enumerate(data["claims"], start=1):
        if not isinstance(raw, dict) or "id" in raw:
            raise UnderstandingError("parse", "invalid_claim_entry", detail=str(i))
        try:
            claim = UnderstandingClaim.model_validate_json(json.dumps({"id": i, **raw}))
        except ValidationError as exc:
            issue = exc.errors(include_input=False)[0]
            field = ".".join(map(str, issue["loc"]))
            raise UnderstandingError(
                "parse", "invalid_claim", detail=f"{i}.{field} ({issue['type']})"
            ) from exc
        if claim.unit is None:
            raise UnderstandingError("parse", "missing_unit", detail=str(i))
        claims.append(claim)
    return tuple(claims)


def understand_request(
    query: str,
    model: RequestUnderstandingModel,
    knowledge: KnowledgeRepository,
    *,
    record: MutableMapping[str, object] | None = None,
) -> RequestUnderstanding:
    query = query.strip()
    if not query:
        raise UnderstandingError("input", "empty_query", kind="input")

    system, user = build_prompts(query, knowledge)
    if record is not None:
        record["prompt_sha256"] = PROMPT_SHA256
    before = getattr(model, "call_count", 0)
    try:
        response = model.understand(system, user)
    finally:
        if record is not None:
            record["calls"] = getattr(model, "call_count", before + 1) - before
    if record is not None:
        record["usage"] = response.usage.to_dict() if response.usage else None
        record["output"] = response.content
    try:
        claims = parse_claims(response.content)
    except UnderstandingError as exc:
        if record is not None:
            record["invalid_field"] = exc.detail
        raise
    ids = [uid for claim in claims for uid in claim.knowledge_ids]
    result = RequestUnderstanding(
        query=query,
        claims=claims,
        model_name=model.model_name,
        knowledge_sha256=knowledge.content_sha256,
        cited_knowledge_ids=tuple(unit.id for unit in knowledge.select(ids)),
        unknown_knowledge_ids=knowledge.missing_ids(ids),
        usage=response.usage,
    )
    if record is not None:
        record["output"] = result.to_dict()
    return result
