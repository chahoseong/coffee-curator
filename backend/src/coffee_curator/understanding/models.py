"""Domain models and structured errors for user request understanding."""

from dataclasses import dataclass
from typing import Literal, get_args

from pydantic import Field, PositiveInt

from .fields import Conditions, Contract, Reference, Signals

SCHEMA_VERSION = "request-units-v1"

type ErrorKind = Literal["input", "data", "external_dependency", "internal"]
type EpistemicType = Literal["explicit", "inferred", "uncertain"]
type ClaimAspect = Literal[
    "goal",
    "experience",
    "drinking_context",
    "preference",
    "avoidance",
    "constraint",  # historical claims
    "required",
    "means",
    "inquiry",
    "permission",
    "reference",
    "conflict",
    "unsupported",
    "domain_interpretation",
    "missing_info",
]
type MissingInfoCause = Literal[
    "user_context",
    "reference_product",
    "domain_knowledge",
]

VALID_EPISTEMIC_TYPES: frozenset[str] = frozenset({"explicit", "inferred", "uncertain"})
VALID_CLAIM_ASPECTS: frozenset[str] = frozenset(get_args(ClaimAspect.__value__))
VALID_MISSING_INFO_CAUSES: frozenset[str] = frozenset(
    {"user_context", "reference_product", "domain_knowledge"}
)


@dataclass(frozen=True)
class TokenUsage:
    """Optional token usage metrics returned by an OpenAI-compatible API."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None

    def to_dict(self) -> dict[str, int | None]:
        return {
            "prompt": self.prompt_tokens,
            "completion": self.completion_tokens,
            "total": self.total_tokens,
        }


@dataclass(frozen=True)
class ModelResponse:
    """Raw completion content and optional usage returned by a model adapter."""

    content: str
    usage: TokenUsage | None = None


class UnderstandingClaim(Contract):
    """One independently judgeable assertion. Claims about the same need share a unit."""

    id: PositiveInt
    unit: PositiveInt | None = None  # absent in archived evaluations only
    epistemic_type: EpistemicType
    aspect: ClaimAspect
    statement: str = Field(min_length=1)
    evidence_quotes: tuple[str, ...] = ()
    knowledge_ids: tuple[str, ...] = ()
    reasoning: str = Field(min_length=1)
    missing_info_cause: MissingInfoCause | None = None
    conditions: Conditions = Conditions()
    signals: Signals = Signals()
    reference: Reference | None = None
    question: str = ""

    def to_dict(self) -> dict[str, object]:
        return self.model_dump(mode="json", exclude_defaults=True) | {
            "evidence_quotes": list(self.evidence_quotes),
            "knowledge_ids": list(self.knowledge_ids),
        }

    def to_completeness_claim(self) -> dict[str, object]:
        """Keep decision fields, but never supply query quotes or justifications."""
        result: dict[str, object] = {
            "id": self.id,
            "type": self.epistemic_type,
            "statement": self.statement,
        }
        if self.unit is not None:
            result.update(
                self.model_dump(
                    mode="json",
                    exclude_defaults=True,
                    include={
                        "unit",
                        "aspect",
                        "conditions",
                        "signals",
                        "reference",
                        "question",
                        "missing_info_cause",
                    },
                )
            )
        return result

    def to_validity_claim(self) -> dict[str, object]:
        payload = self.to_completeness_claim()
        payload.update(
            knowledge_ids=list(self.knowledge_ids),
            reasoning=self.reasoning,
            evidence_quotes=list(self.evidence_quotes),
        )
        if self.missing_info_cause is not None:
            payload["missing_info_cause"] = self.missing_info_cause
        return payload


@dataclass(frozen=True)
class RequestUnderstanding:
    """Structured output of understanding a user's coffee bean request."""

    query: str
    claims: tuple[UnderstandingClaim, ...]
    model_name: str
    knowledge_sha256: str
    cited_knowledge_ids: tuple[str, ...]
    unknown_knowledge_ids: tuple[str, ...] = ()
    usage: TokenUsage | None = None

    @property
    def explicit_claims(self) -> tuple[UnderstandingClaim, ...]:
        return tuple(c for c in self.claims if c.epistemic_type == "explicit")

    @property
    def inferred_claims(self) -> tuple[UnderstandingClaim, ...]:
        return tuple(c for c in self.claims if c.epistemic_type == "inferred")

    @property
    def uncertain_claims(self) -> tuple[UnderstandingClaim, ...]:
        return tuple(c for c in self.claims if c.epistemic_type == "uncertain")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": SCHEMA_VERSION,
            "query": self.query,
            "model_name": self.model_name,
            "knowledge_sha256": self.knowledge_sha256,
            "cited_knowledge_ids": list(self.cited_knowledge_ids),
            "unknown_knowledge_ids": list(self.unknown_knowledge_ids),
            "claims": [claim.to_dict() for claim in self.claims],
            "usage": self.usage.to_dict() if self.usage is not None else None,
        }


class UnderstandingError(Exception):
    """Structured failure raised across the Request Understanding boundary."""

    def __init__(
        self,
        stage: str,
        reason: str,
        *,
        kind: ErrorKind = "external_dependency",
        detail: str | None = None,
        status: int | None = None,
    ) -> None:
        super().__init__(reason if detail is None else f"{reason}: {detail}")
        self.stage = stage
        self.reason = reason
        self.kind = kind
        self.detail = detail
        self.status = status
