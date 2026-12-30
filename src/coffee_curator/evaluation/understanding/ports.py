"""Port decoupling request understanding evaluation from the LLM Judge implementation."""

from collections.abc import Sequence
from typing import Protocol

from ...knowledge import KnowledgeUnit
from ...understanding.models import UnderstandingClaim
from .models import MetricEvaluationResult, UnderstandingJudgeConfig


class UnderstandingJudge(Protocol):
    """Evaluates Completeness and Validity of independent request understanding claims."""

    @property
    def config(self) -> UnderstandingJudgeConfig: ...

    def evaluate_completeness(
        self,
        *,
        rubric: str,
        required: Sequence[str],
        claims: Sequence[UnderstandingClaim],
    ) -> MetricEvaluationResult: ...

    def evaluate_validity(
        self,
        *,
        rubric: str,
        query: str,
        claims: Sequence[UnderstandingClaim],
        knowledge_units: Sequence[KnowledgeUnit],
    ) -> MetricEvaluationResult: ...
