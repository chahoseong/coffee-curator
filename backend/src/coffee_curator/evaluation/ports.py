"""Ports decoupling evaluation orchestration from LLM-based judge implementations."""

from collections.abc import Sequence
from typing import Protocol

from .models import FaithfulnessEvalOutput


class FaithfulnessJudge(Protocol):
    """Evaluates whether an answer is grounded in its retrieved contexts."""

    @property
    def model_name(self) -> str: ...

    @property
    def reasoning_effort(self) -> str: ...

    def evaluate(
        self,
        *,
        user_input: str,
        response: str,
        retrieved_contexts: Sequence[str],
    ) -> FaithfulnessEvalOutput: ...
