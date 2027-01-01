"""Port decoupling request understanding logic from external LLM adapters."""

from typing import Protocol

from .models import ModelResponse


class RequestUnderstandingModel(Protocol):
    """Generates structured JSON understanding for a user's coffee request."""

    @property
    def model_name(self) -> str: ...

    def understand(self, system_prompt: str, user_prompt: str) -> ModelResponse: ...
