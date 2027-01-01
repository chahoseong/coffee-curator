from collections.abc import Sequence
from typing import Protocol

from ...understanding.models import ModelResponse


class MediationChatModel(Protocol):
    @property
    def model_name(self) -> str: ...
    def complete_json(self, system_prompt: str, user_prompt: str) -> ModelResponse: ...


class BatchQueryEmbedder(Protocol):
    @property
    def embedding_model(self) -> str: ...
    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]: ...
