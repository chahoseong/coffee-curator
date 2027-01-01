"""Ports that decouple recommendation flow from embedding, vector store, and LLM vendors."""

from typing import Protocol

from .models import RetrievedBean


class QueryEmbedder(Protocol):
    def embed_query(self, text: str) -> list[float]: ...


class BeanRetriever(Protocol):
    def search(self, vector: list[float], *, limit: int) -> list[RetrievedBean]: ...


class AnswerGenerator(Protocol):
    def generate(self, system_prompt: str, user_prompt: str) -> str: ...
