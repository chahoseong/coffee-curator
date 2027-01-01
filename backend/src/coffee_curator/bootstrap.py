"""The CLI and HTTP server use the same catalog, model pacing and pipeline."""

import os
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .catalog.repository import load_catalog
from .knowledge import DEFAULT_KNOWLEDGE_DIR, load_knowledge
from .recommendation.adapters.langfuse import _connect_client, _safe_shutdown
from .recommendation.adapters.weaviate import WeaviateRetriever
from .recommendation.mediation.adapters.openai_service_hub import OpenAIServiceHub
from .recommendation.pipeline import Pipeline
from .recommendation.search.service import SearchConfig
from .tracing import CACHE, Trace
from .understanding.adapters.openai_service_hub import (
    OpenAIServiceHub as UnderstandingHub,
)
from .understanding.adapters.openai_service_hub import RequestPacer

if TYPE_CHECKING:
    from langfuse import Langfuse


@dataclass
class Runtime:
    pipeline: Pipeline
    client: Langfuse | None = None
    readings: Path = CACHE / "readings"

    def trace(self) -> Trace:
        return Trace(self.client)


@contextmanager
def runtime(
    *,
    model: str | None = None,
    understanding_model: str | None = None,
    max_tokens: int = 4096,
    reasoning_effort: str | None = None,
    request_delay: float = 6,
    knowledge_dir: Path = DEFAULT_KNOWLEDGE_DIR,
    top_k: int = 8,
) -> Iterator[Runtime]:
    if top_k < 1:
        raise ValueError("invalid_limit")
    repo = load_knowledge(knowledge_dir)
    catalog = load_catalog()
    pacer = RequestPacer(request_delay)
    with ExitStack() as stack:
        writer = stack.enter_context(
            OpenAIServiceHub.from_environment(
                model=model,
                reasoning_effort=reasoning_effort,
                pacer=pacer,
                max_tokens=max_tokens,
            )
        )
        reader = stack.enter_context(
            UnderstandingHub.from_environment(
                model=understanding_model or model,
                reasoning_effort=reasoning_effort,
                pacer=pacer,
                max_tokens=max_tokens,
            )
        )
        pipeline = Pipeline(
            catalog,
            repo,
            reader,
            writer,
            writer,
            WeaviateRetriever.from_environment(),
            SearchConfig(top_k),
        )
        client = None
        if os.getenv("LANGFUSE_TRACING_ENABLED", "false").lower() == "true" and (
            connection := _connect_client(None)
        ):
            client = connection[0]
            stack.callback(_safe_shutdown, client)
        yield Runtime(pipeline, client)
