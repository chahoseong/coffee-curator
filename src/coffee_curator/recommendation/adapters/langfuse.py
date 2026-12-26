"""Langfuse v5 observability adapter using Decorator Pattern over Recommendation ports."""

import logging
import os
import re
import subprocess
from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any, Literal, Protocol, Self, cast

from langfuse import Langfuse

from .. import service
from ..models import RecommendationResult, RetrievedBean
from ..ports import AnswerGenerator, BeanRetriever, QueryEmbedder

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT_SECONDS = 3
_SENSITIVE_KEY_PATTERN = re.compile(
    r"(?i)(authorization|api[_-]?key|secret|password|token|cookie)"
)
_BEARER_PATTERN = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]+")
_API_KEY_PATTERN = re.compile(r"\b(?:sk|pk)-[A-Za-z0-9_\-]{8,}\b")
_EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_PHONE_PATTERN = re.compile(r"\b01[016789][-\s]?\d{3,4}[-\s]?\d{4}\b")


class _Observation(Protocol):
    def update(
        self,
        *,
        output: Any | None = None,
        metadata: Any | None = None,
        level: Literal["DEBUG", "DEFAULT", "WARNING", "ERROR"] | None = None,
        status_message: str | None = None,
    ) -> Any: ...


class _LangfuseClient(Protocol):
    def start_as_current_observation(
        self,
        *,
        name: str,
        as_type: Literal["span", "embedding", "retriever", "generation"] = "span",
        input: Any | None = None,
        output: Any | None = None,
        metadata: Any | None = None,
        version: str | None = None,
        model: str | None = None,
    ) -> AbstractContextManager[Any]: ...

    def get_current_trace_id(self) -> str | None: ...

    def auth_check(self) -> bool: ...

    def flush(self) -> None: ...

    def shutdown(self) -> None: ...


def mask_sensitive(*, data: Any, **kwargs: Any) -> Any:
    """Mask PII and credential-like patterns while preserving coffee text and public URLs."""
    del kwargs
    if isinstance(data, str):
        masked = _BEARER_PATTERN.sub("Bearer [REDACTED]", data)
        masked = _API_KEY_PATTERN.sub("[REDACTED_KEY]", masked)
        masked = _EMAIL_PATTERN.sub("[REDACTED_EMAIL]", masked)
        return _PHONE_PATTERN.sub("[REDACTED_PHONE]", masked)
    if isinstance(data, dict):
        return {
            key: "[REDACTED]"
            if isinstance(key, str) and _SENSITIVE_KEY_PATTERN.search(key)
            else mask_sensitive(data=value)
            for key, value in data.items()
        }
    if isinstance(data, list):
        return [mask_sensitive(data=item) for item in data]
    if isinstance(data, tuple):
        return tuple(mask_sensitive(data=item) for item in data)
    return data


def _git_commit() -> str:
    try:
        output = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
        return output or "unknown"
    except OSError, subprocess.SubprocessError:
        return "unknown"


def _warn(event: str, **context: object) -> None:
    logger.warning(event, extra={"context": context})


def _observe[T](
    client: _LangfuseClient,
    *,
    name: str,
    as_type: Literal["span", "embedding", "retriever", "generation"],
    input_data: Any,
    fn: Callable[[], T],
    build_output: Callable[[T], Any],
    build_metadata: Callable[[T], Any] | None = None,
    model: str | None = None,
    version: str | None = None,
    on_start: Callable[[], None] | None = None,
) -> T:
    """Run fn() exactly once while isolating all Langfuse lifecycle errors."""
    cm: AbstractContextManager[Any] | None = None
    obs: _Observation | None = None
    try:
        cm = client.start_as_current_observation(
            name=name,
            as_type=as_type,
            input=input_data,
            model=model,
            version=version,
        )
        obs = cm.__enter__()
        if on_start is not None:
            on_start()
    except Exception as exc:  # noqa: BLE001 - observability must never break recommendation
        _warn("langfuse_observation_start_failed", name=name, reason=type(exc).__name__)
        cm = None
        obs = None

    try:
        result = fn()
    except Exception as inner_exc:
        if cm is not None:
            try:
                if obs is not None:
                    obs.update(level="ERROR", status_message=type(inner_exc).__name__)
                cm.__exit__(type(inner_exc), inner_exc, inner_exc.__traceback__)
            except Exception as obs_exc:  # noqa: BLE001
                _warn(
                    "langfuse_observation_end_failed",
                    name=name,
                    reason=type(obs_exc).__name__,
                )
        raise

    if cm is not None:
        try:
            if obs is not None:
                metadata = build_metadata(result) if build_metadata else None
                obs.update(output=build_output(result), metadata=metadata)
            cm.__exit__(None, None, None)
        except Exception as obs_exc:  # noqa: BLE001
            _warn(
                "langfuse_observation_end_failed",
                name=name,
                reason=type(obs_exc).__name__,
            )
    return result


class TracingEmbedder:
    """Decorator over QueryEmbedder recording input text and model (never vector values)."""

    def __init__(
        self, inner: QueryEmbedder, client: _LangfuseClient, *, model: str
    ) -> None:
        self._inner = inner
        self._client = client
        self._model = model

    def embed_query(self, text: str) -> list[float]:
        return _observe(
            self._client,
            name="query-embedding",
            as_type="embedding",
            input_data=text,
            model=self._model,
            fn=lambda: self._inner.embed_query(text),
            build_output=lambda vec: {"dimensions": len(vec)},
        )


class TracingRetriever:
    """Decorator over BeanRetriever recording search settings and ranked candidates."""

    def __init__(
        self,
        inner: BeanRetriever,
        client: _LangfuseClient,
        *,
        search_method: str = "cosine_vector",
    ) -> None:
        self._inner = inner
        self._client = client
        self._search_method = search_method

    def search(self, vector: list[float], *, limit: int) -> list[RetrievedBean]:
        return _observe(
            self._client,
            name="weaviate-vector-search",
            as_type="retriever",
            input_data={"search_method": self._search_method, "top_k": limit},
            fn=lambda: self._inner.search(vector, limit=limit),
            build_output=lambda beans: {
                "candidates": [
                    {
                        "rank": rank,
                        "productNo": bean.product_no,
                        "code": bean.code,
                        "name": bean.display_name,
                        "distance": bean.distance,
                        "text": bean.text,
                        "pageUrl": bean.page_url,
                        "snapshotId": bean.snapshot_id,
                    }
                    for rank, bean in enumerate(beans, start=1)
                ]
            },
        )


class TracingGenerator:
    """Decorator over AnswerGenerator recording model, prompts, and raw LLM answer."""

    def __init__(
        self, inner: AnswerGenerator, client: _LangfuseClient, *, model: str
    ) -> None:
        self._inner = inner
        self._client = client
        self._model = model

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        return _observe(
            self._client,
            name="answer-generation",
            as_type="generation",
            model=self._model,
            input_data=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            fn=lambda: self._inner.generate(system_prompt, user_prompt),
            build_output=str,
        )


class LangfuseTracer:
    """Manages Langfuse client lifecycle, root recommendation trace, and port decorators."""

    def __init__(
        self,
        client: _LangfuseClient | None,
        *,
        embedding_model: str,
        chat_model: str,
        version: str,
    ) -> None:
        self._client = client
        self._embedding_model = embedding_model
        self._chat_model = chat_model
        self._version = version
        self.trace_id: str | None = None

    @property
    def enabled(self) -> bool:
        return self._client is not None

    @classmethod
    def from_environment(
        cls,
        *,
        embedding_model: str,
        chat_model: str,
        client_factory: Callable[..., _LangfuseClient] | None = None,
        version: str | None = None,
    ) -> Self:
        app_version = version if version is not None else _git_commit()
        flag = os.getenv("LANGFUSE_TRACING_ENABLED", "false").strip().lower()
        if flag != "true":
            return cls(
                None,
                embedding_model=embedding_model,
                chat_model=chat_model,
                version=app_version,
            )

        base_url = os.getenv("LANGFUSE_BASE_URL", "").strip()
        public_key = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
        secret_key = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
        missing = [
            name
            for name, val in (
                ("LANGFUSE_BASE_URL", base_url),
                ("LANGFUSE_PUBLIC_KEY", public_key),
                ("LANGFUSE_SECRET_KEY", secret_key),
            )
            if not val
        ]
        if missing:
            _warn("langfuse_missing_config", missing=missing)
            return cls(
                None,
                embedding_model=embedding_model,
                chat_model=chat_model,
                version=app_version,
            )

        client: _LangfuseClient | None = None
        try:
            if client_factory is not None:
                client = client_factory(
                    public_key=public_key,
                    secret_key=secret_key,
                    base_url=base_url,
                    release=app_version,
                    mask=mask_sensitive,
                    timeout=_DEFAULT_TIMEOUT_SECONDS,
                    tracing_enabled=True,
                )
            else:
                client = cast(
                    _LangfuseClient,
                    Langfuse(
                        public_key=public_key,
                        secret_key=secret_key,
                        base_url=base_url,
                        release=app_version,
                        mask=mask_sensitive,
                        timeout=_DEFAULT_TIMEOUT_SECONDS,
                        tracing_enabled=True,
                    ),
                )
            if not client.auth_check():
                _warn("langfuse_auth_failed", base_url=base_url)
                _safe_shutdown(client)
                return cls(
                    None,
                    embedding_model=embedding_model,
                    chat_model=chat_model,
                    version=app_version,
                )
        except Exception as exc:  # noqa: BLE001
            _warn(
                "langfuse_unavailable",
                base_url=base_url,
                reason=type(exc).__name__,
            )
            if client is not None:
                _safe_shutdown(client)
            return cls(
                None,
                embedding_model=embedding_model,
                chat_model=chat_model,
                version=app_version,
            )

        return cls(
            client,
            embedding_model=embedding_model,
            chat_model=chat_model,
            version=app_version,
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        if self._client is None:
            return
        try:
            self._client.flush()
        except Exception as exc:  # noqa: BLE001
            _warn("langfuse_flush_failed", reason=type(exc).__name__)
        _safe_shutdown(self._client)

    def recommend(
        self,
        query: str,
        *,
        embedder: QueryEmbedder,
        retriever: BeanRetriever,
        generator: AnswerGenerator,
        top_k: int = service.DEFAULT_TOP_K,
    ) -> RecommendationResult:
        if self._client is None:
            return service.recommend(query, embedder, retriever, generator, top_k=top_k)

        client = self._client
        traced_embedder = TracingEmbedder(embedder, client, model=self._embedding_model)
        traced_retriever = TracingRetriever(retriever, client)
        traced_generator = TracingGenerator(generator, client, model=self._chat_model)

        def _capture_trace_id() -> None:
            self.trace_id = client.get_current_trace_id()
            if self.trace_id:
                logger.info(
                    "recommendation_traced",
                    extra={
                        "run_id": self.trace_id,
                        "context": {
                            "trace_id": self.trace_id,
                            "version": self._version,
                        },
                    },
                )

        return _observe(
            client,
            name="recommendation",
            as_type="span",
            input_data={"query": query.strip()},
            version=self._version,
            on_start=_capture_trace_id,
            fn=lambda: service.recommend(
                query,
                traced_embedder,
                traced_retriever,
                traced_generator,
                top_k=top_k,
            ),
            build_output=lambda result: {"answer": result.answer},
            build_metadata=lambda result: {
                "retrieved_count": len(result.candidates),
                "snapshot_ids": sorted({b.snapshot_id for b in result.candidates}),
            },
        )


def _safe_shutdown(client: _LangfuseClient) -> None:
    try:
        client.shutdown()
    except Exception as exc:  # noqa: BLE001
        _warn("langfuse_shutdown_failed", reason=type(exc).__name__)
