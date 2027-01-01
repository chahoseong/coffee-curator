"""Langfuse v5 observability adapter using Decorator Pattern over Recommendation ports."""

import logging
import os
import re
import subprocess
from collections.abc import Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager
from typing import TYPE_CHECKING, Any, Literal, Self

from ...log_context import bind_run_id
from .. import service
from ..models import RecommendationResult, RetrievedBean
from ..ports import AnswerGenerator, BeanRetriever, QueryEmbedder

if TYPE_CHECKING:
    from langfuse import Langfuse

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT_SECONDS = 3
_SENSITIVE_KEY_PATTERN = re.compile(
    r"(?i)(authorization|api[_-]?key|secret|password|token|cookie)"
)
_BEARER_PATTERN = re.compile(r"(?i)(?<![A-Za-z0-9])Bearer\s+[A-Za-z0-9._\-]+")
_API_KEY_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_\-])(?:sk|pk)-[A-Za-z0-9_\-]{8,}(?![A-Za-z0-9_\-])"
)
_EMAIL_PATTERN = re.compile(
    r"(?<![A-Za-z0-9._%+\-])[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}(?![A-Za-z0-9])"
)
_PHONE_PATTERN = re.compile(r"(?<!\d)01[016789][-\s]?\d{3,4}[-\s]?\d{4}(?!\d)")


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


def git_commit() -> str:
    """Return the current short Git commit hash, or 'unknown' if unavailable."""
    return _git_commit()


def _warn(event: str, **context: object) -> None:
    logger.warning(event, extra={"context": context})


def _safe_shutdown(client: Langfuse) -> None:
    try:
        client.shutdown()
    except Exception as exc:  # noqa: BLE001
        _warn("langfuse_shutdown_failed", reason=type(exc).__name__)


def _safe_trace_id(client: Langfuse) -> str | None:
    try:
        return client.get_current_trace_id()
    except Exception as exc:  # noqa: BLE001
        _warn("langfuse_trace_id_failed", reason=type(exc).__name__)
        return None


def _connect_client(version: str | None) -> tuple[Langfuse, str] | None:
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
        return None

    app_version = version if version is not None else _git_commit()
    from langfuse import Langfuse as LangfuseSDK

    client: Langfuse | None = None
    try:
        client = LangfuseSDK(
            public_key=public_key,
            secret_key=secret_key,
            base_url=base_url,
            release=app_version,
            mask=mask_sensitive,
            timeout=_DEFAULT_TIMEOUT_SECONDS,
            tracing_enabled=True,
        )
        if not client.auth_check():
            _warn("langfuse_auth_failed", base_url=base_url)
            _safe_shutdown(client)
            return None
        return client, app_version
    except Exception as exc:  # noqa: BLE001
        _warn("langfuse_unavailable", base_url=base_url, reason=type(exc).__name__)
        if client is not None:
            _safe_shutdown(client)
        return None


class _ObservationRecorder:
    """Safe wrapper around an active Langfuse observation (no-op if start failed)."""

    def __init__(self, obs: Any | None, name: str) -> None:
        self._obs = obs
        self._name = name

    @property
    def active(self) -> bool:
        return self._obs is not None

    def update(
        self,
        *,
        output: Any | None = None,
        metadata: Any | None = None,
        level: Literal["DEBUG", "DEFAULT", "WARNING", "ERROR"] | None = None,
        status_message: str | None = None,
    ) -> None:
        if self._obs is None:
            return
        try:
            self._obs.update(
                output=output,
                metadata=metadata,
                level=level,
                status_message=status_message,
            )
        except Exception as exc:  # noqa: BLE001
            _warn(
                "langfuse_observation_update_failed",
                name=self._name,
                reason=type(exc).__name__,
            )


def _start_observation(
    client: Langfuse,
    *,
    name: str,
    as_type: Literal["span", "embedding", "retriever", "generation"],
    input_data: Any,
    model: str | None,
    version: str | None,
) -> AbstractContextManager[Any]:
    if as_type == "generation":
        return client.start_as_current_observation(
            name=name,
            as_type="generation",
            input=input_data,
            model=model,
            version=version,
        )
    if as_type == "embedding":
        return client.start_as_current_observation(
            name=name,
            as_type="embedding",
            input=input_data,
            model=model,
            version=version,
        )
    if as_type == "retriever":
        return client.start_as_current_observation(
            name=name, as_type="retriever", input=input_data, version=version
        )
    return client.start_as_current_observation(
        name=name, as_type="span", input=input_data, version=version
    )


@contextmanager
def _observation(
    client: Langfuse,
    *,
    name: str,
    as_type: Literal["span", "embedding", "retriever", "generation"],
    input_data: Any,
    model: str | None = None,
    version: str | None = None,
) -> Iterator[_ObservationRecorder]:
    """Open and ALWAYS close a Langfuse observation without failing or repeating work."""
    cm: AbstractContextManager[Any] | None = None
    obs: Any | None = None
    try:
        cm = _start_observation(
            client,
            name=name,
            as_type=as_type,
            input_data=input_data,
            model=model,
            version=version,
        )
        obs = cm.__enter__()
    except Exception as exc:  # noqa: BLE001
        _warn("langfuse_observation_start_failed", name=name, reason=type(exc).__name__)
        cm = None
        obs = None

    recorder = _ObservationRecorder(obs, name)
    inner_exc: BaseException | None = None
    try:
        yield recorder
    except BaseException as exc:
        inner_exc = exc
        recorder.update(level="ERROR", status_message=type(exc).__name__)
        raise
    finally:
        if cm is not None:
            try:
                if inner_exc is None:
                    cm.__exit__(None, None, None)
                else:
                    cm.__exit__(type(inner_exc), inner_exc, inner_exc.__traceback__)
            except Exception as exc:  # noqa: BLE001
                _warn(
                    "langfuse_observation_end_failed",
                    name=name,
                    reason=type(exc).__name__,
                )


def _candidate_record(rank: int, bean: RetrievedBean) -> dict[str, object]:
    return {
        "rank": rank,
        "productNo": bean.product_no,
        "code": bean.code,
        "name": bean.display_name,
        "distance": bean.distance,
        "text": bean.text,
        "pageUrl": bean.page_url,
        "snapshotId": bean.snapshot_id,
    }


class TracingEmbedder:
    """Decorator over QueryEmbedder recording input text and model (never vector values)."""

    def __init__(self, inner: QueryEmbedder, client: Langfuse, *, model: str) -> None:
        self._inner = inner
        self._client = client
        self._model = model

    def embed_query(self, text: str) -> list[float]:
        with _observation(
            self._client,
            name="query-embedding",
            as_type="embedding",
            input_data=text,
            model=self._model,
        ) as obs:
            vector = self._inner.embed_query(text)
            obs.update(output={"dimensions": len(vector)})
            return vector


class TracingRetriever:
    """Decorator over BeanRetriever recording search settings and ranked candidates."""

    def __init__(
        self,
        inner: BeanRetriever,
        client: Langfuse,
        *,
        search_method: str = "cosine_vector",
    ) -> None:
        self._inner = inner
        self._client = client
        self._search_method = search_method

    def search(self, vector: list[float], *, limit: int) -> list[RetrievedBean]:
        with _observation(
            self._client,
            name="weaviate-vector-search",
            as_type="retriever",
            input_data={"search_method": self._search_method, "top_k": limit},
        ) as obs:
            beans = self._inner.search(vector, limit=limit)
            obs.update(
                output={
                    "candidates": [
                        _candidate_record(rank, bean)
                        for rank, bean in enumerate(beans, start=1)
                    ]
                }
            )
            return beans


class TracingGenerator:
    """Decorator over AnswerGenerator recording model, prompts, and raw LLM answer."""

    def __init__(self, inner: AnswerGenerator, client: Langfuse, *, model: str) -> None:
        self._inner = inner
        self._client = client
        self._model = model

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        with _observation(
            self._client,
            name="answer-generation",
            as_type="generation",
            model=self._model,
            input_data=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        ) as obs:
            answer = self._inner.generate(system_prompt, user_prompt)
            obs.update(output=answer)
            return answer


class LangfuseTracer:
    """Manages Langfuse client lifecycle, root recommendation trace, and port decorators."""

    def __init__(
        self,
        client: Langfuse | None,
        *,
        embedding_model: str = "",
        chat_model: str = "",
        version: str = "unknown",
    ) -> None:
        self._client = client
        self._embedding_model = embedding_model
        self._chat_model = chat_model
        self._version = version
        self._run_id_stack = ExitStack()
        self.trace_id: str | None = None

    @property
    def enabled(self) -> bool:
        return self._client is not None

    @classmethod
    def disabled(cls) -> Self:
        return cls(None)

    @classmethod
    def from_environment(
        cls,
        *,
        embedding_model: str,
        chat_model: str,
        version: str | None = None,
    ) -> Self:
        if os.getenv("LANGFUSE_TRACING_ENABLED", "false").strip().lower() != "true":
            return cls.disabled()

        connected = _connect_client(version)
        if connected is None:
            return cls.disabled()
        client, app_version = connected
        return cls(
            client,
            embedding_model=embedding_model,
            chat_model=chat_model,
            version=app_version,
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        try:
            if self._client is None:
                return
            try:
                self._client.flush()
            except Exception as exc:  # noqa: BLE001
                _warn("langfuse_flush_failed", reason=type(exc).__name__)
            _safe_shutdown(self._client)
        finally:
            self._run_id_stack.close()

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
        with _observation(
            client,
            name="recommendation",
            as_type="span",
            input_data={"query": query.strip()},
            version=self._version,
        ) as obs:
            if not obs.active:
                return service.recommend(
                    query, embedder, retriever, generator, top_k=top_k
                )

            trace_id = _safe_trace_id(client)
            self.trace_id = trace_id
            if trace_id:
                self._run_id_stack.enter_context(bind_run_id(trace_id))
                logger.info(
                    "recommendation_traced",
                    extra={
                        "context": {
                            "trace_id": trace_id,
                            "version": self._version,
                        }
                    },
                )

            traced_embedder = TracingEmbedder(
                embedder, client, model=self._embedding_model
            )
            traced_retriever = TracingRetriever(retriever, client)
            traced_generator = TracingGenerator(
                generator, client, model=self._chat_model
            )
            result = service.recommend(
                query,
                traced_embedder,
                traced_retriever,
                traced_generator,
                top_k=top_k,
            )
            obs.update(
                output={"answer": result.answer},
                metadata={
                    "retrieved_count": len(result.candidates),
                    "snapshot_ids": sorted({b.snapshot_id for b in result.candidates}),
                },
            )
            return result
