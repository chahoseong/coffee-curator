"""Open AI Service Hub adapter for Curatorial Mediation chat JSON and batch query embeddings."""

import math
import os
import time
from collections.abc import Sequence
from typing import Self

import httpx2

from ....understanding.adapters.openai_service_hub import RequestPacer
from ....understanding.models import ModelResponse, TokenUsage
from ..models import MediationError

DEFAULT_CHAT_MODEL = "exaone-4.0-32b"
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = 8192
EMBEDDING_DIMENSIONS = 1024

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
_TRANSIENT_HTTP = {408, 429, 500, 502, 503, 504}
_MAX_ATTEMPTS = 3


def _parse_int_or_none(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _parse_completion(response: httpx2.Response) -> ModelResponse:
    try:
        body = response.json()
        choices = body["choices"]
        if not isinstance(choices, list) or not choices:
            raise MediationError("llm", "empty_choices")
        choice = choices[0]
        finish_reason = choice.get("finish_reason")
        message = choice["message"]
        content = message.get("content")
        if finish_reason == "length" and (
            not isinstance(content, str) or not content.strip()
        ):
            raise MediationError("llm", "max_tokens_exhausted")
        if not isinstance(content, str) or not content.strip():
            raise MediationError("llm", "empty_completion_content")
        if finish_reason == "length":
            raise MediationError("llm", "truncated_completion")

        usage: TokenUsage | None = None
        raw_usage = body.get("usage")
        if isinstance(raw_usage, dict):
            usage = TokenUsage(
                prompt_tokens=_parse_int_or_none(raw_usage.get("prompt_tokens")),
                completion_tokens=_parse_int_or_none(
                    raw_usage.get("completion_tokens")
                ),
                total_tokens=_parse_int_or_none(raw_usage.get("total_tokens")),
            )
        return ModelResponse(content=content.strip(), usage=usage)
    except MediationError:
        raise
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        raise MediationError("llm", "invalid_completion_response") from exc


def _parse_embeddings(response: httpx2.Response, expected: int) -> list[list[float]]:
    try:
        rows = response.json()["data"]
        if not isinstance(rows, list) or len(rows) != expected:
            raise MediationError("embed", "unexpected_embedding_count")
        by_index: dict[int, list[float]] = {}
        for row in rows:
            if not isinstance(row, dict):
                raise MediationError("embed", "invalid_embedding_response")
            idx = row.get("index")
            if type(idx) is not int or not (0 <= idx < expected) or idx in by_index:
                raise MediationError("embed", "invalid_embedding_index")
            vector = row["embedding"]
            if not isinstance(vector, list) or len(vector) != EMBEDDING_DIMENSIONS:
                raise MediationError("embed", "unexpected_dimensions")
            if any(
                type(v) not in (int, float) or not math.isfinite(v) for v in vector
            ) or not any(v != 0 for v in vector):
                raise MediationError("embed", "invalid_vector")
            by_index[idx] = [float(v) for v in vector]
        return [by_index[i] for i in range(expected)]
    except MediationError:
        raise
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        raise MediationError("embed", "invalid_embedding_response") from exc


class OpenAIServiceHub:
    """Hub adapter supporting MediationChatModel and BatchQueryEmbedder with shared pacing."""

    def __init__(
        self,
        base_url: str,
        chat_model: str,
        embedding_model: str,
        key: str,
        *,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        reasoning_effort: str | None = None,
        request_delay_seconds: float = 0.0,
        pacer: RequestPacer | None = None,
        timeout_seconds: float = 120.0,
        transport: httpx2.BaseTransport | None = None,
    ) -> None:
        try:
            url = httpx2.URL(base_url)
        except httpx2.InvalidURL as exc:
            raise MediationError("configure", "invalid_hub_url", kind="input") from exc

        is_loopback = url.host in _LOOPBACK_HOSTS
        if (
            not url.host
            or (url.scheme != "https" and not (is_loopback and url.scheme == "http"))
            or url.userinfo
            or url.query
            or url.fragment
        ):
            raise MediationError("configure", "invalid_hub_url", kind="input")
        if not key.strip() or not chat_model.strip() or not embedding_model.strip():
            raise MediationError(
                "configure", "missing_hub_credentials_or_model", kind="input"
            )
        if max_tokens < 1:
            raise MediationError("configure", "invalid_max_tokens", kind="input")
        if request_delay_seconds < 0:
            raise MediationError("configure", "invalid_request_delay", kind="input")

        self._model_name = chat_model.strip()
        self._embedding_model = embedding_model.strip()
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.reasoning_effort = (
            reasoning_effort.strip().lower()
            if reasoning_effort and reasoning_effort.strip()
            else None
        )
        self._pacer = (
            pacer if pacer is not None else RequestPacer(request_delay_seconds)
        )
        self.call_count = 0
        self._client = httpx2.Client(
            base_url=base_url.rstrip("/") + "/",
            headers={"Authorization": f"Bearer {key}"},
            timeout=httpx2.Timeout(timeout_seconds, connect=10),
            follow_redirects=False,
            transport=transport,
        )

    @classmethod
    def from_environment(
        cls,
        *,
        model: str | None = None,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        reasoning_effort: str | None = None,
        request_delay_seconds: float = 0.0,
        pacer: RequestPacer | None = None,
        transport: httpx2.BaseTransport | None = None,
    ) -> Self:
        chosen_model = (
            model.strip()
            if model is not None and model.strip()
            else os.getenv("HUB_CHAT_MODEL", DEFAULT_CHAT_MODEL).strip()
        )
        return cls(
            os.getenv("HUB_BASE_URL", ""),
            chosen_model,
            os.getenv("HUB_EMBEDDING_MODEL", "").strip(),
            os.getenv("HUB_API_KEY", "").strip(),
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            request_delay_seconds=request_delay_seconds,
            pacer=pacer,
            transport=transport,
        )

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def embedding_model(self) -> str:
        return self._embedding_model

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self._client.close()

    def _post(
        self, stage: str, endpoint: str, payload: dict[str, object]
    ) -> httpx2.Response:
        for attempt in range(1, _MAX_ATTEMPTS + 1):
            self._pacer.wait()
            self.call_count += 1
            status: int | None = None
            cause: Exception | None = None
            retryable = False
            try:
                response = self._client.post(endpoint, json=payload)
                status = response.status_code
                if response.is_success:
                    return response
                retryable = status in _TRANSIENT_HTTP
                reason = "http_error"
            except httpx2.TransportError as exc:
                cause = exc
                reason = type(exc).__name__
                retryable = True

            if not retryable or attempt == _MAX_ATTEMPTS:
                raise MediationError(
                    stage,
                    reason,
                    kind="external_dependency",
                    detail=f"model={payload.get('model')}, status={status}",
                    status=status,
                ) from cause
            time.sleep(float(2 ** (attempt - 1)))
        raise AssertionError("Retry loop exhausted")

    def complete_json(self, system_prompt: str, user_prompt: str) -> ModelResponse:
        payload: dict[str, object] = {
            "model": self._model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.reasoning_effort and self.reasoning_effort != "none":
            payload["reasoning_effort"] = self.reasoning_effort
        response = self._post("llm", "chat/completions", payload)
        return _parse_completion(response)

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        response = self._post(
            "embed",
            "embeddings",
            {"model": self._embedding_model, "input": list(texts)},
        )
        return _parse_embeddings(response, len(texts))
