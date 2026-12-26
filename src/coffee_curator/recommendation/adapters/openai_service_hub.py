"""Open AI Service Hub adapter for BGE-M3 query embedding and EXAONE 4.0 32B generation."""

import math
import os
import time
from typing import Self

import httpx2

from ..models import RecommendationError

DIMENSIONS = 1024
DEFAULT_CHAT_MODEL = "exaone-4.0-32b"
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
_TRANSIENT_HTTP = {408, 429, 500, 502, 503, 504}
_MAX_ATTEMPTS = 3


def _parse_embedding(response: httpx2.Response) -> list[float]:
    try:
        rows = response.json()["data"]
        if not isinstance(rows, list) or len(rows) != 1:
            raise RecommendationError("embed", "unexpected_embedding_count")
        row = rows[0]
        if not isinstance(row, dict) or row.get("index") != 0:
            raise RecommendationError("embed", "invalid_embedding_index")
        vector = row["embedding"]
        if not isinstance(vector, list) or len(vector) != DIMENSIONS:
            raise RecommendationError("embed", "unexpected_dimensions")
        if any(
            type(v) not in (int, float) or not math.isfinite(v) for v in vector
        ) or not any(v != 0 for v in vector):
            raise RecommendationError("embed", "invalid_vector")
        return [float(v) for v in vector]
    except RecommendationError:
        raise
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        raise RecommendationError("embed", "invalid_embedding_response") from exc


def _parse_completion(response: httpx2.Response) -> str:
    try:
        choices = response.json()["choices"]
        if not isinstance(choices, list) or not choices:
            raise RecommendationError("generate", "empty_choices")
        message = choices[0]["message"]
        content = message["content"]
        if not isinstance(content, str) or not content.strip():
            raise RecommendationError("generate", "empty_answer")
        return content.strip()
    except RecommendationError:
        raise
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        raise RecommendationError("generate", "invalid_completion_response") from exc


class OpenAIServiceHub:
    def __init__(
        self,
        base_url: str,
        embedding_model: str,
        chat_model: str,
        key: str,
        *,
        transport: httpx2.BaseTransport | None = None,
    ) -> None:
        try:
            url = httpx2.URL(base_url)
        except httpx2.InvalidURL as exc:
            raise RecommendationError(
                "configure", "invalid_hub_url", kind="input"
            ) from exc

        is_loopback = url.host in _LOOPBACK_HOSTS
        if (
            not url.host
            or (url.scheme != "https" and not (is_loopback and url.scheme == "http"))
            or url.userinfo
            or url.query
            or url.fragment
        ):
            raise RecommendationError("configure", "invalid_hub_url", kind="input")
        if not key.strip() or not embedding_model.strip() or not chat_model.strip():
            raise RecommendationError(
                "configure", "missing_hub_credentials_or_model", kind="input"
            )

        self.embedding_model = embedding_model
        self.chat_model = chat_model
        self._client = httpx2.Client(
            base_url=base_url.rstrip("/") + "/",
            headers={"Authorization": f"Bearer {key}"},
            timeout=httpx2.Timeout(120, connect=5),
            follow_redirects=False,
            transport=transport,
        )

    @classmethod
    def from_environment(cls) -> Self:
        return cls(
            os.getenv("HUB_BASE_URL", ""),
            os.getenv("HUB_EMBEDDING_MODEL", "").strip(),
            os.getenv("HUB_CHAT_MODEL", DEFAULT_CHAT_MODEL).strip(),
            os.getenv("HUB_API_KEY", "").strip(),
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self._client.close()

    def _post(
        self, stage: str, endpoint: str, payload: dict[str, object]
    ) -> httpx2.Response:
        for attempt in range(1, _MAX_ATTEMPTS + 1):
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
                raise RecommendationError(stage, reason, status=status) from cause
            time.sleep(float(2 ** (attempt - 1)))
        raise AssertionError("Retry loop exhausted")

    def embed_query(self, text: str) -> list[float]:
        response = self._post(
            "embed", "embeddings", {"model": self.embedding_model, "input": [text]}
        )
        return _parse_embedding(response)

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        response = self._post(
            "generate",
            "chat/completions",
            {
                "model": self.chat_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
        )
        return _parse_completion(response)
