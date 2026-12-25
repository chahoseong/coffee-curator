"""OpenAI-compatible embedding adapter for the Open AI Service Hub."""

import math
import os
import time
from typing import Self

import httpx2

from ..ports import IndexFailure

DIMENSIONS = 1024
_TRANSIENT_HTTP = {408, 429, 500, 502, 503, 504}
_MAX_ATTEMPTS = 3


def _parse_vector(response: httpx2.Response) -> list[float]:
    try:
        rows = response.json()["data"]
        if not isinstance(rows, list) or len(rows) != 1 or rows[0].get("index", 0) != 0:
            raise IndexFailure("embed", "unexpected_embedding_count_or_index")
        vector = rows[0]["embedding"]
        if not isinstance(vector, list) or len(vector) != DIMENSIONS:
            raise IndexFailure("embed", "unexpected_dimensions")
        if any(
            type(v) not in (int, float) or not math.isfinite(v) for v in vector
        ) or not any(v != 0 for v in vector):
            raise IndexFailure("embed", "invalid_vector")
        return [float(v) for v in vector]
    except IndexFailure:
        raise
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        raise IndexFailure("embed", "invalid_embedding_response") from exc


class OpenAIServiceHub:
    def __init__(
        self,
        base_url: str,
        model: str,
        key: str,
        *,
        transport: httpx2.BaseTransport | None = None,
    ) -> None:
        try:
            url = httpx2.URL(base_url)
        except httpx2.InvalidURL as exc:
            raise IndexFailure("configure", "invalid_hub_url", kind="input") from exc
        if not url.host or url.scheme not in {"http", "https"} or url.userinfo:
            raise IndexFailure("configure", "invalid_hub_url", kind="input")
        if not key.strip() or not model.strip():
            raise IndexFailure(
                "configure", "missing_hub_credentials_or_model", kind="input"
            )
        self.model = model
        self._client = httpx2.Client(
            base_url=base_url.rstrip("/") + "/",
            headers={"Authorization": f"Bearer {key}"},
            timeout=httpx2.Timeout(60, connect=5),
            follow_redirects=False,
            transport=transport,
        )

    @classmethod
    def from_environment(cls) -> Self:
        return cls(
            os.getenv("HUB_BASE_URL", ""),
            os.getenv("HUB_EMBEDDING_MODEL", "").strip(),
            os.getenv("HUB_API_KEY", "").strip(),
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self._client.close()

    def embed(self, text: str) -> list[float]:
        for attempt in range(1, _MAX_ATTEMPTS + 1):
            status: int | None = None
            cause: Exception | None = None
            retryable = False
            try:
                response = self._client.post(
                    "embeddings", json={"model": self.model, "input": text}
                )
                status = response.status_code
                if response.is_success:
                    return _parse_vector(response)
                retryable = status in _TRANSIENT_HTTP
                reason = "http_error"
            except IndexFailure:
                raise
            except httpx2.TransportError as exc:
                cause = exc
                reason = type(exc).__name__
                retryable = True

            if not retryable or attempt == _MAX_ATTEMPTS:
                raise IndexFailure("embed", reason, status=status) from cause
            time.sleep(float(2 ** (attempt - 1)))
        raise AssertionError("Retry loop exhausted")
