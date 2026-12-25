"""OpenAI-compatible batch embedding adapter for the Open AI Service Hub."""

import math
import os
import time
from typing import Self

import httpx2

from ..ports import IndexFailure

DIMENSIONS = 1024
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
_TRANSIENT_HTTP = {408, 429, 500, 502, 503, 504}
_MAX_ATTEMPTS = 3


def _parse_vectors(response: httpx2.Response, expected_count: int) -> list[list[float]]:
    try:
        rows = response.json()["data"]
        if not isinstance(rows, list) or len(rows) != expected_count:
            raise IndexFailure("embed", "unexpected_embedding_count")

        ordered: list[list[float] | None] = [None] * expected_count
        for row in rows:
            if not isinstance(row, dict):
                raise IndexFailure("embed", "invalid_embedding_response")
            idx = row.get("index")
            if (
                type(idx) is not int
                or not (0 <= idx < expected_count)
                or ordered[idx] is not None
            ):
                raise IndexFailure("embed", "invalid_embedding_index")

            vector = row["embedding"]
            if not isinstance(vector, list) or len(vector) != DIMENSIONS:
                raise IndexFailure("embed", "unexpected_dimensions")
            if any(
                type(v) not in (int, float) or not math.isfinite(v) for v in vector
            ) or not any(v != 0 for v in vector):
                raise IndexFailure("embed", "invalid_vector")
            ordered[idx] = [float(v) for v in vector]

        return [vector for vector in ordered if vector is not None]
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

        is_loopback = url.host in _LOOPBACK_HOSTS
        if (
            not url.host
            or (url.scheme != "https" and not (is_loopback and url.scheme == "http"))
            or url.userinfo
            or url.query
            or url.fragment
        ):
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

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            raise IndexFailure("embed", "empty_batch", kind="data")

        for attempt in range(1, _MAX_ATTEMPTS + 1):
            status: int | None = None
            cause: Exception | None = None
            retryable = False
            try:
                response = self._client.post(
                    "embeddings", json={"model": self.model, "input": texts}
                )
                status = response.status_code
                if response.is_success:
                    return _parse_vectors(response, len(texts))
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
