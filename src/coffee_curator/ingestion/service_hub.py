"""OpenAI-compatible embedding endpoint of the Open AI Service Hub."""

import math
import os
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Self

import httpx

from .ports import IndexFailure

DIMENSIONS = 1024
_TRANSIENT = {408, 429, 500, 502, 503, 504}
_MAX_ATTEMPTS = 3
_WAIT_BUDGET = 30


def _retry_after(value: str | None) -> float:
    if not value:
        return 0
    if value.isascii() and value.isdecimal():
        return float(value) if len(value) <= 9 else math.inf
    try:
        date = parsedate_to_datetime(value)
        if date.tzinfo is not None:
            return max(0, (date - datetime.now(UTC)).total_seconds())
    except ValueError, TypeError, OverflowError:
        pass
    return 0


def _vector(response: httpx.Response) -> list[float]:
    try:
        rows = response.json()["data"]
        if not isinstance(rows, list) or len(rows) != 1 or rows[0].get("index", 0) != 0:
            raise IndexFailure("embed", "unexpected_embedding_count_or_index")
        vector = rows[0]["embedding"]
        if not isinstance(vector, list) or len(vector) != DIMENSIONS:
            raise IndexFailure("embed", "unexpected_dimensions")
        if any(
            type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 3.4e38
            for v in vector
        ) or not any(abs(v) >= 1.4e-45 for v in vector):
            raise IndexFailure("embed", "invalid_vector")
        return [float(v) for v in vector]
    except (
        AttributeError,
        IndexError,
        KeyError,
        TypeError,
        OverflowError,
        ValueError,
    ) as exc:
        raise IndexFailure("embed", "invalid_embedding_response") from exc


class Hub:
    def __init__(
        self,
        base_url: str,
        model: str,
        key: str,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        try:
            url = httpx.URL(base_url)
        except httpx.InvalidURL as exc:
            raise IndexFailure("configure", "invalid_hub_url", kind="input") from exc
        local = url.host in {"127.0.0.1", "localhost", "::1"}
        if (
            not url.host
            or (url.scheme != "https" and not (local and url.scheme == "http"))
            or url.userinfo
            or url.query
            or url.fragment
        ):
            raise IndexFailure("configure", "invalid_hub_url", kind="input")
        if not key or not key.isascii() or not key.isprintable() or not model.strip():
            raise IndexFailure(
                "configure", "missing_or_invalid_hub_credentials_or_model", kind="input"
            )
        self.model = model
        self._client = httpx.Client(
            base_url=base_url.rstrip("/") + "/",
            headers={"Authorization": "Bearer " + key},
            timeout=httpx.Timeout(60, connect=5),
            trust_env=False,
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
        waited = 0.0
        for attempt in range(1, _MAX_ATTEMPTS + 1):
            status = None
            delay = float(2 ** (attempt - 1))
            cause: Exception | None = None
            try:
                response = self._client.post(
                    "embeddings", json={"model": self.model, "input": text}
                )
                status = response.status_code
                if response.is_success:
                    return _vector(response)
                retryable = status in _TRANSIENT
                delay = max(delay, _retry_after(response.headers.get("Retry-After")))
                reason = "http_error"
            except IndexFailure as error:
                error.attempts = attempt
                raise
            except httpx.TransportError as exc:
                cause = exc
                reason = type(exc).__name__
                retryable = isinstance(
                    exc,
                    (
                        httpx.TimeoutException,
                        httpx.NetworkError,
                        httpx.RemoteProtocolError,
                    ),
                )
            if (
                not retryable
                or attempt == _MAX_ATTEMPTS
                or waited + delay > _WAIT_BUDGET
            ):
                raise IndexFailure(
                    "embed", reason, attempts=attempt, status=status
                ) from cause
            time.sleep(delay)
            waited += delay
        raise AssertionError("Retry budget exhausted")
