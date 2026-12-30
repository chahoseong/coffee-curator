"""Open AI Service Hub adapter for user request understanding."""

import os
import time
from collections.abc import Callable
from typing import Self

import httpx2

from ..models import ModelResponse, TokenUsage, UnderstandingError

DEFAULT_UNDERSTANDING_MODEL = "exaone-4.0-32b"
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = 4096

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
_TRANSIENT_HTTP = {408, 429, 500, 502, 503, 504}
_MAX_ATTEMPTS = 3


class RequestPacer:
    """Enforces a minimum start-to-start interval across shared API calls."""

    def __init__(
        self,
        min_interval_seconds: float,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if min_interval_seconds < 0:
            raise ValueError("min_interval_seconds must be >= 0")
        self.min_interval_seconds = min_interval_seconds
        self._clock = clock
        self._sleep = sleep
        self._last_request_at: float | None = None

    def wait(self) -> None:
        if self.min_interval_seconds > 0 and self._last_request_at is not None:
            elapsed = self._clock() - self._last_request_at
            remaining = self.min_interval_seconds - elapsed
            if remaining > 0:
                self._sleep(remaining)
        self._last_request_at = self._clock()


def _parse_int_or_none(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _parse_completion(response: httpx2.Response) -> ModelResponse:
    try:
        body = response.json()
        choices = body["choices"]
        if not isinstance(choices, list) or not choices:
            raise UnderstandingError("understand_llm", "empty_choices")
        choice = choices[0]
        finish_reason = choice.get("finish_reason")
        message = choice["message"]
        content = message.get("content")
        if finish_reason == "length" and (
            not isinstance(content, str) or not content.strip()
        ):
            raise UnderstandingError("understand_llm", "max_tokens_exhausted")
        if not isinstance(content, str) or not content.strip():
            raise UnderstandingError("understand_llm", "empty_completion_content")
        if finish_reason == "length":
            raise UnderstandingError("understand_llm", "truncated_completion")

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
    except UnderstandingError:
        raise
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        raise UnderstandingError(
            "understand_llm", "invalid_completion_response"
        ) from exc


class OpenAIServiceHub:
    """OpenAI-compatible Hub client implementing RequestUnderstandingModel."""

    def __init__(
        self,
        base_url: str,
        model: str,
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
            raise UnderstandingError(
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
            raise UnderstandingError("configure", "invalid_hub_url", kind="input")
        if not key.strip() or not model.strip():
            raise UnderstandingError(
                "configure", "missing_hub_credentials_or_model", kind="input"
            )
        if max_tokens < 1:
            raise UnderstandingError("configure", "invalid_max_tokens", kind="input")
        if request_delay_seconds < 0:
            raise UnderstandingError("configure", "invalid_request_delay", kind="input")

        self._model_name = model.strip()
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.reasoning_effort = (
            reasoning_effort.strip().lower()
            if reasoning_effort and reasoning_effort.strip()
            else None
        )
        self.request_delay_seconds = (
            pacer.min_interval_seconds if pacer is not None else request_delay_seconds
        )
        self._pacer = (
            pacer if pacer is not None else RequestPacer(request_delay_seconds)
        )
        self.call_count: int = 0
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
            else os.getenv("HUB_UNDERSTANDING_MODEL", "").strip()
            or os.getenv("HUB_CHAT_MODEL", DEFAULT_UNDERSTANDING_MODEL).strip()
        )
        return cls(
            os.getenv("HUB_BASE_URL", ""),
            chosen_model,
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

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self._client.close()

    def understand(self, system_prompt: str, user_prompt: str) -> ModelResponse:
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

        for attempt in range(1, _MAX_ATTEMPTS + 1):
            self._pacer.wait()
            self.call_count += 1
            status: int | None = None
            cause: Exception | None = None
            retryable = False
            try:
                response = self._client.post("chat/completions", json=payload)
                status = response.status_code
                if response.is_success:
                    return _parse_completion(response)
                retryable = status in _TRANSIENT_HTTP
                reason = "http_error"
            except UnderstandingError:
                raise
            except httpx2.TransportError as exc:
                cause = exc
                reason = type(exc).__name__
                retryable = True

            if not retryable or attempt == _MAX_ATTEMPTS:
                raise UnderstandingError(
                    "understand_llm",
                    reason,
                    kind="external_dependency",
                    detail=f"model={self._model_name}, status={status}",
                    status=status,
                ) from cause
            time.sleep(float(2 ** (attempt - 1)))
        raise AssertionError("Retry loop exhausted")
