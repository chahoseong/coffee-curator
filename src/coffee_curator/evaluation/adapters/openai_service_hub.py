"""Open AI Service Hub adapter for Ragas collections.Faithfulness (Solar Open 100B)."""

import asyncio
import math
import os
import re
import time
import warnings
from collections.abc import Sequence
from typing import Any, Self, TypeVar

import httpx2
from pydantic import BaseModel, ValidationError

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=r"`langchain-community` is being sunset",
        category=DeprecationWarning,
    )
    from ragas.llms.base import InstructorBaseRagasLLM

from ..models import EvaluationError, FaithfulnessEvalOutput, StatementVerdict

DEFAULT_JUDGE_MODEL = "solar-open-100b"
DEFAULT_REASONING_EFFORT = "low"
DEFAULT_MAX_TOKENS = 8192
DEFAULT_REQUEST_DELAY_SECONDS = 0.5

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
_TRANSIENT_HTTP = {408, 429, 500, 502, 503, 504}
_MAX_ATTEMPTS = 3
_FENCE_PATTERN = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)

_ModelT = TypeVar("_ModelT", bound=BaseModel)


def _extract_json_text(content: str) -> str:
    stripped = content.strip()
    matched = _FENCE_PATTERN.match(stripped)
    if matched:
        return matched.group(1).strip()
    return stripped


class _HubRagasLLM(InstructorBaseRagasLLM):
    """httpx2-backed InstructorBaseRagasLLM handling Hub HTTP transport and JSON parsing."""

    def __init__(
        self,
        base_url: str,
        model: str,
        key: str,
        *,
        reasoning_effort: str = DEFAULT_REASONING_EFFORT,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = 0.0,
        request_delay_seconds: float = DEFAULT_REQUEST_DELAY_SECONDS,
        timeout_seconds: float = 120.0,
        transport: httpx2.BaseTransport | None = None,
    ) -> None:
        try:
            url = httpx2.URL(base_url)
        except httpx2.InvalidURL as exc:
            raise EvaluationError("configure", "invalid_hub_url", kind="input") from exc

        is_loopback = url.host in _LOOPBACK_HOSTS
        if (
            not url.host
            or (url.scheme != "https" and not (is_loopback and url.scheme == "http"))
            or url.userinfo
            or url.query
            or url.fragment
        ):
            raise EvaluationError("configure", "invalid_hub_url", kind="input")
        if not key.strip() or not model.strip():
            raise EvaluationError(
                "configure", "missing_hub_credentials_or_model", kind="input"
            )
        if max_tokens < 1:
            raise EvaluationError("configure", "invalid_max_tokens", kind="input")
        if request_delay_seconds < 0:
            raise EvaluationError("configure", "invalid_request_delay", kind="input")

        self.model = model.strip()
        self.reasoning_effort = reasoning_effort.strip().lower()
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.request_delay_seconds = request_delay_seconds
        self._last_request_at: float | None = None
        self._client = httpx2.Client(
            base_url=base_url.rstrip("/") + "/",
            headers={"Authorization": f"Bearer {key}"},
            timeout=httpx2.Timeout(timeout_seconds, connect=10),
            follow_redirects=False,
            transport=transport,
        )
        self.call_count: int = 0

    def close(self) -> None:
        self._client.close()

    def reset_call_count(self) -> None:
        self.call_count = 0

    def _pace(self) -> None:
        if self.request_delay_seconds <= 0 or self._last_request_at is None:
            return
        elapsed = time.monotonic() - self._last_request_at
        remaining = self.request_delay_seconds - elapsed
        if remaining > 0:
            time.sleep(remaining)

    def _post_completion(self, prompt: str) -> str:
        payload: dict[str, object] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"},
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.reasoning_effort and self.reasoning_effort != "none":
            payload["reasoning_effort"] = self.reasoning_effort

        for attempt in range(1, _MAX_ATTEMPTS + 1):
            self._pace()
            self._last_request_at = time.monotonic()
            self.call_count += 1
            status: int | None = None
            cause: Exception | None = None
            retryable = False
            try:
                response = self._client.post("chat/completions", json=payload)
                status = response.status_code
                if response.is_success:
                    return _parse_completion_content(response)
                retryable = status in _TRANSIENT_HTTP
                reason = "http_error"
            except EvaluationError:
                raise
            except httpx2.TransportError as exc:
                cause = exc
                reason = type(exc).__name__
                retryable = True

            if not retryable or attempt == _MAX_ATTEMPTS:
                raise EvaluationError(
                    "judge_llm",
                    reason,
                    kind="external_dependency",
                    detail=f"model={self.model}, status={status}",
                    status=status,
                ) from cause
            time.sleep(float(2 ** (attempt - 1)))
        raise AssertionError("Retry loop exhausted")

    def generate(self, prompt: str, response_model: type[_ModelT]) -> _ModelT:
        raw_content = self._post_completion(prompt)
        cleaned = _extract_json_text(raw_content)
        try:
            return response_model.model_validate_json(cleaned)
        except ValidationError as exc:
            raise EvaluationError(
                "judge_parse",
                "invalid_structured_output",
                kind="external_dependency",
                detail=f"schema={response_model.__name__}",
            ) from exc

    async def agenerate(self, prompt: str, response_model: type[_ModelT]) -> _ModelT:
        return self.generate(prompt, response_model)


def _parse_completion_content(response: httpx2.Response) -> str:
    try:
        body = response.json()
        choices = body["choices"]
        if not isinstance(choices, list) or not choices:
            raise EvaluationError(
                "judge_llm", "empty_choices", kind="external_dependency"
            )
        choice = choices[0]
        finish_reason = choice.get("finish_reason")
        content = choice["message"].get("content")
        if finish_reason == "length" and (
            not isinstance(content, str) or not content.strip()
        ):
            raise EvaluationError(
                "judge_llm", "max_tokens_exhausted", kind="external_dependency"
            )
        if not isinstance(content, str) or not content.strip():
            raise EvaluationError(
                "judge_llm", "empty_completion_content", kind="external_dependency"
            )
        if finish_reason == "length":
            raise EvaluationError(
                "judge_llm", "truncated_completion", kind="external_dependency"
            )
        return content
    except EvaluationError:
        raise
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        raise EvaluationError(
            "judge_llm", "invalid_completion_response", kind="external_dependency"
        ) from exc


class _RecordingLLMProxy(InstructorBaseRagasLLM):
    """Single-responsibility decorator capturing Ragas Faithfulness intermediate outputs."""

    def __init__(self, inner: InstructorBaseRagasLLM) -> None:
        self._inner = inner
        self.captured_statements: list[str] | None = None
        self.captured_verdicts: list[StatementVerdict] | None = None
        self.call_count: int = 0

    def _record(self, parsed: Any) -> None:
        class_name = type(parsed).__name__
        if class_name == "StatementGeneratorOutput":
            raw = getattr(parsed, "statements", None)
            if isinstance(raw, list):
                self.captured_statements = [str(item) for item in raw]
        elif class_name == "NLIStatementOutput":
            raw = getattr(parsed, "statements", None)
            if isinstance(raw, list):
                self.captured_verdicts = [
                    StatementVerdict(
                        statement=str(getattr(entry, "statement", "")),
                        verdict=int(getattr(entry, "verdict", 0)),
                        reason=str(getattr(entry, "reason", "")),
                    )
                    for entry in raw
                ]

    def generate(self, prompt: str, response_model: type[_ModelT]) -> _ModelT:
        self.call_count += 1
        result = self._inner.generate(prompt, response_model)
        self._record(result)
        return result

    async def agenerate(self, prompt: str, response_model: type[_ModelT]) -> _ModelT:
        self.call_count += 1
        result = await self._inner.agenerate(prompt, response_model)
        self._record(result)
        return result


class RagasFaithfulnessJudge:
    """FaithfulnessJudge running Ragas collections.Faithfulness over Open AI Service Hub."""

    def __init__(
        self,
        llm: InstructorBaseRagasLLM,
        *,
        model_name: str,
        reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    ) -> None:
        self._llm = llm
        self._model_name = model_name
        self._reasoning_effort = reasoning_effort

    @classmethod
    def from_environment(
        cls,
        *,
        model: str | None = None,
        reasoning_effort: str = DEFAULT_REASONING_EFFORT,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        request_delay_seconds: float = DEFAULT_REQUEST_DELAY_SECONDS,
        transport: httpx2.BaseTransport | None = None,
    ) -> Self:
        chosen_model = (
            model.strip()
            if model is not None
            else os.getenv("HUB_JUDGE_MODEL", DEFAULT_JUDGE_MODEL).strip()
        )
        llm = _HubRagasLLM(
            os.getenv("HUB_BASE_URL", ""),
            chosen_model,
            os.getenv("HUB_API_KEY", "").strip(),
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
            request_delay_seconds=request_delay_seconds,
            transport=transport,
        )
        return cls(llm, model_name=chosen_model, reasoning_effort=reasoning_effort)

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def reasoning_effort(self) -> str:
        return self._reasoning_effort

    @property
    def max_tokens(self) -> int | None:
        val = getattr(self._llm, "max_tokens", None)
        return val if isinstance(val, int) else None

    @property
    def last_call_count(self) -> int:
        count = getattr(self._llm, "call_count", 0)
        return count if isinstance(count, int) else 0

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        close = getattr(self._llm, "close", None)
        if callable(close):
            close()

    def _resolve_calls(self, recorder: _RecordingLLMProxy) -> int:
        http_calls = getattr(self._llm, "call_count", None)
        return http_calls if isinstance(http_calls, int) else recorder.call_count

    def evaluate(
        self,
        *,
        user_input: str,
        response: str,
        retrieved_contexts: Sequence[str],
    ) -> FaithfulnessEvalOutput:
        os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
        from ragas.metrics.collections import Faithfulness

        reset = getattr(self._llm, "reset_call_count", None)
        if callable(reset):
            reset()
        recorder = _RecordingLLMProxy(self._llm)
        metric = Faithfulness(llm=recorder)
        try:
            result = asyncio.run(
                metric.ascore(
                    user_input=user_input,
                    response=response,
                    retrieved_contexts=list(retrieved_contexts),
                )
            )
        except EvaluationError as exc:
            return FaithfulnessEvalOutput(
                score=None,
                statements=tuple(recorder.captured_statements or ()),
                verdicts=tuple(recorder.captured_verdicts or ()),
                llm_calls=self._resolve_calls(recorder),
                error_stage=exc.stage,
                error_reason=exc.reason,
                error_status=exc.status,
            )

        raw_score = float(result.value)
        statements = tuple(recorder.captured_statements or ())
        verdicts = tuple(recorder.captured_verdicts or ())
        calls = self._resolve_calls(recorder)

        if not statements:
            return FaithfulnessEvalOutput(
                score=None,
                statements=(),
                verdicts=verdicts,
                llm_calls=calls,
                unscoreable_reason="no_statements_extracted",
            )

        return FaithfulnessEvalOutput(
            score=None if math.isnan(raw_score) else raw_score,
            statements=statements,
            verdicts=verdicts,
            llm_calls=calls,
        )
