"""Open AI Service Hub Judge adapter for Completeness and Validity evaluation."""

import json
import os
import re
import time
from collections.abc import Sequence
from typing import Self

import httpx2

from ...knowledge import KnowledgeUnit
from ...understanding.adapters.openai_service_hub import RequestPacer
from ...understanding.models import TokenUsage, UnderstandingClaim
from ..models import EvaluationError
from .models import (
    JudgeRowVerdict,
    MetricEvaluationResult,
    UnderstandingJudgeConfig,
)

DEFAULT_REQUEST_DELAY_SECONDS = 6.0

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
_TRANSIENT_HTTP = {408, 429, 500, 502, 503, 504}
_MAX_ATTEMPTS = 3
_FENCE_PATTERN = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


def _strip_code_fence(content: str) -> str:
    stripped = content.strip()
    matched = _FENCE_PATTERN.match(stripped)
    if matched:
        return matched.group(1).strip()
    return stripped


def _parse_int_or_none(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


_PLACEHOLDER_PATTERN = re.compile(r"\{(rubric|instructions|data)\}")


def _render_template(
    template: str, *, rubric: str, instructions: str, data_json: str
) -> str:
    replacements = {
        "rubric": rubric,
        "instructions": instructions,
        "data": data_json,
    }
    return _PLACEHOLDER_PATTERN.sub(
        lambda match: replacements[match.group(1)], template
    )


def _instructions(instructions: str, claims: Sequence[UnderstandingClaim]) -> str:
    if not any(c.unit is not None for c in claims):
        return instructions
    return instructions + (
        " 같은 unit은 한 요구에 관한 연결된 주장이다. 각 id의 statement와 구조화된 필드를 함께 판정한다."
        " aspect는 조건의 역할이다. explicit + required의 conditions만 필수이며 preference는 선호, "
        "means는 수단, inquiry는 적절성 문의, permission은 허용이다. signals는 검색 단서로 "
        "inferred는 해석 후보이고 avoidance는 피할 대상이다. reference.policy는 포함(include), "
        "제외(exclude), 미지정(neutral)이다. question은 추천 전 추가 질문 요청이다."
        " 문장이 맞아도 실제 조건의 값·강도·방향·대상이나 해석의 확실성이 구조화된 값과 충돌하면 "
        "관련 항목은 0으로 판정한다. 원문 인용이나 지식 ID 자체만으로 의미 반영을 인정하지 않는다."
    )


def build_completeness_prompt(
    config: UnderstandingJudgeConfig,
    *,
    rubric: str,
    required: Sequence[str],
    claims: Sequence[UnderstandingClaim],
) -> str:
    """Build the Completeness Judge prompt strictly without the raw user query."""
    field_values: dict[str, object] = {
        "required": [
            {"id": idx, "text": text} for idx, text in enumerate(required, start=1)
        ],
        "claims": [claim.to_completeness_claim() for claim in claims],
    }
    data = {field: field_values[field] for field in config.completeness.input_fields}
    return _render_template(
        config.template,
        rubric=rubric,
        instructions=_instructions(config.completeness.instructions, claims),
        data_json=json.dumps(data, ensure_ascii=False, indent=2),
    )


def build_validity_prompt(
    config: UnderstandingJudgeConfig,
    *,
    rubric: str,
    query: str,
    claims: Sequence[UnderstandingClaim],
    knowledge_units: Sequence[KnowledgeUnit],
) -> str:
    """Build the Validity Judge prompt with query, claims (with reasoning), and knowledge."""
    field_values: dict[str, object] = {
        "query": query,
        "claims": [claim.to_validity_claim() for claim in claims],
        "knowledge": [unit.to_judge_dict() for unit in knowledge_units],
    }
    data = {field: field_values[field] for field in config.validity.input_fields}
    return _render_template(
        config.template,
        rubric=rubric,
        instructions=_instructions(config.validity.instructions, claims),
        data_json=json.dumps(data, ensure_ascii=False, indent=2),
    )


def parse_and_validate_judge_rows(
    raw_content: str, *, expected_ids: Sequence[int]
) -> tuple[JudgeRowVerdict, ...]:
    """Validate that judge JSON contains exact 1-to-1 rows for expected_ids with 0/1 verdicts."""
    cleaned = _strip_code_fence(raw_content)
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise EvaluationError(
            "judge_parse",
            "invalid_json",
            kind="external_dependency",
            detail=f"line={exc.lineno}, col={exc.colno}",
        ) from exc

    if not isinstance(payload, dict):
        raise EvaluationError(
            "judge_parse", "invalid_json_root", kind="external_dependency"
        )

    rows = payload.get("rows")
    if not isinstance(rows, list):
        raise EvaluationError(
            "judge_parse", "missing_or_invalid_rows", kind="external_dependency"
        )

    expected_set = set(expected_ids)
    verdicts_by_id: dict[int, JudgeRowVerdict] = {}
    duplicates: list[int] = []
    unexpected: list[int] = []

    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise EvaluationError(
                "judge_validate",
                "invalid_row_entry",
                kind="external_dependency",
                detail=f"index={index}",
            )

        raw_id = row.get("id")
        if not isinstance(raw_id, int) or isinstance(raw_id, bool):
            raise EvaluationError(
                "judge_validate",
                "invalid_row_id",
                kind="external_dependency",
                detail=f"index={index}, id={raw_id!r}",
            )

        raw_verdict = row.get("verdict")
        if (
            not isinstance(raw_verdict, int)
            or isinstance(raw_verdict, bool)
            or raw_verdict not in (0, 1)
        ):
            raise EvaluationError(
                "judge_validate",
                "invalid_verdict_value",
                kind="external_dependency",
                detail=f"id={raw_id}, verdict={raw_verdict!r}",
            )

        raw_reason = row.get("reason")
        if not isinstance(raw_reason, str) or not raw_reason.strip():
            raise EvaluationError(
                "judge_validate",
                "empty_verdict_reason",
                kind="external_dependency",
                detail=f"id={raw_id}",
            )

        if raw_id not in expected_set:
            unexpected.append(raw_id)
            continue
        if raw_id in verdicts_by_id:
            duplicates.append(raw_id)
            continue

        verdicts_by_id[raw_id] = JudgeRowVerdict(
            id=raw_id,
            verdict=raw_verdict,
            reason=" ".join(raw_reason.split()),
        )

    if duplicates:
        raise EvaluationError(
            "judge_validate",
            "duplicate_verdict_ids",
            kind="external_dependency",
            detail=f"duplicates={sorted(set(duplicates))}",
        )

    missing = sorted(expected_set - set(verdicts_by_id.keys()))
    if missing and unexpected:
        raise EvaluationError(
            "judge_validate",
            "verdict_id_mismatch",
            kind="external_dependency",
            detail=f"missing={missing}, unexpected={sorted(set(unexpected))}",
        )
    if missing:
        raise EvaluationError(
            "judge_validate",
            "missing_verdict_ids",
            kind="external_dependency",
            detail=f"missing={missing}",
        )
    if unexpected:
        raise EvaluationError(
            "judge_validate",
            "unexpected_verdict_ids",
            kind="external_dependency",
            detail=f"unexpected={sorted(set(unexpected))}",
        )

    return tuple(verdicts_by_id[row_id] for row_id in expected_ids)


def _parse_completion(response: httpx2.Response) -> tuple[str, TokenUsage | None]:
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
        return content, usage
    except EvaluationError:
        raise
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        raise EvaluationError(
            "judge_llm", "invalid_completion_response", kind="external_dependency"
        ) from exc


class OpenAIServiceHubUnderstandingJudge:
    """DeepSeek V4 Flash Judge over Open AI Service Hub following the fixed judge spec."""

    def __init__(
        self,
        base_url: str,
        key: str,
        judge_config: UnderstandingJudgeConfig,
        *,
        request_delay_seconds: float = DEFAULT_REQUEST_DELAY_SECONDS,
        pacer: RequestPacer | None = None,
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
        if not key.strip():
            raise EvaluationError("configure", "missing_hub_credentials", kind="input")
        if request_delay_seconds < 0:
            raise EvaluationError("configure", "invalid_request_delay", kind="input")

        self._config = judge_config
        self.request_delay_seconds = (
            pacer.min_interval_seconds if pacer is not None else request_delay_seconds
        )
        self._pacer = (
            pacer if pacer is not None else RequestPacer(request_delay_seconds)
        )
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
        judge_config: UnderstandingJudgeConfig,
        *,
        request_delay_seconds: float = DEFAULT_REQUEST_DELAY_SECONDS,
        pacer: RequestPacer | None = None,
        transport: httpx2.BaseTransport | None = None,
    ) -> Self:
        return cls(
            os.getenv("HUB_BASE_URL", ""),
            os.getenv("HUB_API_KEY", "").strip(),
            judge_config,
            request_delay_seconds=request_delay_seconds,
            pacer=pacer,
            transport=transport,
        )

    @property
    def config(self) -> UnderstandingJudgeConfig:
        return self._config

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self._client.close()

    def _post_completion(self, prompt: str) -> tuple[str, TokenUsage | None, int]:
        payload: dict[str, object] = {
            "model": self._config.model,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"},
            "temperature": self._config.temperature,
            "max_tokens": self._config.max_tokens,
        }
        effort = self._config.reasoning_effort.strip().lower()
        if effort and effort != "none":
            payload["reasoning_effort"] = effort

        for attempt in range(1, _MAX_ATTEMPTS + 1):
            self._pacer.wait()
            status: int | None = None
            cause: Exception | None = None
            retryable = False
            try:
                response = self._client.post("chat/completions", json=payload)
                status = response.status_code
                if response.is_success:
                    content, usage = _parse_completion(response)
                    return content, usage, attempt
                retryable = status in _TRANSIENT_HTTP
                reason = "http_error"
            except EvaluationError as exc:
                raise EvaluationError(
                    exc.stage,
                    exc.reason,
                    kind=exc.kind,
                    detail=f"calls={attempt}"
                    + (f", {exc.detail}" if exc.detail else ""),
                    status=exc.status,
                ) from exc
            except httpx2.TransportError as exc:
                cause = exc
                reason = type(exc).__name__
                retryable = True

            if not retryable or attempt == _MAX_ATTEMPTS:
                raise EvaluationError(
                    "judge_llm",
                    reason,
                    kind="external_dependency",
                    detail=f"model={self._config.model}, status={status}, calls={attempt}",
                    status=status,
                ) from cause
            time.sleep(float(2 ** (attempt - 1)))
        raise AssertionError("Retry loop exhausted")

    def _run_judge(
        self, prompt: str, *, expected_ids: Sequence[int]
    ) -> MetricEvaluationResult:
        usage: TokenUsage | None = None
        calls = 0
        try:
            content, usage, calls = self._post_completion(prompt)
            verdicts = parse_and_validate_judge_rows(content, expected_ids=expected_ids)
        except EvaluationError as exc:
            parsed_calls = calls
            if parsed_calls == 0 and exc.detail and "calls=" in exc.detail:
                match = re.search(r"calls=(\d+)", exc.detail)
                if match:
                    parsed_calls = int(match.group(1))
            return MetricEvaluationResult(
                status="failed",
                score=None,
                verdicts=(),
                expected_count=len(expected_ids),
                llm_calls=parsed_calls,
                usage=usage,
                error_stage=exc.stage,
                error_reason=exc.reason,
                error_status=exc.status,
                detail=exc.detail,
            )

        score = sum(v.verdict for v in verdicts) / len(verdicts)
        return MetricEvaluationResult(
            status="scored",
            score=score,
            verdicts=verdicts,
            expected_count=len(expected_ids),
            llm_calls=calls,
            usage=usage,
        )

    def evaluate_completeness(
        self,
        *,
        rubric: str,
        required: Sequence[str],
        claims: Sequence[UnderstandingClaim],
    ) -> MetricEvaluationResult:
        if not required:
            return MetricEvaluationResult(
                status="unscoreable",
                score=None,
                verdicts=(),
                expected_count=0,
                llm_calls=0,
                error_stage="validate_input",
                error_reason="no_required_items",
            )
        if not claims:
            zero_verdicts = tuple(
                JudgeRowVerdict(
                    id=idx,
                    verdict=0,
                    reason="시스템이 추출한 독립 주장이 없어 필수 이해 항목이 반영되지 않았습니다.",
                )
                for idx in range(1, len(required) + 1)
            )
            return MetricEvaluationResult(
                status="scored",
                score=0.0,
                verdicts=zero_verdicts,
                expected_count=len(required),
                llm_calls=0,
            )
        prompt = build_completeness_prompt(
            self._config, rubric=rubric, required=required, claims=claims
        )
        expected_ids = tuple(range(1, len(required) + 1))
        return self._run_judge(prompt, expected_ids=expected_ids)

    def evaluate_validity(
        self,
        *,
        rubric: str,
        query: str,
        claims: Sequence[UnderstandingClaim],
        knowledge_units: Sequence[KnowledgeUnit],
    ) -> MetricEvaluationResult:
        if not claims:
            return MetricEvaluationResult(
                status="unscoreable",
                score=None,
                verdicts=(),
                expected_count=0,
                llm_calls=0,
                error_stage="validate_input",
                error_reason="no_claims_to_evaluate",
            )
        prompt = build_validity_prompt(
            self._config,
            rubric=rubric,
            query=query,
            claims=claims,
            knowledge_units=knowledge_units,
        )
        expected_ids = tuple(claim.id for claim in claims)
        return self._run_judge(prompt, expected_ids=expected_ids)
