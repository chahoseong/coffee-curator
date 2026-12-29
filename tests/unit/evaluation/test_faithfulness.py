"""Executable specification for Ragas Faithfulness validation, failure preservation, and Langfuse recording."""

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock
from uuid import uuid4

import httpx2
import pytest
from langfuse import Langfuse
from langfuse.api.scores.types.create_score_batch_error import CreateScoreBatchError
from langfuse.api.scores.types.create_score_batch_results import (
    CreateScoreBatchResults,
)
from langfuse.api.scores.types.create_score_request import CreateScoreRequest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from coffee_curator import cli
from coffee_curator.evaluation.adapters.openai_service_hub import (
    RagasFaithfulnessJudge,
    _HubRagasLLM,
)
from coffee_curator.evaluation.faithfulness import (
    evaluate_experiment_answers,
    validate_faithfulness_output,
)
from coffee_curator.evaluation.models import (
    EvaluationError,
    FaithfulnessEvalOutput,
    StatementVerdict,
)
from coffee_curator.recommendation.adapters.langfuse import mask_sensitive


def _hub_judge_with_responses(
    responses: list[dict[str, Any]],
    *,
    seen_payloads: list[dict[str, Any]] | None = None,
) -> RagasFaithfulnessJudge:
    queue = list(responses)

    def handler(request: httpx2.Request) -> httpx2.Response:
        payload = json.loads(request.content)
        if seen_payloads is not None:
            seen_payloads.append(payload)
        next_item = queue.pop(0)
        status = next_item.get("status", 200)
        body = next_item.get("body", {})
        return httpx2.Response(status, json=body)

    llm = _HubRagasLLM(
        "https://hub.test/v1",
        "solar-open-100b",
        "sk-secret-judge-key",
        reasoning_effort="low",
        max_tokens=8192,
        request_delay_seconds=0.0,
        transport=httpx2.MockTransport(handler),
    )
    return RagasFaithfulnessJudge(
        llm, model_name="solar-open-100b", reasoning_effort="low"
    )


def _chat_ok(content: str, *, finish_reason: str = "stop") -> dict[str, Any]:
    return {
        "status": 200,
        "body": {
            "choices": [
                {"finish_reason": finish_reason, "message": {"content": content}},
            ]
        },
    }


@pytest.mark.parametrize(
    (
        "case",
        "eval_output",
        "expected_status",
        "expected_score",
        "expected_reason",
        "expected_missing",
        "expected_unexpected",
    ),
    [
        (
            "exact_1_to_1_match",
            FaithfulnessEvalOutput(
                score=0.5,
                statements=("주장 A", "주장 B"),
                verdicts=(
                    StatementVerdict("주장 A", 1, "근거 있음"),
                    StatementVerdict("주장 B", 0, "근거 없음"),
                ),
                llm_calls=2,
            ),
            "scored",
            0.5,
            None,
            (),
            (),
        ),
        (
            "reordered_verdicts_and_whitespace_only_difference",
            FaithfulnessEvalOutput(
                score=0.5,
                statements=("주장 A", "주장   B "),
                verdicts=(
                    StatementVerdict("주장 B", 0, "근거 없음"),
                    StatementVerdict(" 주장  A", 1, "근거 있음"),
                ),
                llm_calls=2,
            ),
            "scored",
            0.5,
            None,
            (),
            (),
        ),
        (
            "duplicate_extracted_statements_with_matching_multiplicity",
            FaithfulnessEvalOutput(
                score=2 / 3,
                statements=("주장 A", "주장 A", "주장 B"),
                verdicts=(
                    StatementVerdict("주장 A", 1, "근거 1"),
                    StatementVerdict("주장 B", 0, "근거 없음"),
                    StatementVerdict("주장 A", 1, "근거 2"),
                ),
                llm_calls=2,
            ),
            "scored",
            2 / 3,
            None,
            (),
            (),
        ),
        (
            "omitted_verdict_like_q002_and_q014",
            FaithfulnessEvalOutput(
                score=1.0,
                statements=("주장 A", "주장 B"),
                verdicts=(StatementVerdict("주장 A", 1, "근거 있음"),),
                llm_calls=2,
            ),
            "failed",
            None,
            "missing_verdicts",
            ("주장 B",),
            (),
        ),
        (
            "extra_verdict_for_nonexistent_statement",
            FaithfulnessEvalOutput(
                score=0.5,
                statements=("주장 A",),
                verdicts=(
                    StatementVerdict("주장 A", 1, "근거 있음"),
                    StatementVerdict("없는 주장", 0, "근거 없음"),
                ),
                llm_calls=2,
            ),
            "failed",
            None,
            "unexpected_verdicts",
            (),
            ("없는 주장",),
        ),
        (
            "duplicate_verdict_and_missing_other_statement",
            FaithfulnessEvalOutput(
                score=1.0,
                statements=("주장 A", "주장 B"),
                verdicts=(
                    StatementVerdict("주장 A", 1, "근거 1"),
                    StatementVerdict("주장 A", 1, "근거 2"),
                ),
                llm_calls=2,
            ),
            "failed",
            None,
            "statement_verdict_mismatch",
            ("주장 B",),
            ("주장 A",),
        ),
        (
            "mutated_verdict_statement_text",
            FaithfulnessEvalOutput(
                score=1.0,
                statements=("주장 A", "주장 B"),
                verdicts=(
                    StatementVerdict("주장 A", 1, "근거 1"),
                    StatementVerdict("주장 B 변형", 1, "근거 2"),
                ),
                llm_calls=2,
            ),
            "failed",
            None,
            "statement_verdict_mismatch",
            ("주장 B",),
            ("주장 B 변형",),
        ),
        (
            "empty_extracted_statement",
            FaithfulnessEvalOutput(
                score=1.0,
                statements=("주장 A", "   "),
                verdicts=(
                    StatementVerdict("주장 A", 1, "근거 1"),
                    StatementVerdict("   ", 1, "근거 2"),
                ),
                llm_calls=2,
            ),
            "failed",
            None,
            "empty_statement",
            (),
            (),
        ),
        (
            "empty_verdict_reason",
            FaithfulnessEvalOutput(
                score=1.0,
                statements=("주장 A",),
                verdicts=(StatementVerdict("주장 A", 1, "   "),),
                llm_calls=2,
            ),
            "failed",
            None,
            "empty_verdict_reason",
            (),
            (),
        ),
        (
            "invalid_verdict_value",
            FaithfulnessEvalOutput(
                score=1.0,
                statements=("주장 A",),
                verdicts=(StatementVerdict("주장 A", 2, "근거 있음"),),
                llm_calls=2,
            ),
            "failed",
            None,
            "invalid_verdict_value",
            (),
            (),
        ),
        (
            "zero_extracted_statements_is_unscoreable",
            FaithfulnessEvalOutput(
                score=None,
                statements=(),
                verdicts=(),
                llm_calls=1,
                unscoreable_reason="no_statements_extracted",
            ),
            "unscoreable",
            None,
            "no_statements_extracted",
            (),
            (),
        ),
        (
            "all_verdicts_zero_is_valid_zero_score",
            FaithfulnessEvalOutput(
                score=0.0,
                statements=("주장 A", "주장 B"),
                verdicts=(
                    StatementVerdict("주장 A", 0, "근거 없음 1"),
                    StatementVerdict("주장 B", 0, "근거 없음 2"),
                ),
                llm_calls=2,
            ),
            "scored",
            0.0,
            None,
            (),
            (),
        ),
    ],
)
def test_validate_faithfulness_output_enforces_completeness_truth_table(
    case: str,
    eval_output: FaithfulnessEvalOutput,
    expected_status: str,
    expected_score: float | None,
    expected_reason: str | None,
    expected_missing: tuple[str, ...],
    expected_unexpected: tuple[str, ...],
) -> None:
    del case
    validated = validate_faithfulness_output(eval_output)

    assert validated.status == expected_status
    if expected_score is None:
        assert validated.score is None
    else:
        assert validated.score == pytest.approx(expected_score)
    assert validated.error_reason == expected_reason
    assert validated.missing_statements == expected_missing
    assert validated.unexpected_statements == expected_unexpected


def test_ragas_faithfulness_judge_captures_single_pass_and_preserves_statements_on_step2_failure() -> (
    None
):
    payloads: list[dict[str, Any]] = []
    stmt_json = json.dumps(
        {"statements": ["원두는 초콜릿 향이다.", "원두는 딸기 향이다."]}
    )
    nli_json = (
        "```json\n"
        + json.dumps(
            {
                "statements": [
                    {
                        "statement": "원두는 초콜릿 향이다.",
                        "reason": "컵 노트에 다크 초콜릿이 명시됨.",
                        "verdict": 1,
                    },
                    {
                        "statement": "원두는 딸기 향이다.",
                        "reason": "문맥에 딸기 언급 없음.",
                        "verdict": 0,
                    },
                ]
            },
            ensure_ascii=False,
        )
        + "\n```"
    )

    with _hub_judge_with_responses(
        [_chat_ok(stmt_json), _chat_ok(nli_json)], seen_payloads=payloads
    ) as judge:
        result = judge.evaluate(
            user_input="맛이 어때요?",
            response="초콜릿 향과 딸기 향이 납니다.",
            retrieved_contexts=["컵 노트: 다크 초콜릿"],
        )

    assert len(payloads) == 2
    assert result.llm_calls == 2
    assert payloads[0]["model"] == "solar-open-100b"
    assert payloads[0]["reasoning_effort"] == "low"
    assert payloads[0]["response_format"] == {"type": "json_object"}
    assert result.score == pytest.approx(0.5)
    assert result.statements == ("원두는 초콜릿 향이다.", "원두는 딸기 향이다.")
    assert len(result.verdicts) == 2

    # Step 2 truncated failure still preserves Step 1 extracted statements and exact call count (2)
    with _hub_judge_with_responses(
        [_chat_ok(stmt_json), _chat_ok('{"statements": [', finish_reason="length")]
    ) as judge:
        failed_step2 = judge.evaluate(
            user_input="맛이 어때요?",
            response="초콜릿 향과 딸기 향이 납니다.",
            retrieved_contexts=["컵 노트: 다크 초콜릿"],
        )

    assert failed_step2.score is None
    assert failed_step2.error_stage == "judge_llm"
    assert failed_step2.error_reason == "truncated_completion"
    assert failed_step2.statements == ("원두는 초콜릿 향이다.", "원두는 딸기 향이다.")
    assert failed_step2.verdicts == ()
    assert failed_step2.llm_calls == 2


def test_hub_judge_blocks_external_http_allows_loopback_and_hides_api_key() -> None:
    with pytest.raises(EvaluationError) as caught:
        _HubRagasLLM("http://open.hasa.re.kr/v1", "solar-open-100b", "sk-secret-key")
    assert caught.value.stage == "configure"
    assert caught.value.reason == "invalid_hub_url"

    def fail_403(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(403, text="blocked secret sk-secret-key")

    llm = _HubRagasLLM(
        "http://127.0.0.1:8000/v1",
        "solar-open-100b",
        "sk-secret-key",
        request_delay_seconds=0.0,
        transport=httpx2.MockTransport(fail_403),
    )
    with pytest.raises(EvaluationError) as http_err:
        llm._post_completion("hello")
    llm.close()

    assert http_err.value.stage == "judge_llm"
    assert http_err.value.status == 403
    assert "sk-secret-key" not in str(http_err.value)


class _FakeLangfuseExperimentBackend:
    """In-memory Langfuse API store for existing experiment traces and synchronous score writes."""

    def __init__(
        self,
        *,
        experiment_id: str,
        experiment_name: str,
        items: list[dict[str, Any]],
        reject_question_ids: set[str] | None = None,
        reject_all_scores: bool = False,
    ) -> None:
        self.experiment_id = experiment_id
        self.experiment_name = experiment_name
        self.items = items
        self.reject_question_ids = reject_question_ids or set()
        self.reject_all_scores = reject_all_scores
        self.created_scores: list[CreateScoreRequest] = []

    def attach(self, client: Langfuse, monkeypatch: pytest.MonkeyPatch) -> None:
        exp_obj = SimpleNamespace(
            id=self.experiment_id,
            name=self.experiment_name,
            dataset_id="ds-coffee-recommendation-v1",
        )
        exp_items = [
            SimpleNamespace(
                id=entry["task_id"],
                trace_id=entry["trace_id"],
                experiment_item_id=f"coffee-recommendation-v1:{entry['qid']}",
            )
            for entry in self.items
        ]
        obs_by_trace: dict[str, list[SimpleNamespace]] = {}
        for entry in self.items:
            spans = [
                SimpleNamespace(
                    id=entry["root_id"],
                    name="experiment-item-run",
                    input={"query": entry["query"]},
                    output={},
                ),
                SimpleNamespace(
                    id=entry["task_id"],
                    name="experiment-item-task",
                    input={"question_id": entry["qid"], "query": entry["query"]},
                    output={
                        "question_id": entry["qid"],
                        "status": entry.get("task_status", "ok"),
                        "answer": entry["answer"],
                    },
                ),
                SimpleNamespace(
                    id=f"ret-{entry['qid']}",
                    name="weaviate-vector-search",
                    input={"top_k": 5},
                    output={
                        "candidates": [
                            {"rank": idx, "text": txt}
                            for idx, txt in enumerate(entry["contexts"], start=1)
                        ]
                    },
                ),
            ]
            if entry["answer"] is not None:
                spans.append(
                    SimpleNamespace(
                        id=f"gen-{entry['qid']}",
                        name="answer-generation",
                        input=[],
                        output=entry["answer"],
                    )
                )
            obs_by_trace[entry["trace_id"]] = spans

        monkeypatch.setattr(
            client.api.experiments,
            "list",
            lambda **_kwargs: SimpleNamespace(
                data=[exp_obj], meta=SimpleNamespace(cursor=None)
            ),
        )
        monkeypatch.setattr(
            client.api.experiments,
            "list_items",
            lambda **_kwargs: SimpleNamespace(
                data=exp_items, meta=SimpleNamespace(cursor=None)
            ),
        )
        monkeypatch.setattr(
            client.api.observations,
            "get_many",
            lambda *, trace_id, **_kwargs: SimpleNamespace(
                data=obs_by_trace.get(trace_id, []),
                meta=SimpleNamespace(cursor=None),
            ),
        )

        def create_scores(*, request: list[CreateScoreRequest], **_kwargs: Any) -> Any:
            req_qid = (request[0].metadata or {}).get("question_id")
            if self.reject_all_scores or (
                isinstance(req_qid, str) and req_qid in self.reject_question_ids
            ):
                return CreateScoreBatchResults(
                    accepted=0,
                    rejected=len(request),
                    errors=[CreateScoreBatchError(message="simulated rejection")],
                )
            self.created_scores.extend(request)
            return CreateScoreBatchResults(accepted=len(request), rejected=0, errors=[])

        monkeypatch.setattr(client.api.scores, "create", create_scores)
        monkeypatch.setattr(client, "_get_project_id", lambda: "coffee-curator-project")


def _in_memory_langfuse() -> tuple[Langfuse, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    client = Langfuse(
        public_key=f"pk-lf-faith-{uuid4().hex}",
        secret_key="sk-lf-faith-12345678",
        base_url="http://127.0.0.1:3000",
        tracer_provider=TracerProvider(),
        span_exporter=exporter,
        mask=mask_sensitive,
        release="abc1234",
    )
    return client, exporter


class _ScriptedJudge:
    def __init__(self, handler: Any, *, model: str = "solar-open-100b") -> None:
        self._handler = handler
        self._model = model
        self.calls: list[tuple[str, str, tuple[str, ...]]] = []

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def reasoning_effort(self) -> str:
        return "low"

    def evaluate(
        self,
        *,
        user_input: str,
        response: str,
        retrieved_contexts: Any,
    ) -> FaithfulnessEvalOutput:
        ctxs = tuple(retrieved_contexts)
        self.calls.append((user_input, response, ctxs))
        output: FaithfulnessEvalOutput = self._handler(user_input, response, ctxs)
        return output


def test_evaluate_experiment_answers_rejects_omitted_verdicts_preserves_intermediate_data_and_deduplicates_score_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    items: list[dict[str, Any]] = [
        {
            "qid": "Q002",
            "trace_id": "0" * 31 + "2",
            "root_id": "a" * 15 + "2",
            "task_id": "b" * 15 + "2",
            "query": "질문 2",
            "contexts": ["문서 2-A", "문서 2-B"],
            "answer": "답변 2",
        },
        {
            "qid": "Q003",
            "trace_id": "0" * 31 + "3",
            "root_id": "a" * 15 + "3",
            "task_id": "b" * 15 + "3",
            "query": "질문 3",
            "contexts": ["문서 3-A"],
            "answer": "답변 3 (근거 없음)",
        },
        {
            "qid": "Q004",
            "trace_id": "0" * 31 + "4",
            "root_id": "a" * 15 + "4",
            "task_id": "b" * 15 + "4",
            "query": "질문 4",
            "contexts": ["문서 4-A"],
            "answer": "답변 4 (주장 없음)",
        },
        {
            "qid": "Q005",
            "trace_id": "0" * 31 + "5",
            "root_id": "a" * 15 + "5",
            "task_id": "b" * 15 + "5",
            "query": "질문 5",
            "contexts": ["문서 5-A"],
            "answer": None,
            "task_status": "generation_failed",
        },
        {
            "qid": "Q006",
            "trace_id": "0" * 31 + "6",
            "root_id": "a" * 15 + "6",
            "task_id": "b" * 15 + "6",
            "query": "질문 6",
            "contexts": ["문서 6-A"],
            "answer": "답변 6 (판정 누락)",
        },
    ]
    client, exporter = _in_memory_langfuse()
    backend = _FakeLangfuseExperimentBackend(
        experiment_id="exp-123",
        experiment_name="naive-rag-baseline-v1",
        items=items,
    )
    backend.attach(client, monkeypatch)

    def scripted(q: str, _a: str, _c: tuple[str, ...]) -> FaithfulnessEvalOutput:
        if q == "질문 2":
            return FaithfulnessEvalOutput(
                score=0.5,
                statements=("c1", "c2"),
                verdicts=(
                    StatementVerdict("c1", 1, "r1"),
                    StatementVerdict("c2", 0, "r2"),
                ),
                llm_calls=2,
            )
        if q == "질문 3":
            return FaithfulnessEvalOutput(
                score=0.0,
                statements=("c3",),
                verdicts=(StatementVerdict("c3", 0, "근거 없음"),),
                llm_calls=2,
            )
        if q == "질문 4":
            return FaithfulnessEvalOutput(
                score=None,
                statements=(),
                verdicts=(),
                llm_calls=1,
                unscoreable_reason="no_statements_extracted",
            )
        # Q006: extracted 2 statements but NLI returned only 1 verdict (Q002/Q014 bug)
        return FaithfulnessEvalOutput(
            score=1.0,
            statements=("kept", "dropped"),
            verdicts=(StatementVerdict("kept", 1, "근거 있음"),),
            llm_calls=2,
        )

    judge = _ScriptedJudge(scripted)
    summary = evaluate_experiment_answers(
        "exp-123", client=client, judge=judge, eval_run_id="run-001"
    )
    client.shutdown()

    assert [c[0] for c in judge.calls] == [
        "질문 2",
        "질문 3",
        "질문 4",
        "질문 6",
        "질문 6",
    ]
    assert summary.target_count == 5
    assert summary.initial_valid_count == 2
    assert summary.initial_failed_count == 1
    assert summary.retry_eligible_count == 1
    assert summary.retried_count == 1
    assert summary.retry_succeeded_count == 0
    assert summary.retry_failed_count == 1
    assert summary.valid_count == 2
    assert summary.unscoreable_count == 1
    assert summary.missing_input_count == 1
    assert summary.failed_count == 1
    assert summary.item_record_error_count == 0
    assert summary.record_error_count == 0
    assert summary.run_score_published is True
    assert (
        summary.total_llm_calls == 9
    )  # includes failed Q006's initial + retry (4 calls)
    assert summary.faithfulness_macro == pytest.approx(0.25)

    q006 = next(o for o in summary.outcomes if o.question_id == "Q006")
    assert q006.status == "failed"
    assert q006.retried is True
    assert len(q006.attempts) == 2
    assert q006.final_attempt == 2
    assert q006.error_reason == "missing_verdicts"
    assert q006.statements == ("kept", "dropped")
    assert len(q006.verdicts) == 1
    assert q006.missing_statements == ("dropped",)

    # Exactly 2 item scores + 1 run aggregate written; score metadata avoids duplicating verdicts
    item_scores = [s for s in backend.created_scores if s.trace_id is not None]
    run_scores = [s for s in backend.created_scores if s.dataset_run_id is not None]
    assert len(item_scores) == 2
    assert all(
        s.metadata is not None
        and "verdicts" not in s.metadata
        and "evaluator_observation_id" in s.metadata
        for s in item_scores
    )
    assert len(run_scores) == 1
    assert run_scores[0].value == pytest.approx(0.25)

    # 6 observations total: 1 each for Q002..Q005 + 2 attempts for retried Q006
    eval_spans = [
        s for s in exporter.get_finished_spans() if s.name == "faithfulness-evaluation"
    ]
    assert len(eval_spans) == 6
    q006_spans = [
        s
        for s in eval_spans
        if s.attributes is not None
        and "Q006" in str(s.attributes.get("langfuse.observation.input", ""))
    ]
    assert len(q006_spans) == 2
    assert q006_spans[0].attributes is not None
    q006_out = json.loads(str(q006_spans[0].attributes["langfuse.observation.output"]))
    assert q006_out["extracted_statements"] == ["kept", "dropped"]
    assert len(q006_out["verdicts"]) == 1
    assert q006_out["missing_statements"] == ["dropped"]


def test_individual_item_record_failure_withholds_aggregate_and_preserves_saved_items(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    items: list[dict[str, Any]] = [
        {
            "qid": "Q002",
            "trace_id": "0" * 31 + "2",
            "root_id": "a" * 15 + "2",
            "task_id": "b" * 15 + "2",
            "query": "질문 2",
            "contexts": ["문서 2"],
            "answer": "답변 2",
        },
        {
            "qid": "Q003",
            "trace_id": "0" * 31 + "3",
            "root_id": "a" * 15 + "3",
            "task_id": "b" * 15 + "3",
            "query": "질문 3",
            "contexts": ["문서 3"],
            "answer": "답변 3",
        },
    ]
    client, _ = _in_memory_langfuse()
    backend = _FakeLangfuseExperimentBackend(
        experiment_id="exp-partial-record-fail",
        experiment_name="naive-rag-baseline-v1",
        items=items,
        reject_question_ids={"Q003"},
    )
    backend.attach(client, monkeypatch)

    judge = _ScriptedJudge(
        lambda *_args: FaithfulnessEvalOutput(
            score=1.0,
            statements=("c1",),
            verdicts=(StatementVerdict("c1", 1, "근거 있음"),),
            llm_calls=2,
        )
    )
    judge_ctx = Mock()
    judge_ctx.__enter__ = Mock(return_value=judge)
    judge_ctx.__exit__ = Mock(return_value=None)

    monkeypatch.setattr(
        RagasFaithfulnessJudge, "from_environment", lambda **_kwargs: judge_ctx
    )
    monkeypatch.setattr(
        "coffee_curator.evaluation.adapters.langfuse.connect_langfuse",
        lambda: (client, "abc1234"),
    )
    monkeypatch.setattr(
        "coffee_curator.evaluation.adapters.langfuse.safe_shutdown",
        lambda c: c.shutdown(),
    )

    exit_code = cli.main(
        ["evaluate-answers", "--experiment-id", "exp-partial-record-fail"]
    )
    captured = capsys.readouterr()

    # Exit non-zero, Q002 remains saved, aggregate score is NOT published!
    assert exit_code == 1
    item_scores = [s for s in backend.created_scores if s.trace_id is not None]
    run_scores = [s for s in backend.created_scores if s.dataset_run_id is not None]
    assert len(item_scores) == 1
    assert (item_scores[0].metadata or {}).get("question_id") == "Q002"
    assert run_scores == []
    assert "item_record_errors=1" in captured.out
    assert "Aggregate Published: no (item_record_failed)" in captured.out
    assert "Q003:" in captured.err
    assert "record_error=record_score:langfuse_score_rejected" in captured.err


def test_zero_valid_evaluations_does_not_create_arbitrary_average_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    items: list[dict[str, Any]] = [
        {
            "qid": "Q002",
            "trace_id": "0" * 31 + "2",
            "root_id": "a" * 15 + "2",
            "task_id": "b" * 15 + "2",
            "query": "질문 2",
            "contexts": ["문서 2"],
            "answer": "답변 2",
        }
    ]
    client, _ = _in_memory_langfuse()
    backend = _FakeLangfuseExperimentBackend(
        experiment_id="exp-empty",
        experiment_name="naive-rag-baseline-v1",
        items=items,
    )
    backend.attach(client, monkeypatch)

    judge = _ScriptedJudge(
        lambda *_args: FaithfulnessEvalOutput(
            score=None,
            statements=(),
            verdicts=(),
            llm_calls=1,
            unscoreable_reason="no_statements_extracted",
        )
    )
    summary = evaluate_experiment_answers(
        "exp-empty", client=client, judge=judge, eval_run_id="run-zero"
    )
    client.shutdown()

    assert summary.valid_count == 0
    assert summary.faithfulness_macro is None
    assert summary.run_score_published is False
    assert summary.run_score_withheld_reason == "no_valid_evaluations"
    assert backend.created_scores == []


def test_reevaluation_preserves_prior_scores_and_isolates_run_aggregates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    items: list[dict[str, Any]] = [
        {
            "qid": "Q002",
            "trace_id": "0" * 31 + "2",
            "root_id": "a" * 15 + "2",
            "task_id": "b" * 15 + "2",
            "query": "질문 2",
            "contexts": ["문서 2"],
            "answer": "답변 2",
        }
    ]
    client, _ = _in_memory_langfuse()
    backend = _FakeLangfuseExperimentBackend(
        experiment_id="exp-reeval",
        experiment_name="naive-rag-baseline-v1",
        items=items,
    )
    backend.attach(client, monkeypatch)

    judge_a = _ScriptedJudge(
        lambda *_args: FaithfulnessEvalOutput(
            score=1.0,
            statements=("c1",),
            verdicts=(StatementVerdict("c1", 1, "근거 있음"),),
            llm_calls=2,
        ),
        model="solar-open-100b",
    )
    judge_b = _ScriptedJudge(
        lambda *_args: FaithfulnessEvalOutput(
            score=0.5,
            statements=("c1", "c2"),
            verdicts=(
                StatementVerdict("c1", 1, "근거 있음"),
                StatementVerdict("c2", 0, "근거 없음"),
            ),
            llm_calls=2,
        ),
        model="other-judge",
    )

    s1 = evaluate_experiment_answers(
        "exp-reeval", client=client, judge=judge_a, eval_run_id="run-A"
    )
    s2 = evaluate_experiment_answers(
        "exp-reeval", client=client, judge=judge_b, eval_run_id="run-B"
    )
    client.shutdown()

    assert s1.run_score_published is True
    assert s2.run_score_published is True
    by_name = {s.name: s for s in backend.created_scores}
    assert set(by_name) == {
        "faithfulness:run-A",
        "faithfulness_macro:run-A",
        "faithfulness:run-B",
        "faithfulness_macro:run-B",
    }
    assert by_name["faithfulness_macro:run-A"].value == pytest.approx(1.0)
    assert by_name["faithfulness_macro:run-B"].value == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("case", "first_output", "second_output", "expected_calls", "expected_status"),
    [
        (
            "initial_truncated_retried_and_succeeds",
            FaithfulnessEvalOutput(
                score=None,
                statements=("s1", "s2"),
                verdicts=(),
                llm_calls=2,
                error_stage="judge_llm",
                error_reason="truncated_completion",
            ),
            FaithfulnessEvalOutput(
                score=0.5,
                statements=("s1", "s2"),
                verdicts=(
                    StatementVerdict("s1", 1, "근거 있음"),
                    StatementVerdict("s2", 0, "근거 없음"),
                ),
                llm_calls=2,
            ),
            4,
            "scored",
        ),
        (
            "initial_invalid_json_retried_and_succeeds",
            FaithfulnessEvalOutput(
                score=None,
                statements=("s1",),
                verdicts=(),
                llm_calls=2,
                error_stage="judge_parse",
                error_reason="invalid_structured_output",
            ),
            FaithfulnessEvalOutput(
                score=1.0,
                statements=("s1",),
                verdicts=(StatementVerdict("s1", 1, "근거 있음"),),
                llm_calls=2,
            ),
            4,
            "scored",
        ),
        (
            "initial_mismatch_retried_and_succeeds",
            FaithfulnessEvalOutput(
                score=1.0,
                statements=("s1", "s2"),
                verdicts=(StatementVerdict("s1", 1, "근거 있음"),),
                llm_calls=2,
            ),
            FaithfulnessEvalOutput(
                score=0.5,
                statements=("s1", "s2"),
                verdicts=(
                    StatementVerdict("s1", 1, "근거 있음"),
                    StatementVerdict("s2", 0, "근거 없음"),
                ),
                llm_calls=2,
            ),
            4,
            "scored",
        ),
        (
            "initial_http_exhausted_is_not_retried_at_eval_level",
            FaithfulnessEvalOutput(
                score=None,
                statements=(),
                verdicts=(),
                llm_calls=3,
                error_stage="judge_llm",
                error_reason="http_error",
                error_status=503,
            ),
            None,
            3,
            "failed",
        ),
        (
            "initial_normal_zero_is_not_retried",
            FaithfulnessEvalOutput(
                score=0.0,
                statements=("s1",),
                verdicts=(StatementVerdict("s1", 0, "근거 없음"),),
                llm_calls=2,
            ),
            None,
            2,
            "scored",
        ),
    ],
)
def test_evaluation_retry_policy_preserves_attempt_history_and_records_single_final_score(
    case: str,
    first_output: FaithfulnessEvalOutput,
    second_output: FaithfulnessEvalOutput | None,
    expected_calls: int,
    expected_status: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del case
    items: list[dict[str, Any]] = [
        {
            "qid": "Q002",
            "trace_id": "0" * 31 + "2",
            "root_id": "a" * 15 + "2",
            "task_id": "b" * 15 + "2",
            "query": "질문 2",
            "contexts": ["문서 2"],
            "answer": "답변 2",
        }
    ]
    client, exporter = _in_memory_langfuse()
    backend = _FakeLangfuseExperimentBackend(
        experiment_id="exp-retry",
        experiment_name="naive-rag-baseline-v1",
        items=items,
    )
    backend.attach(client, monkeypatch)

    outputs = [first_output] + ([second_output] if second_output is not None else [])
    judge = _ScriptedJudge(lambda *_args: outputs.pop(0))

    summary = evaluate_experiment_answers(
        "exp-retry", client=client, judge=judge, eval_run_id="run-retry"
    )
    client.shutdown()

    outcome = summary.outcomes[0]
    assert outcome.status == expected_status
    assert outcome.llm_calls == expected_calls
    assert summary.total_llm_calls == expected_calls

    expected_attempts = 2 if second_output is not None else 1
    assert len(outcome.attempts) == expected_attempts
    assert outcome.retried is (expected_attempts == 2)
    assert summary.retried_count == (1 if expected_attempts == 2 else 0)
    assert len(judge.calls) == expected_attempts

    eval_spans = [
        s for s in exporter.get_finished_spans() if s.name == "faithfulness-evaluation"
    ]
    assert len(eval_spans) == expected_attempts

    item_scores = [s for s in backend.created_scores if s.trace_id is not None]
    run_scores = [s for s in backend.created_scores if s.dataset_run_id is not None]
    if expected_status == "scored":
        assert len(item_scores) == 1
        assert len(run_scores) == 1
        assert summary.run_score_published is True
        if expected_attempts == 2:
            assert summary.retry_succeeded_count == 1
            assert (item_scores[0].metadata or {}).get("final_attempt") == 2
            assert (item_scores[0].metadata or {}).get("retried") is True
            # Verify final attempt span ID matches score's evaluator_observation_id
            final_span = eval_spans[-1]
            assert final_span.context is not None
            assert (item_scores[0].metadata or {}).get(
                "evaluator_observation_id"
            ) == f"{final_span.context.span_id:016x}"
    else:
        assert item_scores == []
        assert run_scores == []


def test_flush_failure_withholds_aggregate_publication_and_preserves_item_scores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    items: list[dict[str, Any]] = [
        {
            "qid": "Q002",
            "trace_id": "0" * 31 + "2",
            "root_id": "a" * 15 + "2",
            "task_id": "b" * 15 + "2",
            "query": "질문 2",
            "contexts": ["문서 2"],
            "answer": "답변 2",
        }
    ]
    client, _ = _in_memory_langfuse()
    backend = _FakeLangfuseExperimentBackend(
        experiment_id="exp-flush-fail",
        experiment_name="naive-rag-baseline-v1",
        items=items,
    )
    backend.attach(client, monkeypatch)
    monkeypatch.setattr(
        client, "flush", Mock(side_effect=RuntimeError("otlp export failed"))
    )

    judge = _ScriptedJudge(
        lambda *_args: FaithfulnessEvalOutput(
            score=1.0,
            statements=("c1",),
            verdicts=(StatementVerdict("c1", 1, "근거 있음"),),
            llm_calls=2,
        )
    )

    summary = evaluate_experiment_answers(
        "exp-flush-fail", client=client, judge=judge, eval_run_id="run-flush-fail"
    )
    client.shutdown()

    item_scores = [s for s in backend.created_scores if s.trace_id is not None]
    run_scores = [s for s in backend.created_scores if s.dataset_run_id is not None]
    assert len(item_scores) == 1
    assert run_scores == []
    assert summary.run_score_published is False
    assert summary.run_score_withheld_reason == "detail_flush_failed"
    assert summary.record_error_count == 1
    assert summary.item_record_error_count == 0
