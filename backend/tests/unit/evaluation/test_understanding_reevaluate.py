"""Unit tests for v2 dataset/judge versioning and Completeness-only re-evaluation."""

import json
from collections.abc import Sequence
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from coffee_curator.evaluation.understanding.dataset import (
    load_judge_config,
    load_understanding_dataset,
)
from coffee_curator.evaluation.understanding.models import (
    DEFAULT_UNDERSTANDING_DATASET_PATH,
    DEFAULT_UNDERSTANDING_JUDGE_PATH,
    JudgeRowVerdict,
    MetricEvaluationResult,
    UnderstandingJudgeConfig,
)
from coffee_curator.evaluation.understanding.reevaluate import (
    DEFAULT_REEVAL_DATASET_PATH,
    DEFAULT_REEVAL_JUDGE_PATH,
    reevaluate_experiment_completeness,
)
from coffee_curator.knowledge import (
    DEFAULT_KNOWLEDGE_DIR,
    KnowledgeUnit,
    load_knowledge,
)
from coffee_curator.understanding.models import TokenUsage, UnderstandingClaim


def test_v2_dataset_and_judge_preserve_scope_and_differ_from_v1() -> None:
    knowledge = load_knowledge(DEFAULT_KNOWLEDGE_DIR)
    v1_ds = load_understanding_dataset(
        DEFAULT_UNDERSTANDING_DATASET_PATH, knowledge=knowledge
    )
    v2_ds = load_understanding_dataset(DEFAULT_REEVAL_DATASET_PATH, knowledge=knowledge)

    assert v1_ds.version == "v1"
    assert v2_ds.version == "v2"
    assert v1_ds.langfuse_name == "coffee-request-understanding-v1"
    assert v2_ds.langfuse_name == "coffee-request-understanding-v2"
    assert v1_ds.content_sha256 != v2_ds.content_sha256
    assert v1_ds.rubric.validity == v2_ds.rubric.validity
    assert len(v2_ds.items) == 10
    assert sum(len(it.required) for it in v2_ds.items) == 40

    for item_v1, item_v2 in zip(v1_ds.items, v2_ds.items, strict=True):
        assert item_v1.id == item_v2.id
        assert item_v1.query == item_v2.query
        assert len(item_v1.required) == len(item_v2.required)
        assert item_v1.source_url == item_v2.source_url
        assert item_v1.generation_context == item_v2.generation_context
        assert item_v1.allowed == item_v2.allowed
        assert item_v1.unsupported == item_v2.unsupported
        assert item_v1.knowledge_ids == item_v2.knowledge_ids

    v1_judge = load_judge_config(DEFAULT_UNDERSTANDING_JUDGE_PATH)
    v2_judge = load_judge_config(DEFAULT_REEVAL_JUDGE_PATH)
    assert v1_judge.model == v2_judge.model == "deepseek-v4-flash"
    assert v1_judge.reasoning_effort == v2_judge.reasoning_effort == "low"
    assert v1_judge.temperature == v2_judge.temperature == 0.0
    assert v1_judge.max_tokens == v2_judge.max_tokens == 8192
    assert v1_judge.validity == v2_judge.validity
    assert "query" not in v2_judge.completeness.input_fields
    assert v1_judge.content_sha256 != v2_judge.content_sha256


class _DummyObs:
    def __init__(self, obs_id: str) -> None:
        self.id = obs_id


class _FakeLangfuseForReeval:
    def __init__(
        self,
        *,
        experiment_id: str,
        items: list[dict[str, Any]],
        fail_score_for_trace: str | None = None,
        fail_flush: bool = False,
    ) -> None:
        self._experiment_id = experiment_id
        self._items = items
        self._fail_score_for_trace = fail_score_for_trace
        self._fail_flush = fail_flush
        self._base_url = "http://localhost:3000"
        self.recorded_observations: list[dict[str, Any]] = []
        self.recorded_scores: list[Any] = []
        self.flushed = False
        self.flush_before_run_score = False

        self.api = SimpleNamespace(
            experiments=SimpleNamespace(
                list=self._list_experiments,
                list_items=self._list_items,
            ),
            observations=SimpleNamespace(get_many=self._get_observations),
            scores=SimpleNamespace(create=self._create_scores),
        )

    def _get_project_id(self) -> str:
        return "coffee-curator-project"

    def _list_experiments(self, **kwargs: Any) -> Any:
        del kwargs
        return SimpleNamespace(
            data=[SimpleNamespace(id=self._experiment_id, name="baseline-exp")],
            meta=SimpleNamespace(cursor=None),
        )

    def _list_items(self, **kwargs: Any) -> Any:
        del kwargs
        return SimpleNamespace(
            data=[
                SimpleNamespace(
                    id=it["exp_item_id"],
                    experiment_item_id=it["exp_item_id"],
                    trace_id=it["trace_id"],
                )
                for it in self._items
            ],
            meta=SimpleNamespace(cursor=None),
        )

    def _get_observations(self, *, trace_id: str, **kwargs: Any) -> Any:
        del kwargs
        for it in self._items:
            if it["trace_id"] == trace_id:
                return SimpleNamespace(data=it["observations"])
        return SimpleNamespace(data=[])

    @contextmanager
    def start_as_current_observation(self, **kwargs: Any) -> Any:
        self.recorded_observations.append(kwargs)
        yield _DummyObs(f"obs-{len(self.recorded_observations)}")

    def _create_scores(self, *, request: list[Any]) -> Any:
        for req in request:
            if (
                self._fail_score_for_trace
                and getattr(req, "trace_id", None) == self._fail_score_for_trace
            ):
                raise RuntimeError("score_api_error")
            if getattr(req, "dataset_run_id", None) is not None and self.flushed:
                self.flush_before_run_score = True
            self.recorded_scores.append(req)
        return SimpleNamespace(accepted=len(request), rejected=0, errors=[])

    def flush(self) -> None:
        if self._fail_flush:
            raise RuntimeError("flush_error")
        self.flushed = True


class _CompletenessOnlyJudge:
    def __init__(
        self,
        cfg: UnderstandingJudgeConfig,
        results: list[MetricEvaluationResult],
    ) -> None:
        self._cfg = cfg
        self._results = list(results)
        self.completeness_calls: list[dict[str, Any]] = []
        self.validity_calls = 0

    @property
    def config(self) -> UnderstandingJudgeConfig:
        return self._cfg

    def evaluate_completeness(
        self,
        *,
        rubric: str,
        required: Sequence[str],
        claims: Sequence[UnderstandingClaim],
    ) -> MetricEvaluationResult:
        self.completeness_calls.append(
            {"rubric": rubric, "required": tuple(required), "claims": tuple(claims)}
        )
        return self._results.pop(0)

    def evaluate_validity(
        self,
        *,
        rubric: str,
        query: str,
        claims: Sequence[UnderstandingClaim],
        knowledge_units: Sequence[KnowledgeUnit],
    ) -> MetricEvaluationResult:
        del rubric, query, claims, knowledge_units
        self.validity_calls += 1
        raise AssertionError(
            "Validity Judge must NOT be called during completeness re-eval"
        )


def _make_saved_items() -> list[dict[str, Any]]:
    return [
        {
            "exp_item_id": "item-u001",
            "trace_id": "trace-u001",
            "observations": [
                SimpleNamespace(id="root-1", name="experiment-item-run"),
                SimpleNamespace(
                    id="task-1",
                    name="experiment-item-task",
                    input=json.dumps({"question_id": "U001", "query": "Q1"}),
                    output=None,
                ),
                SimpleNamespace(
                    id="u-1",
                    name="request-understanding",
                    output=json.dumps(
                        {
                            "status": "failed",
                            "stage": "parse",
                            "reason": "invalid_epistemic_type",
                        }
                    ),
                ),
            ],
        },
        {
            "exp_item_id": "item-u002",
            "trace_id": "trace-u002",
            "observations": [
                SimpleNamespace(id="root-2", name="experiment-item-run"),
                SimpleNamespace(
                    id="task-2",
                    name="experiment-item-task",
                    input=json.dumps({"question_id": "U002", "query": "Q2"}),
                    output=json.dumps({"question_id": "U002", "status": "ok"}),
                ),
                SimpleNamespace(
                    id="u-2",
                    name="request-understanding",
                    output=json.dumps(
                        {
                            "claims": [
                                {
                                    "id": 1,
                                    "epistemic_type": "explicit",
                                    "aspect": "goal",
                                    "statement": "핸드드립 두 원두를 찾는다.",
                                    "evidence_quotes": ["핸드드립 시작한 지 일주일"],
                                    "knowledge_ids": [],
                                    "reasoning": "직접 명시",
                                    "missing_info_cause": None,
                                }
                            ]
                        },
                        ensure_ascii=False,
                    ),
                ),
            ],
        },
        {
            "exp_item_id": "item-u003",
            "trace_id": "trace-u003",
            "observations": [
                SimpleNamespace(id="root-3", name="experiment-item-run"),
                SimpleNamespace(
                    id="task-3",
                    name="experiment-item-task",
                    input=json.dumps({"question_id": "U003", "query": "Q3"}),
                    output=json.dumps({"question_id": "U003", "status": "ok"}),
                ),
                SimpleNamespace(
                    id="u-3",
                    name="request-understanding",
                    output=json.dumps(
                        {
                            "claims": [
                                {
                                    "id": 1,
                                    "epistemic_type": "explicit",
                                    "aspect": "goal",
                                    "statement": "콜드브루 원두를 찾는다.",
                                    "evidence_quotes": ["콜드브루"],
                                    "knowledge_ids": [],
                                    "reasoning": "직접 명시",
                                    "missing_info_cause": None,
                                }
                            ]
                        },
                        ensure_ascii=False,
                    ),
                ),
            ],
        },
    ]


def test_reevaluate_reuses_saved_claims_skips_failed_system_and_isolates_scores() -> (
    None
):
    knowledge = load_knowledge(DEFAULT_KNOWLEDGE_DIR)
    v2_ds = load_understanding_dataset(DEFAULT_REEVAL_DATASET_PATH, knowledge=knowledge)
    v2_judge_cfg = load_judge_config(DEFAULT_REEVAL_JUDGE_PATH)
    client = _FakeLangfuseForReeval(
        experiment_id="60e235e428bfe4a3", items=_make_saved_items()
    )
    judge = _CompletenessOnlyJudge(
        v2_judge_cfg,
        results=[
            MetricEvaluationResult(
                status="scored",
                score=0.75,
                verdicts=(
                    JudgeRowVerdict(1, 1, "ok"),
                    JudgeRowVerdict(2, 0, "no candidate"),
                    JudgeRowVerdict(3, 1, "ok"),
                    JudgeRowVerdict(4, 1, "ok"),
                ),
                expected_count=4,
                llm_calls=1,
                usage=TokenUsage(100, 30, 130),
            ),
            MetricEvaluationResult(
                status="failed",
                score=None,
                verdicts=(),
                expected_count=4,
                llm_calls=1,
                error_stage="judge_validate",
                error_reason="missing_verdict_ids",
            ),
        ],
    )

    summary = reevaluate_experiment_completeness(
        "60e235e428bfe4a3",
        dataset=v2_ds,
        client=client,  # type: ignore[arg-type]
        judge=judge,
        eval_run_id="run-001",
        eval_label="v2",
    )

    # U001 skipped; only U002 & U003 evaluated (Validity Judge never called).
    assert len(judge.completeness_calls) == 2
    assert judge.validity_calls == 0
    assert summary.total_experiment_items == 3
    assert summary.skipped_system_failed_count == 1
    assert summary.target_count == 2
    assert summary.valid_count == 1
    assert summary.failed_count == 1
    assert summary.completeness_macro == pytest.approx(0.75)
    assert summary.run_score_published is True
    assert client.flush_before_run_score is True

    # Completeness observations exclude query & evidence_quotes.
    for obs in client.recorded_observations:
        assert obs["name"] == "completeness-reevaluation"
        assert "query" not in obs["input"]
        for c in obs["input"]["claims"]:
            assert "evidence_quotes" not in c

    # Scores use version-isolated names and never record a numeric score for failed U003.
    score_names = [
        (s.name, getattr(s, "trace_id", None), getattr(s, "dataset_run_id", None))
        for s in client.recorded_scores
    ]
    assert score_names == [
        ("completeness:v2", "trace-u002", None),
        ("completeness_macro:v2", None, "60e235e428bfe4a3"),
    ]


def test_reevaluate_withholds_aggregate_when_item_recording_or_flush_fails() -> None:
    knowledge = load_knowledge(DEFAULT_KNOWLEDGE_DIR)
    v2_ds = load_understanding_dataset(DEFAULT_REEVAL_DATASET_PATH, knowledge=knowledge)
    v2_judge_cfg = load_judge_config(DEFAULT_REEVAL_JUDGE_PATH)

    def _scored_result() -> MetricEvaluationResult:
        return MetricEvaluationResult(
            status="scored",
            score=1.0,
            verdicts=(JudgeRowVerdict(1, 1, "ok"),),
            expected_count=1,
            llm_calls=1,
        )

    # Case 1: item score recording failure -> withhold run aggregate
    client1 = _FakeLangfuseForReeval(
        experiment_id="exp-1",
        items=_make_saved_items(),
        fail_score_for_trace="trace-u002",
    )
    summary1 = reevaluate_experiment_completeness(
        "exp-1",
        dataset=v2_ds,
        client=client1,  # type: ignore[arg-type]
        judge=_CompletenessOnlyJudge(
            v2_judge_cfg, [_scored_result(), _scored_result()]
        ),
        eval_run_id="r1",
        eval_label="v2",
    )
    assert summary1.item_record_error_count == 1
    assert summary1.run_score_published is False
    assert summary1.run_score_withheld_reason == "item_record_failed"
    assert all(
        getattr(s, "dataset_run_id", None) is None for s in client1.recorded_scores
    )

    # Case 2: flush failure -> withhold run aggregate
    client2 = _FakeLangfuseForReeval(
        experiment_id="exp-2",
        items=_make_saved_items(),
        fail_flush=True,
    )
    summary2 = reevaluate_experiment_completeness(
        "exp-2",
        dataset=v2_ds,
        client=client2,  # type: ignore[arg-type]
        judge=_CompletenessOnlyJudge(
            v2_judge_cfg, [_scored_result(), _scored_result()]
        ),
        eval_run_id="r2",
        eval_label="v2",
    )
    assert summary2.record_error_count == 1
    assert summary2.run_score_published is False
    assert summary2.run_score_withheld_reason == "detail_flush_failed"
    assert all(
        getattr(s, "dataset_run_id", None) is None for s in client2.recorded_scores
    )
