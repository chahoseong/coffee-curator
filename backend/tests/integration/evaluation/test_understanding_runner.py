"""Evaluation and live recommendation share interpretation but keep judge inputs isolated."""

import json
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from coffee_curator.evaluation.models import EvaluationError
from coffee_curator.evaluation.understanding.dataset import (
    fetch_understanding_dataset_items,
    load_judge_config,
    load_understanding_dataset,
    sync_understanding_dataset,
)
from coffee_curator.evaluation.understanding.models import (
    DEFAULT_UNDERSTANDING_DATASET_PATH,
    DEFAULT_UNDERSTANDING_JUDGE_PATH,
    JudgeRowVerdict,
    MetricEvaluationResult,
    UnderstandingItemOutcome,
    UnderstandingJudgeConfig,
)
from coffee_curator.evaluation.understanding.runner import run_understanding_evaluation
from coffee_curator.knowledge import (
    DEFAULT_KNOWLEDGE_DIR,
    KnowledgeUnit,
    load_knowledge,
)
from coffee_curator.tracing import Trace
from coffee_curator.understanding.models import (
    ModelResponse,
    TokenUsage,
    UnderstandingClaim,
    UnderstandingError,
)
from tests.fixtures.curation import FakeHub, bean, catalog, claim, draft, response


class _DummyObs:
    def __init__(self, record: dict[str, Any]) -> None:
        self._record = record

    def update(self, **kwargs: Any) -> None:
        self._record.update(kwargs)


class _FakeLangfuseClient:
    def __init__(self) -> None:
        self.datasets: dict[str, Any] = {}
        self.items: dict[str, dict[str, Any]] = {}
        self.observations: list[dict[str, Any]] = []
        self.run_evaluations: list[Any] = []
        self.skip_evaluations: set[str] = set()
        self.item_evaluations: dict[str, list[Any]] = {}
        self._trace_counter = 0
        self._current_trace_id: str | None = None

    def create_dataset(self, **kwargs: Any) -> None:
        self.datasets[kwargs["name"]] = kwargs

    def create_dataset_item(self, **kwargs: Any) -> None:
        self.items[kwargs["id"]] = kwargs

    def get_dataset(self, name: str) -> Any:
        remote_items = [
            SimpleNamespace(
                id=item_id,
                input=entry["input"],
                expected_output=entry["expected_output"],
                metadata=entry["metadata"],
                status="ACTIVE",
            )
            for item_id, entry in self.items.items()
            if entry["dataset_name"] == name
        ]
        return SimpleNamespace(items=remote_items, version=None)

    def get_current_trace_id(self) -> str | None:
        return self._current_trace_id

    @contextmanager
    def start_as_current_observation(self, **kwargs: Any) -> Any:
        rec = dict(kwargs)
        self.observations.append(rec)
        yield _DummyObs(rec)

    def run_experiment(
        self,
        *,
        name: str,
        run_name: str | None = None,
        data: list[Any],
        task: Any,
        evaluators: list[Any],
        run_evaluators: list[Any],
        **kwargs: Any,
    ) -> Any:
        del kwargs
        item_results: list[Any] = []
        for item in data:
            self._trace_counter += 1
            trace_id = f"trace-{self._trace_counter}"
            self._current_trace_id = trace_id
            try:
                output = task(item=item)
            except Exception:  # noqa: BLE001
                item_results.append(
                    SimpleNamespace(
                        item=item, output=None, evaluations=[], trace_id=trace_id
                    )
                )
                continue
            evals: list[Any] = []
            for ev_fn in evaluators:
                if item.input["question_id"] in self.skip_evaluations:
                    break
                res = ev_fn(
                    input=item.input,
                    output=output,
                    expected_output=item.expected_output,
                    metadata=item.metadata,
                )
                if isinstance(res, list):
                    evals.extend(res)
                elif res is not None:
                    evals.append(res)
            self.item_evaluations[item.input["question_id"]] = evals
            item_results.append(
                SimpleNamespace(
                    item=item, output=output, evaluations=evals, trace_id=trace_id
                )
            )
        for run_ev in run_evaluators:
            self.run_evaluations.extend(run_ev(item_results=item_results))
        return SimpleNamespace(
            name=name,
            run_name=run_name or f"{name}-run",
            experiment_id="exp-123",
            experiment_url="http://localhost:3000/project/p/experiments/results?baseline=exp-123",
            item_results=item_results,
        )


class _ScriptedUnderstandingModel:
    def __init__(self, responses_by_query_substr: dict[str, str | Exception]) -> None:
        self._responses = responses_by_query_substr
        self.received_prompts: list[tuple[str, str]] = []
        self.call_count = 0

    @property
    def model_name(self) -> str:
        return "fake-understanding-model"

    def understand(self, system_prompt: str, user_prompt: str) -> ModelResponse:
        self.call_count += 1
        self.received_prompts.append((system_prompt, user_prompt))
        for key, value in self._responses.items():
            if key in user_prompt:
                if isinstance(value, Exception):
                    raise value
                return ModelResponse(
                    content=value,
                    usage=TokenUsage(
                        prompt_tokens=200, completion_tokens=80, total_tokens=280
                    ),
                )
        raise AssertionError("Unexpected query")


class _ScriptedJudge:
    def __init__(
        self,
        cfg: UnderstandingJudgeConfig,
        *,
        completeness_results: list[MetricEvaluationResult],
        validity_results: list[MetricEvaluationResult],
    ) -> None:
        self._cfg = cfg
        self._comp = list(completeness_results)
        self._val = list(validity_results)
        self.validity_knowledge_ids_seen: list[list[str]] = []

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
        del rubric, required, claims
        return self._comp.pop(0)

    def evaluate_validity(
        self,
        *,
        rubric: str,
        query: str,
        claims: Sequence[UnderstandingClaim],
        knowledge_units: Sequence[KnowledgeUnit],
    ) -> MetricEvaluationResult:
        del rubric, query, claims
        self.validity_knowledge_ids_seen.append([u.id for u in knowledge_units])
        return self._val.pop(0)


def test_runner_enforces_input_isolation_handles_partial_failure_and_unscoreable(
    tmp_path: Path,
) -> None:
    knowledge = load_knowledge(DEFAULT_KNOWLEDGE_DIR)
    dataset = load_understanding_dataset(
        DEFAULT_UNDERSTANDING_DATASET_PATH, knowledge=knowledge
    )
    judge_cfg = load_judge_config(DEFAULT_UNDERSTANDING_JUDGE_PATH)
    client = _FakeLangfuseClient()

    # Limit to 4 items: U001 (normal), U002 (system fails), U003 (0 claims -> unscoreable validity), U004 (judge fails on validity)
    first, second, third, fourth = dataset.items[:4]
    model = _ScriptedUnderstandingModel(
        {
            first.query: json.dumps(
                response(
                    claim(
                        signals={"keywords": ["고소"]},
                        knowledge_ids=["SEN-07", "DRK-01"],
                    )
                )
            ),
            second.query: UnderstandingError(
                "understand_llm", "http_error", status=503
            ),
            third.query: json.dumps(response()),
            fourth.query: json.dumps(
                response(claim("goal", "아이스라테용 원두를 찾는다."))
            ),
        }
    )

    judge = _ScriptedJudge(
        judge_cfg,
        completeness_results=[
            MetricEvaluationResult(
                status="scored",
                score=0.8,
                verdicts=(JudgeRowVerdict(1, 1, "ok"),),
                expected_count=5,
                llm_calls=1,
                usage=TokenUsage(10, 5, 15),
            ),
            MetricEvaluationResult(
                status="scored",
                score=0.0,
                verdicts=(JudgeRowVerdict(1, 0, "no claims"),),
                expected_count=4,
                llm_calls=0,
            ),
            MetricEvaluationResult(
                status="scored",
                score=1.0,
                verdicts=(JudgeRowVerdict(1, 1, "ok"),),
                expected_count=4,
                llm_calls=1,
                usage=TokenUsage(10, 5, 15),
            ),
        ],
        validity_results=[
            MetricEvaluationResult(
                status="scored",
                score=1.0,
                verdicts=(JudgeRowVerdict(1, 1, "valid"),),
                expected_count=1,
                llm_calls=1,
                usage=TokenUsage(20, 10, 30),
            ),
            MetricEvaluationResult(
                status="unscoreable",
                score=None,
                verdicts=(),
                expected_count=0,
                llm_calls=0,
                error_stage="validate_input",
                error_reason="no_claims_to_evaluate",
            ),
            MetricEvaluationResult(
                status="failed",
                score=None,
                verdicts=(),
                expected_count=1,
                llm_calls=1,
                error_stage="judge_validate",
                error_reason="missing_verdict_ids",
            ),
        ],
    )

    summary = run_understanding_evaluation(
        dataset,
        knowledge=knowledge,
        client=client,  # type: ignore[arg-type]
        model=model,
        judge=judge,
        version="abc1234",
        limit=4,
    )

    # 1. Evaluation data separation: understanding prompts NEVER see generation_context, expected_output, or source_url.
    for item, (sys_prompt, user_prompt) in zip(
        dataset.items[:4], model.received_prompts, strict=True
    ):
        combined = sys_prompt + user_prompt
        assert item.query in user_prompt
        assert item.generation_context not in combined
        assert item.source_url not in combined
        assert (
            "expected_output" not in combined and "generation_context" not in combined
        )

    generation = next(
        obs for obs in client.observations if obs["name"] == "request-understanding"
    )
    source = generation["output"]
    for name in ("completeness-judge", "validity-judge"):
        seen = next(x for x in client.observations if x["name"] == name)
        assert seen["input"]["claims"][0]["signals"] == {"keywords": ["고소"]}

    writer = FakeHub(draft())
    pipeline = writer.pipeline(catalog(bean()))
    pipeline.interpreter = model
    trace = Trace(directory=tmp_path)
    pipeline.recommend(source["query"], trace)
    assert model.received_prompts[-1] == model.received_prompts[0]
    assert (
        generation["metadata"]["prompt_sha256"]
        == trace.data["understanding"]["prompt_sha256"]
    )
    assert (
        source
        == trace.data["understanding"]["output"]
        == json.loads(writer.calls[0])["understanding"]
    )

    # 2. Validity Judge receives union of dataset knowledge_ids AND system-cited knowledge_ids (U001: SEN-07, SEN-08 + DRK-01).
    assert judge.validity_knowledge_ids_seen[0] == ["SEN-07", "SEN-08", "DRK-01"]

    # 3. Partial failure continues processing remaining items; unscoreable & failed excluded from macro averages.
    assert summary.target_count == 4
    assert summary.system_succeeded_count == 3
    assert summary.system_failed_count == 1
    assert summary.completeness_valid_count == 3
    assert summary.completeness_failed_count == 0
    assert summary.completeness_macro == pytest.approx((0.8 + 0.0 + 1.0) / 3)

    assert summary.validity_valid_count == 1
    assert summary.validity_unscoreable_count == 1
    assert summary.validity_failed_count == 1
    assert summary.validity_macro == pytest.approx(1.0)

    # 4. Unscoreable (U003) and failed (U004) validity items do NOT attach numeric validity scores in Langfuse.
    u003_score_names = [ev.name for ev in client.item_evaluations["U003"]]
    assert u003_score_names == ["completeness"]
    u004_score_names = [ev.name for ev in client.item_evaluations["U004"]]
    assert u004_score_names == ["completeness"]

    # 5. Run-level aggregates recorded for both completeness_macro and validity_macro.
    run_eval_map = {ev.name: ev.value for ev in client.run_evaluations}
    assert run_eval_map["completeness_macro"] == pytest.approx((0.8 + 0.0 + 1.0) / 3)
    assert run_eval_map["validity_macro"] == pytest.approx(1.0)


def test_missing_judgments_fail_without_diluting_scores_or_losing_progress() -> None:
    knowledge = load_knowledge()
    dataset = load_understanding_dataset(
        DEFAULT_UNDERSTANDING_DATASET_PATH, knowledge=knowledge
    )
    client = _FakeLangfuseClient()
    client.skip_evaluations.add(dataset.items[2].id)
    scored = MetricEvaluationResult(
        "scored", 1.0, (JudgeRowVerdict(1, 1, "yes"),), 1, 1
    )
    judge = Mock(
        config=load_judge_config(DEFAULT_UNDERSTANDING_JUDGE_PATH),
        evaluate_completeness=Mock(side_effect=[scored, RuntimeError("private")]),
        evaluate_validity=Mock(return_value=scored),
    )
    progress: list[UnderstandingItemOutcome] = []
    summary = run_understanding_evaluation(
        dataset,
        knowledge=knowledge,
        client=client,  # type: ignore[arg-type]
        model=_ScriptedUnderstandingModel({"": json.dumps(response(claim()))}),
        judge=judge,
        version="test",
        limit=3,
        on_progress=lambda done, total, item: progress.append(item),
    )

    assert tuple(progress) == summary.outcomes
    assert summary.system_succeeded_count == 3
    assert summary.completeness_failed_count == 2
    assert summary.validity_failed_count == 1
    assert summary.completeness_valid_count == 1
    assert summary.validity_valid_count == 2
    assert summary.completeness_macro == summary.validity_macro == 1.0
    _, interrupted, skipped = summary.outcomes
    assert (
        interrupted.completeness
        and interrupted.completeness.error_reason == "RuntimeError"
    )
    assert any(
        obs.get("level") == "ERROR" and obs["output"]["status"] == "failed"
        for obs in client.observations
    )
    for result in (skipped.completeness, skipped.validity):
        assert result and result.status == "failed" and result.score is None
        assert result.error_reason == "missing_evaluation_result"
    recorded = {ev.name: ev.metadata for ev in client.run_evaluations}
    for metric, valid in (("completeness_macro", 1), ("validity_macro", 2)):
        assert recorded[metric]["valid_count"] == valid
        assert recorded[metric]["failed_count"] == 3 - valid


def test_sync_is_idempotent_and_detects_remote_drift() -> None:
    knowledge = load_knowledge(DEFAULT_KNOWLEDGE_DIR)
    dataset = load_understanding_dataset(
        DEFAULT_UNDERSTANDING_DATASET_PATH, knowledge=knowledge
    )
    client = _FakeLangfuseClient()

    summary1 = sync_understanding_dataset(client, dataset)  # type: ignore[arg-type]
    summary2 = sync_understanding_dataset(client, dataset)  # type: ignore[arg-type]
    assert summary1.total_items == summary2.total_items == len(dataset.items)
    assert len(client.items) == len(dataset.items)

    ordered, _ = fetch_understanding_dataset_items(client, dataset)  # type: ignore[arg-type]
    assert [it.id for it in ordered] == [
        dataset.langfuse_item_id(it.id) for it in dataset.items
    ]

    # Mutate remote required item to simulate drift.
    client.items[dataset.langfuse_item_id("U001")]["expected_output"]["required"] = [
        "changed"
    ]
    with pytest.raises(EvaluationError) as exc_info:
        fetch_understanding_dataset_items(client, dataset)  # type: ignore[arg-type]
    assert exc_info.value.reason == "dataset_content_mismatch"


def test_no_numeric_result_means_no_average_or_item_score() -> None:
    knowledge = load_knowledge()
    dataset = load_understanding_dataset(
        DEFAULT_UNDERSTANDING_DATASET_PATH, knowledge=knowledge
    )
    client = _FakeLangfuseClient()
    incomplete = MetricEvaluationResult("scored", None, (), 1, 1)
    judge = Mock(
        config=load_judge_config(DEFAULT_UNDERSTANDING_JUDGE_PATH),
        evaluate_completeness=Mock(return_value=incomplete),
        evaluate_validity=Mock(return_value=None),
    )
    summary = run_understanding_evaluation(
        dataset,
        knowledge=knowledge,
        client=client,  # type: ignore[arg-type]
        model=_ScriptedUnderstandingModel({"": json.dumps(response(claim()))}),
        judge=judge,
        version="test",
        limit=1,
    )
    assert summary.system_succeeded_count == 1
    assert summary.completeness_macro is summary.validity_macro is None
    assert summary.completeness_failed_count == summary.validity_failed_count == 1
    assert (
        not client.item_evaluations[dataset.items[0].id] and not client.run_evaluations
    )
