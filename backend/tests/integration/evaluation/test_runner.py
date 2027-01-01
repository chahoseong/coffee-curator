"""Executable specification for dataset sync, Langfuse experiment tracing, and error isolation."""

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock
from uuid import uuid4

import pytest
from langfuse import Langfuse
from langfuse.api.commons.types.dataset_status import DatasetStatus
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from coffee_curator import cli
from coffee_curator.evaluation import metrics as eval_metrics
from coffee_curator.evaluation.adapters.langfuse import (
    fetch_active_dataset_items,
    sync_dataset,
)
from coffee_curator.evaluation.dataset import load_dataset
from coffee_curator.evaluation.models import (
    DEFAULT_DATASET_PATH,
    EvalDataset,
    EvalEvidence,
    EvalItem,
    EvaluationError,
)
from coffee_curator.evaluation.runner import run_evaluation
from coffee_curator.recommendation.models import RecommendationError, RetrievedBean
from tests.fixtures.tracing import in_memory_langfuse


def _sample_dataset() -> EvalDataset:
    return EvalDataset(
        name="coffee-recommendation",
        version="v1",
        snapshot_id="snap-2026",
        source_path=Path("evals/datasets/coffee-recommendation-v1.json"),
        content_sha256="deadbeef1234",
        items=(
            EvalItem(
                id="Q001",
                query="보류 질문",
                reference_context_ids=("100:no1",),
                comparison_product_ids=(),
                question_types=("flavor",),
                expression_tags=("everyday_language",),
                source_product_ids=(),
                domain_knowledge_level="beginner",
                evaluation_status="deferred",
                deferral_reason="근거 부족",
                evidence=(),
                raw_metadata={
                    "evaluation_status": "deferred",
                    "deferral_reason": "근거 부족",
                    "comparison_product_ids": [],
                },
            ),
            EvalItem(
                id="Q002",
                query="고소한 라테 원두 추천해줘",
                reference_context_ids=("100:no1",),
                comparison_product_ids=(),
                question_types=("flavor",),
                expression_tags=("everyday_language",),
                source_product_ids=("100:no1",),
                domain_knowledge_level="beginner",
                evaluation_status="active",
                deferral_reason=None,
                evidence=(
                    EvalEvidence(
                        product_id="100:no1",
                        reason="고소한 노트",
                        excerpts=("견과류",),
                    ),
                ),
                raw_metadata={"comparison_product_ids": []},
            ),
            EvalItem(
                id="Q021",
                query="올드네이버랑 비슷한 원두 추천해줘",
                reference_context_ids=("1245:no6", "1148:no14"),
                comparison_product_ids=("1245:no6",),
                question_types=("comparison",),
                expression_tags=("everyday_language",),
                source_product_ids=("1245:no6", "1148:no14"),
                domain_knowledge_level="beginner",
                evaluation_status="active",
                deferral_reason=None,
                evidence=(),
                raw_metadata={"comparison_product_ids": ["1245:no6"]},
            ),
        ),
    )


def _bean(product_no: int, code: str, *, distance: float = 0.1) -> RetrievedBean:
    return RetrievedBean(
        product_no=product_no,
        code=code,
        snapshot_id="snap-2026",
        page_url=f"https://unspecialty.com/product/detail.html?product_no={product_no}",
        text=f"상품명: 원두 {product_no}:{code}\n컵 노트: 견과류",
        distance=distance,
    )


class _InMemoryDatasetStore:
    """In-memory backing store mimicking Langfuse dataset & item upsert semantics."""

    def __init__(self) -> None:
        self.datasets: dict[str, dict[str, Any]] = {}
        self.items: dict[str, SimpleNamespace] = {}
        self.scores: list[dict[str, Any]] = []

    def attach(self, client: Langfuse, monkeypatch: pytest.MonkeyPatch) -> None:
        def create_dataset(**kwargs: Any) -> SimpleNamespace:
            self.datasets[kwargs["name"]] = kwargs
            return SimpleNamespace(id=f"ds-{kwargs['name']}", name=kwargs["name"])

        def create_dataset_item(**kwargs: Any) -> SimpleNamespace:
            item_id = kwargs["id"]
            record = SimpleNamespace(
                id=item_id,
                dataset_id=f"ds-{kwargs['dataset_name']}",
                dataset_name=kwargs["dataset_name"],
                input=kwargs["input"],
                expected_output=kwargs["expected_output"],
                metadata=kwargs["metadata"],
                status=kwargs["status"],
            )
            self.items[item_id] = record
            return record

        def get_dataset(name: str, **_kwargs: Any) -> SimpleNamespace:
            ds_items = [
                item for item in self.items.values() if item.dataset_name == name
            ]
            return SimpleNamespace(
                id=f"ds-{name}",
                name=name,
                items=ds_items,
                version=datetime(2026, 12, 29, tzinfo=UTC),
            )

        def create_score(**kwargs: Any) -> None:
            self.scores.append(kwargs)

        monkeypatch.setattr(client, "create_dataset", create_dataset)
        monkeypatch.setattr(client, "create_dataset_item", create_dataset_item)
        monkeypatch.setattr(client, "get_dataset", get_dataset)
        monkeypatch.setattr(client, "create_score", create_score)
        monkeypatch.setattr(client, "_get_project_id", lambda: "coffee-curator-project")


def test_sync_dataset_is_idempotent_and_preserves_active_and_deferred_items(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = load_dataset(DEFAULT_DATASET_PATH)
    client, _ = in_memory_langfuse()
    store = _InMemoryDatasetStore()
    store.attach(client, monkeypatch)

    first = sync_dataset(client, dataset)
    second = sync_dataset(client, dataset)

    assert first == second
    assert len(store.items) == len(dataset.items)
    active = [i for i in store.items.values() if i.status == DatasetStatus.ACTIVE]
    archived = [i for i in store.items.values() if i.status == DatasetStatus.ARCHIVED]
    assert len(active) == len(dataset.active_items)
    assert sorted(i.input["question_id"] for i in archived) == [
        item.id for item in dataset.deferred_items
    ]
    assert (
        sum(len(i.expected_output["reference_context_ids"]) for i in active)
        == dataset.active_reference_count
    )
    q002 = store.items["coffee-recommendation-v1:Q002"]
    assert q002.metadata["evidence"]
    client.shutdown()


def test_run_evaluation_creates_single_trace_per_active_item_without_leaking_ground_truth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _sample_dataset()
    client, exporter = in_memory_langfuse()
    store = _InMemoryDatasetStore()
    store.attach(client, monkeypatch)

    seen_queries: list[str] = []
    seen_prompts: list[tuple[str, str]] = []

    embedder = Mock()

    def fake_embed(text: str) -> list[float]:
        seen_queries.append(text)
        return [1.0, 0.0] if "라테" in text else [0.0, 1.0]

    embedder.embed_query.side_effect = fake_embed

    retriever = Mock()

    def fake_search(vector: list[float], *, limit: int) -> list[RetrievedBean]:
        assert limit == 5
        if vector == [1.0, 0.0]:
            return [
                _bean(100, "no1"),
                _bean(200, "no1"),
                _bean(200, "no2"),
                _bean(200, "no3"),
                _bean(200, "no4"),
            ]
        return [
            _bean(1245, "no6"),
            _bean(1148, "no14"),
            _bean(200, "no1"),
            _bean(200, "no2"),
            _bean(200, "no3"),
        ]

    retriever.search.side_effect = fake_search

    generator = Mock()

    def fake_generate(system_prompt: str, user_prompt: str) -> str:
        seen_prompts.append((system_prompt, user_prompt))
        return "추천 답변입니다."

    generator.generate.side_effect = fake_generate

    summary = run_evaluation(
        dataset,
        client=client,
        embedder=embedder,
        retriever=retriever,
        generator=generator,
        indexed_snapshots={"snap-2026"},
        embedding_model="bge-m3",
        chat_model="exaone-4.0-32b",
        version="abc1234",
        run_name="test-run-1",
    )
    client.shutdown()

    # Deferred Q001 must be excluded; only Q002 and Q021 run.
    assert summary.target_count == 2
    assert summary.deferred_count == 1
    assert summary.succeeded_count == 2
    assert [o.question_id for o in summary.outcomes] == ["Q002", "Q021"]

    # Ground-truth evidence/IDs must never be passed into recommendation.
    assert seen_queries == [
        "고소한 라테 원두 추천해줘",
        "올드네이버랑 비슷한 원두 추천해줘",
    ]
    for sys_prompt, usr_prompt in seen_prompts:
        assert "reference_context_ids" not in sys_prompt + usr_prompt
        assert "고소한 노트" not in sys_prompt + usr_prompt

    # Exact metrics: Q002 (1, 0.2, 1.0) and Q021 (1, 0.4, 1.0)
    assert summary.aggregates.retrieval_success_rate == pytest.approx(1.0)
    assert summary.aggregates.precision_macro == pytest.approx(0.3)
    assert summary.aggregates.recall_macro == pytest.approx(1.0)

    # Exactly 1 trace per active item (2 total traces, zero duplicate traces)
    finished = exporter.get_finished_spans()
    trace_ids = {span.context.trace_id for span in finished if span.context is not None}
    assert len(trace_ids) == 2
    span_names = {span.name for span in finished}
    assert {
        "experiment-item-run",
        "experiment-item-task",
        "query-embedding",
        "weaviate-vector-search",
        "answer-generation",
        "experiment-item-evaluation",
    }.issubset(span_names)
    assert "recommendation" not in span_names

    # Run-level scores attached to experiment via dataset_run_id
    run_scores = {
        s["name"]: s["value"] for s in store.scores if s.get("dataset_run_id")
    }
    assert run_scores["retrieval_success_rate_at_5"] == pytest.approx(1.0)
    assert run_scores["context_precision_at_5_macro"] == pytest.approx(0.3)
    assert run_scores["context_recall_at_5_macro"] == pytest.approx(1.0)


def test_run_evaluation_handles_retrieval_failure_and_generation_failure_distinctly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _sample_dataset()
    client, _ = in_memory_langfuse()
    store = _InMemoryDatasetStore()
    store.attach(client, monkeypatch)

    embedder = Mock()

    def fake_embed(text: str) -> list[float]:
        if "라테" in text:
            raise RecommendationError("embed", "http_error", status=503)
        return [0.0, 1.0]

    embedder.embed_query.side_effect = fake_embed

    retriever = Mock()
    retriever.search.return_value = [
        _bean(1245, "no6"),
        _bean(1148, "no14"),
        _bean(200, "no1"),
        _bean(200, "no2"),
        _bean(200, "no3"),
    ]

    generator = Mock()
    generator.generate.side_effect = RecommendationError(
        "generate", "http_error", status=502
    )

    summary = run_evaluation(
        dataset,
        client=client,
        embedder=embedder,
        retriever=retriever,
        generator=generator,
        indexed_snapshots={"snap-2026"},
        embedding_model="bge-m3",
        chat_model="exaone-4.0-32b",
        version="abc1234",
        run_name="error-isolation-run",
    )
    client.shutdown()

    by_id = {o.question_id: o for o in summary.outcomes}
    # Q002 failed embedding -> excluded from retrieval score aggregation
    assert by_id["Q002"].status == "retrieval_failed"
    assert by_id["Q002"].scores is None
    assert by_id["Q002"].error_stage == "embed"
    # Q021 succeeded retrieval but failed generation -> retrieval still scored!
    assert by_id["Q021"].status == "generation_failed"
    assert by_id["Q021"].error_stage == "generate"
    assert by_id["Q021"].scores is not None
    assert by_id["Q021"].scores.success == 1.0
    assert by_id["Q021"].scores.precision == pytest.approx(0.4)
    assert by_id["Q021"].scores.recall == pytest.approx(1.0)

    assert summary.retrieval_failed_count == 1
    assert summary.generation_failed_count == 1
    assert summary.aggregates.success_valid_count == 1
    assert summary.aggregates.retrieval_success_rate == pytest.approx(1.0)
    assert summary.aggregates.precision_macro == pytest.approx(0.4)
    assert summary.aggregates.recall_macro == pytest.approx(1.0)


def test_single_metric_failure_preserves_other_retrieval_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _sample_dataset()
    client, _ = in_memory_langfuse()
    store = _InMemoryDatasetStore()
    store.attach(client, monkeypatch)

    async def boom_precision(*_args: Any, **_kwargs: Any) -> float:
        raise RuntimeError("ragas precision boom")

    monkeypatch.setattr(
        "coffee_curator.evaluation.runner.context_precision", boom_precision
    )

    embedder = Mock()
    embedder.embed_query.return_value = [1.0, 0.0]
    retriever = Mock()
    retriever.search.return_value = [
        _bean(100, "no1"),
        _bean(1245, "no6"),
        _bean(1148, "no14"),
    ]
    generator = Mock()
    generator.generate.return_value = "답변"

    summary = run_evaluation(
        dataset,
        client=client,
        embedder=embedder,
        retriever=retriever,
        generator=generator,
        indexed_snapshots={"snap-2026"},
        embedding_model="bge-m3",
        chat_model="exaone-4.0-32b",
        version="abc1234",
        run_name="metric-failure-run",
    )
    client.shutdown()

    assert summary.metric_error_count == 2
    assert summary.aggregates.precision_macro is None
    assert summary.aggregates.precision_valid_count == 0
    assert summary.aggregates.success_valid_count == 2
    assert summary.aggregates.recall_valid_count == 2
    assert summary.aggregates.retrieval_success_rate == pytest.approx(1.0)
    assert summary.aggregates.recall_macro == pytest.approx(1.0)
    for outcome in summary.outcomes:
        assert outcome.scores is not None
        assert eval_metrics.metric_names(5).precision in outcome.scores.metric_errors


def test_run_evaluation_aborts_before_service_calls_on_snapshot_mismatch() -> None:
    dataset = _sample_dataset()
    client = Mock()
    embedder = Mock()
    retriever = Mock()
    generator = Mock()

    with pytest.raises(EvaluationError) as caught:
        run_evaluation(
            dataset,
            client=client,
            embedder=embedder,
            retriever=retriever,
            generator=generator,
            indexed_snapshots={"wrong-snapshot"},
            embedding_model="bge-m3",
            chat_model="exaone-4.0-32b",
            version="abc1234",
        )

    assert caught.value.stage == "snapshot_check"
    assert caught.value.reason == "snapshot_mismatch"
    client.create_dataset.assert_not_called()
    embedder.embed_query.assert_not_called()
    retriever.search.assert_not_called()
    generator.generate.assert_not_called()


def test_cli_dataset_sync_reports_missing_langfuse_config_without_secrets(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("LANGFUSE_BASE_URL", raising=False)
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)

    status = cli.main(["dataset", "sync"])

    assert status == 2
    err = capsys.readouterr().err
    assert "missing_langfuse_config" in err


def test_connect_langfuse_enables_tracing_even_when_ask_toggle_is_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os
    from functools import partial

    from coffee_curator.evaluation.adapters import langfuse as adapter
    from coffee_curator.evaluation.adapters.langfuse import (
        connect_langfuse,
        safe_shutdown,
    )

    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "false")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", f"pk-lf-eval-toggle-{uuid4().hex}")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-eval-toggle-1234")
    monkeypatch.setattr(
        adapter,
        "Langfuse",
        partial(
            Langfuse,
            tracer_provider=TracerProvider(),
            span_exporter=InMemorySpanExporter(),
        ),
    )
    monkeypatch.setattr(Langfuse, "auth_check", lambda _self: True)

    client, version = connect_langfuse(version="abc1234")
    try:
        assert version == "abc1234"
        with client.start_as_current_observation(name="evaluation") as observation:
            assert observation.trace_id == client.get_current_trace_id()
            assert observation.trace_id and int(observation.trace_id, 16) != 0
        assert os.environ["LANGFUSE_TRACING_ENABLED"] == "false"
    finally:
        safe_shutdown(client)


@pytest.mark.parametrize("top_k", [3, 10])
def test_run_evaluation_parameterizes_item_run_scores_and_cli_labels_by_top_k(
    top_k: int,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset = _sample_dataset()
    client, _ = in_memory_langfuse()
    store = _InMemoryDatasetStore()
    store.attach(client, monkeypatch)

    embedder = Mock()
    embedder.embed_query.return_value = [1.0, 0.0]

    retriever = Mock()

    def fake_search(_vector: list[float], *, limit: int) -> list[RetrievedBean]:
        assert limit == top_k
        # Include Q002's reference (100:no1) plus fillers up to top_k
        beans = [_bean(100, "no1")]
        beans.extend(_bean(300, f"no{i}") for i in range(1, top_k))
        return beans

    retriever.search.side_effect = fake_search

    generator = Mock()
    generator.generate.return_value = "추천 답변"

    summary = run_evaluation(
        dataset,
        client=client,
        embedder=embedder,
        retriever=retriever,
        generator=generator,
        indexed_snapshots={"snap-2026"},
        embedding_model="bge-m3",
        chat_model="exaone-4.0-32b",
        version="abc1234",
        top_k=top_k,
        limit=1,
        run_name=f"top-{top_k}-run",
    )
    client.shutdown()

    names = eval_metrics.metric_names(top_k)
    assert summary.top_k == top_k
    assert summary.aggregates.retrieval_success_rate == pytest.approx(1.0)
    assert summary.aggregates.precision_macro == pytest.approx(1.0 / top_k)
    assert summary.aggregates.recall_macro == pytest.approx(1.0)

    item_score_names = {
        s["name"] for s in store.scores if s.get("trace_id") is not None
    }
    assert item_score_names == {names.success, names.precision, names.recall}

    run_scores = {
        s["name"]: s["value"] for s in store.scores if s.get("dataset_run_id")
    }
    assert set(run_scores) == {
        names.success_rate,
        names.precision_macro,
        names.recall_macro,
    }
    assert run_scores[names.precision_macro] == pytest.approx(1.0 / top_k)

    # Verify CLI output labels match summary.top_k
    from coffee_curator.recommendation.adapters import openai_service_hub as hub_mod
    from coffee_curator.recommendation.adapters import weaviate as weaviate_mod

    fake_hub = Mock()
    fake_hub.embedding_model = "bge-m3"
    fake_hub.chat_model = "exaone-4.0-32b"
    fake_hub.__enter__ = Mock(return_value=fake_hub)
    fake_hub.__exit__ = Mock(return_value=None)
    fake_retriever = Mock()
    fake_retriever.indexed_snapshot_ids.return_value = {"snap-2026"}
    fake_client = Mock()
    monkeypatch.setattr(
        "coffee_curator.evaluation.dataset.load_dataset", lambda _p: dataset
    )
    monkeypatch.setattr(
        weaviate_mod.WeaviateRetriever, "from_environment", lambda: fake_retriever
    )
    monkeypatch.setattr(hub_mod.OpenAIServiceHub, "from_environment", lambda: fake_hub)
    monkeypatch.setattr(
        "coffee_curator.evaluation.adapters.langfuse.connect_langfuse",
        lambda: (fake_client, "abc1234"),
    )
    monkeypatch.setattr(
        "coffee_curator.evaluation.adapters.langfuse.safe_shutdown", lambda _c: None
    )
    monkeypatch.setattr(
        "coffee_curator.evaluation.runner.run_evaluation",
        lambda *_args, **_kwargs: summary,
    )

    exit_code = cli.main(["evaluate", "--top-k", str(top_k), "--limit", "1"])
    assert exit_code == 0
    stdout = capsys.readouterr().out
    assert f"Retrieval Success Rate@{top_k}:" in stdout
    assert f"Precision@{top_k} (Macro):" in stdout
    assert f"Recall@{top_k} (Macro):" in stdout


def test_run_evaluation_overwrites_stale_langfuse_items_with_local_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _sample_dataset()
    client, _ = in_memory_langfuse()
    store = _InMemoryDatasetStore()
    store.attach(client, monkeypatch)

    # Seed Langfuse store with SAME question IDs but stale query & wrong references
    store.items["coffee-recommendation-v1:Q002"] = SimpleNamespace(
        id="coffee-recommendation-v1:Q002",
        dataset_id="ds-coffee-recommendation-v1",
        dataset_name="coffee-recommendation-v1",
        input={"question_id": "Q002", "query": "오래된 질문"},
        expected_output={"reference_context_ids": ["999:stale"]},
        metadata={"question_id": "Q002", "comparison_product_ids": []},
        status=DatasetStatus.ACTIVE,
    )

    seen_queries: list[str] = []

    def fake_embed(query: str) -> list[float]:
        seen_queries.append(query)
        return [1.0, 0.0]

    embedder = Mock()
    embedder.embed_query.side_effect = fake_embed
    retriever = Mock()
    retriever.search.return_value = [_bean(100, "no1"), _bean(200, "no1")]
    generator = Mock()
    generator.generate.return_value = "추천 답변"

    summary = run_evaluation(
        dataset,
        client=client,
        embedder=embedder,
        retriever=retriever,
        generator=generator,
        indexed_snapshots={"snap-2026"},
        embedding_model="bge-m3",
        chat_model="exaone-4.0-32b",
        version="abc1234",
        limit=1,
        run_name="stale-overwrite-run",
    )
    client.shutdown()

    assert seen_queries == ["고소한 라테 원두 추천해줘"]
    assert summary.aggregates.retrieval_success_rate == pytest.approx(1.0)
    assert summary.aggregates.recall_macro == pytest.approx(1.0)


def test_fetch_active_dataset_items_aborts_on_remote_content_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _sample_dataset()
    client, _ = in_memory_langfuse()
    store = _InMemoryDatasetStore()
    store.attach(client, monkeypatch)
    sync_dataset(client, dataset)

    # Mutate stored remote item after sync to simulate stale/divergent Langfuse data
    store.items["coffee-recommendation-v1:Q002"].expected_output = {
        "reference_context_ids": ["999:stale"]
    }

    with pytest.raises(EvaluationError) as caught:
        fetch_active_dataset_items(client, dataset)
    client.shutdown()

    assert caught.value.stage == "load_langfuse_dataset"
    assert caught.value.reason == "dataset_content_mismatch"
    assert "Q002" in (caught.value.detail or "")


def test_run_evaluation_aborts_before_model_calls_when_sync_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _sample_dataset()
    client, _ = in_memory_langfuse()
    monkeypatch.setattr(
        client,
        "create_dataset",
        Mock(side_effect=RuntimeError("langfuse unavailable")),
    )
    embedder = Mock()
    retriever = Mock()
    generator = Mock()

    with pytest.raises(EvaluationError) as caught:
        run_evaluation(
            dataset,
            client=client,
            embedder=embedder,
            retriever=retriever,
            generator=generator,
            indexed_snapshots={"snap-2026"},
            embedding_model="bge-m3",
            chat_model="exaone-4.0-32b",
            version="abc1234",
        )
    client.shutdown()

    assert caught.value.stage == "sync_dataset"
    embedder.embed_query.assert_not_called()
    retriever.search.assert_not_called()
    generator.generate.assert_not_called()


def test_cli_evaluate_rejects_removed_skip_sync_option() -> None:
    with pytest.raises(SystemExit) as caught:
        cli.main(["evaluate", "--skip-sync"])

    assert caught.value.code == 2
