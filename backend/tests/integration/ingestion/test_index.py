import json
from pathlib import Path
from unittest.mock import Mock

import httpx2
import pytest

from coffee_curator import cli
from coffee_curator.ingestion import index
from coffee_curator.ingestion.adapters import postgres
from coffee_curator.ingestion.adapters.openai_service_hub import OpenAIServiceHub
from coffee_curator.ingestion.adapters.weaviate import WeaviateIndex
from coffee_curator.ingestion.ports import IndexFailure
from tests.fixtures.postgres import Database
from tests.fixtures.products import provide_products


def test_failed_batch_preserves_index_and_records_batch_and_products_without_secrets(
    cli_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    batch_size = index.EMBED_BATCH_SIZE
    provide_products(monkeypatch, batch_size + 2)
    sent_batches: list[list[str]] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        batch: list[str] = json.loads(request.content)["input"]
        sent_batches.append(batch)
        if len(sent_batches) == 2:
            return httpx2.Response(403, text="access_token=private-response")
        return httpx2.Response(
            200,
            json={
                "data": [
                    {"index": i, "embedding": [0.01] * 1024} for i in range(len(batch))
                ]
            },
        )

    hub = OpenAIServiceHub(
        "https://example.invalid/v1",
        "bge-m3",
        "private-key",
        transport=httpx2.MockTransport(handle),
    )
    monkeypatch.setattr(OpenAIServiceHub, "from_environment", lambda: hub)
    store = Mock()
    monkeypatch.setattr(WeaviateIndex, "from_environment", lambda: store)

    status = cli.main(["index"])

    assert status == 1
    assert [len(b) for b in sent_batches] == [batch_size, 2]
    store.replace.assert_not_called()

    output = capsys.readouterr()
    assert "Index: unchanged" in output.out
    report = (cli_root / index.ERROR_FILE).read_text(encoding="utf-8")
    record = json.loads(report)
    assert record["run_id"] in output.out
    assert record["snapshot_id"] == "snapshot"
    assert (record["stage"], record["status"], record["batch_index"]) == (
        "embed",
        403,
        2,
    )
    assert (
        record["prepared"],
        record["embedded"],
        record["embed_requests"],
        record["replacement"],
    ) == (batch_size + 2, batch_size, 2, "unchanged")
    assert record["products"] == [
        {"product_no": 11, "code": str(i)} for i in (batch_size, batch_size + 1)
    ]
    for secret in ("private-key", "private-response", "Hidden doc"):
        assert secret not in report + output.out + output.err


def test_unknown_publish_failure_reports_unknown_in_cli_and_jsonl(
    cli_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    provide_products(monkeypatch, 1)

    hub = OpenAIServiceHub(
        "https://example.invalid/v1",
        "bge-m3",
        "private-key",
        transport=httpx2.MockTransport(
            lambda request: httpx2.Response(
                200, json={"data": [{"index": 0, "embedding": [0.01] * 1024}]}
            )
        ),
    )
    store = Mock()
    store.replace.side_effect = IndexFailure(
        "publish", "TimeoutError", replacement="unknown"
    )
    monkeypatch.setattr(OpenAIServiceHub, "from_environment", lambda: hub)
    monkeypatch.setattr(WeaviateIndex, "from_environment", lambda: store)

    status = cli.main(["index"])

    assert status == 1
    output = capsys.readouterr()
    assert "Index: unknown" in output.out
    record = json.loads((cli_root / index.ERROR_FILE).read_text(encoding="utf-8"))
    assert record["stage"] == "publish"
    assert record["replacement"] == "unknown"


def test_empty_database_cannot_clear_current_index(database: Database) -> None:
    model, store = Mock(), Mock()

    result = index.run(model, store)

    assert result.replacement == "unchanged"
    assert result.failure and result.failure.stage == "read"
    model.embed_batch.assert_not_called()
    store.replace.assert_not_called()


def test_external_http_hub_url_fails_before_contacting_databases(
    cli_root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("HUB_API_KEY", "secret-key")
    monkeypatch.setenv("HUB_BASE_URL", "http://open.hasa.re.kr/v1")
    monkeypatch.setenv("HUB_EMBEDDING_MODEL", "bge-m3")
    connect = Mock(side_effect=AssertionError("unexpected_connection"))
    monkeypatch.setattr(postgres, "connect", connect)
    monkeypatch.setattr(WeaviateIndex, "from_environment", connect)

    assert cli.main(["index"]) == 2
    connect.assert_not_called()
    output = capsys.readouterr()
    report_text = (cli_root / index.ERROR_FILE).read_text(encoding="utf-8")
    assert "secret-key" not in report_text + output.out + output.err
    report = json.loads(report_text)
    assert report["stage"] == "configure"
    assert report["reason"] == "invalid_hub_url"
    assert report["replacement"] == "unchanged"
    assert report["run_id"] in output.out
