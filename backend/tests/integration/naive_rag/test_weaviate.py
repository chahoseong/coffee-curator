import json

import httpx2
import pytest
from weaviate import WeaviateClient

from coffee_curator import cli
from coffee_curator.ingestion.adapters.weaviate import WeaviateIndex
from coffee_curator.recommendation.adapters.openai_service_hub import OpenAIServiceHub
from tests.fixtures.weaviate import indexed_bean


def test_cli_ask_outputs_only_generated_answer_and_hides_info_logs_by_default(
    vector_db: WeaviateClient,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vec = [1.0] + [0.0] * 1023
    WeaviateIndex.from_environment().replace(
        [indexed_bean(1, vec), indexed_bean(2, [0.9, 0.1] + [0.0] * 1022)]
    )

    def respond(request: httpx2.Request) -> httpx2.Response:
        if str(request.url).endswith("/embeddings"):
            return httpx2.Response(200, json={"data": [{"index": 0, "embedding": vec}]})
        payload = json.loads(request.content)
        assert "원두 1" in payload["messages"][1]["content"]
        return httpx2.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": (
                                "고소한 라테에 원두 1을 추천합니다.\n"
                                "출처: https://unspecialty.com/product/detail.html?product_no=101"
                            )
                        }
                    }
                ]
            },
        )

    hub = OpenAIServiceHub(
        "https://hub.test/v1",
        "bge-m3",
        "exaone-4.0-32b",
        "secret-key",
        transport=httpx2.MockTransport(respond),
    )
    monkeypatch.setattr(OpenAIServiceHub, "from_environment", lambda: hub)

    status = cli.main(["ask", "고소한 라테 원두 추천해 주세요"])

    assert status == 0
    captured = capsys.readouterr()
    assert captured.out == (
        "고소한 라테에 원두 1을 추천합니다.\n"
        "출처: https://unspecialty.com/product/detail.html?product_no=101\n"
    )
    assert "원두 2" not in captured.out
    assert captured.err == ""
    assert "secret-key" not in captured.out + captured.err
