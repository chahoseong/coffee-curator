"""Run the default FastAPI lifespan, adapters and pipeline in an isolated project."""

import json
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient
from weaviate import WeaviateClient

from coffee_curator.ingestion import transform
from coffee_curator.ingestion.adapters import postgres, snapshots
from coffee_curator.ingestion.adapters.weaviate import WeaviateIndex
from coffee_curator.ingestion.documents import build
from coffee_curator.ingestion.ports import EmbeddedDocument
from coffee_curator.paths import ROOT
from coffee_curator.understanding.adapters.openai_service_hub import RequestPacer
from coffee_curator.web.app import create_app
from tests.fixtures.curation import GUIDE, choice, claim, draft, response
from tests.fixtures.hub import LocalHub
from tests.fixtures.postgres import Database
from tests.fixtures.snapshots import SnapshotFactory


@pytest.fixture
def indexed_snapshot(
    snapshot_factory: SnapshotFactory, database: Database, vector_db: WeaviateClient
) -> str:
    # Nine eligible beans overflow the eight slots. The closest result (no0)
    # is over budget. Without vector retrieval no9 would miss the cut.
    small = {"option": "100g", "price": 9000, "available": True, "selling": True}
    factory = replace(snapshot_factory, root=snapshots.DEFAULT_ROOT)
    version = factory(
        [
            {
                "detail": {"story": [f"원두 {i}의 고소한 곡물 향"]},
                "availability": {
                    "listed": True,
                    "available": True,
                    "variants": [
                        small,
                        {
                            **small,
                            "option": "200g",
                            "price": 20001 if i == 0 else 20000,
                        },
                    ],
                },
            }
            for i in range(10)
        ]
    )
    transformed = transform.run(version)
    assert transformed.replaced, transformed.failures
    # The Hub returns [1, 0, ...]. Smaller second coordinates are nearer.
    distance_order = [
        "no0",
        "no9",
        "no8",
        "no7",
        "no6",
        "no5",
        "no4",
        "no3",
        "no2",
        "no1",
    ]
    WeaviateIndex.from_environment().replace(
        [
            EmbeddedDocument(
                build(p),
                [1.0, float(distance_order.index(p.source.code))] + [0.0] * 1022,
            )
            for p in postgres.read_products()
        ]
    )
    return version


def test_recommend_then_open_the_selected_beans_commentary(
    indexed_snapshot: str, local_hub: LocalHub, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Skip only the production delay between provider calls.
    monkeypatch.setattr(RequestPacer, "wait", lambda self: None)
    query = "부드러운 모닝 커피, 200g 한 봉지에 2만 원 이내"
    local_hub.replies = [
        response(
            claim("required", conditions={"grams": 200, "max_price": 20000}),
            claim(signals={"experience": "부드러운 모닝 커피"}),
        ),
        draft(
            {
                **choice(),
                "name": "Bean 9",
                "roastery": "Test Roaster",
                "evidence": ["S1"],
            }
        ),
        GUIDE,
    ]
    with TestClient(create_app()) as client:
        reply = client.post("/api/recommendations", json={"query": query})
        assert reply.status_code == 200, reply.text
        result = reply.json()
        assert result["mode"] == "pick" and not result["notices"]
        assert local_hub.batches == [["부드러운 모닝 커피"]]
        understanding, mediation = local_hub.prompts
        assert query in understanding
        candidates = json.loads(mediation)["candidates"]
        assert candidates[0]["name"] == "Bean 9"
        assert "Bean 0" not in {c["name"] for c in candidates}

        (card,) = result["cards"]
        product = card["product"]
        assert product["id"] == "41:no9" and product["snapshot"] == indexed_snapshot
        assert (
            product["url"]
            == "https://unspecialty.com/product/detail.html?product_no=41"
        )
        assert (
            card["evidence"]["S1"]
            == product["source"]["S1"]
            == "원두 9의 고소한 곡물 향"
        )
        assert [o["grams"] for o in product["offers"]] == [100, 200]
        assert (
            card["matching"]
            == candidates[0]["options"]
            == [{"label": "200g", "grams": 200, "price": 20000}]
        )

        reading = client.post(
            f"/api/products/{product['id']}/commentary",
            json={
                "snapshot": product["snapshot"],
                "recommendation_id": result["run_id"],
            },
        )
        assert reading.status_code == 200, reading.text
        detail = reading.json()
        assert not detail["cached"] and detail["guide"]["title"] == GUIDE["title"]
        assert json.loads(local_hub.prompts[-1])["bean"]["source"] == product["source"]
        assert query not in local_hub.prompts[-1]

    runs = ROOT / ".cache/curator/runs"
    record = json.loads((runs / f"{detail['run_id']}.json").read_bytes())
    assert record["recommendation_id"] == result["run_id"]
    assert record["product"] == product["id"]
    assert (runs / f"{result['run_id']}.json").is_file()
