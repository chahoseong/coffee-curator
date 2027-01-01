import json
from contextlib import nullcontext
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from coffee_curator import bootstrap, cli
from coffee_curator.bootstrap import Runtime
from coffee_curator.tracing import Trace
from coffee_curator.web.app import create_app
from tests.fixtures.curation import (
    GUIDE,
    FakeHub,
    bean,
    catalog,
    claim,
    draft,
    response,
)


def fixture(hub: FakeHub, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Runtime:
    service = Runtime(hub.pipeline(catalog(bean())))
    monkeypatch.setattr(service, "trace", lambda: Trace(directory=tmp_path))
    return service


def test_api_card_detail_snapshot_and_retry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    hub = FakeHub(
        response(claim("drinking_context", "블랙")),
        draft(),
        {**GUIDE, "paragraphs": ["", "  "]},
        GUIDE,
        response(claim("drinking_context", "블랙")),
        "bad response",
        response(
            claim(
                "missing_info", epistemic_type="uncertain", question="취향이 궁금해요."
            )
        ),
    )
    service = fixture(hub, monkeypatch, tmp_path)
    monkeypatch.setattr(service, "readings", tmp_path / "cache")
    with TestClient(create_app(service)) as client:
        assert "원두 추천받기" in client.get("/").text
        assert client.get("/.env").status_code == 404
        assert client.get("/app.js").status_code == 200
        path = "/api/recommendations"
        assert client.post(path, json={"query": "  "}).status_code == 422
        r = client.post(path, json={"query": "블랙"})
        assert r.status_code == 200
        data = r.json()
        assert data["cards"][0]["product"]["source"]["S1"]
        body = {"snapshot": "snapshot", "recommendation_id": data["run_id"]}
        url = "/api/products/11:1/commentary"
        assert client.post(url, json={**body, "snapshot": "old"}).status_code == 409
        assert (
            client.post("/api/products/unknown/commentary", json=body).status_code
            == 404
        )
        invalid = client.post(url, json=body)
        assert invalid.status_code == 503 and "run_id" in invalid.json()["detail"]
        assert not client.post(url, json=body).json()["cached"]
        assert client.post(url, json=body).json()["cached"]
        assert len(hub.calls) == 4
        failed = client.post(path, json={"query": "블랙"})
        assert failed.status_code == 503 and "run_id" in failed.json()["detail"]
        assert "bad response" not in failed.text
        assert client.post(path, json={"query": "추천"}).json()["mode"] == "clarify"


def test_cli_and_api_share_contract(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    hub = FakeHub(
        response(claim("drinking_context", "드립")),
        draft(),
        response(claim("drinking_context", "드립")),
        draft(),
    )
    runtime = fixture(hub, monkeypatch, tmp_path)
    monkeypatch.setattr(bootstrap, "runtime", lambda **kwargs: nullcontext(runtime))
    assert cli.main(["curate", "드립", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["cards"][0]["product"]["id"] == "11:1"
    assert cli.main(["curate", "드립"]) == 0
    assert "https://unspecialty.com/" in capsys.readouterr().out
    assert cli.main(["curate", " "]) == 2
