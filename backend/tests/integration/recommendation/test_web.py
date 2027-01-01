"""Public web and curate contracts with a scripted model behind the real pipeline."""

import json
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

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

RECOMMEND = "/api/recommendations"
COMMENTARY = "/api/products/11:1/commentary"
DETAIL = {"snapshot": "snapshot", "recommendation_id": "a" * 32}


def runtime(hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Runtime:
    service = Runtime(
        hub.pipeline(catalog(bean(), bean(2, available=False))),
        readings=tmp_path / "readings",
    )
    monkeypatch.setattr(service, "trace", lambda: Trace(directory=tmp_path))
    return service


def test_only_frontend_files_are_public_on_trusted_hosts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with TestClient(create_app(runtime(FakeHub(), tmp_path, monkeypatch))) as client:
        assert "원두 추천받기" in client.get("/").text
        assert client.get("/app.js").status_code == 200
        assert client.get("/.env").status_code == 404
        assert (
            client.get("/knowledge/coffee/brewing-and-drinking.md").status_code == 404
        )
        assert client.get("/", headers={"host": "untrusted.example"}).status_code == 400


@pytest.mark.parametrize(
    "payload",
    [
        {"query": "  "},
        pytest.param({"query": "가" * 1601}, id="too-long"),
        {"query": "드립", "history": []},
    ],
)
def test_invalid_requests_are_rejected_before_model_calls(
    payload: dict[str, object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = FakeHub()
    with TestClient(create_app(runtime(hub, tmp_path, monkeypatch))) as client:
        assert client.post(RECOMMEND, json=payload).status_code == 422
    assert not hub.calls


def test_max_length_request_can_return_a_clarifying_question(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = FakeHub(
        response(
            claim("missing_info", epistemic_type="uncertain", question="어떤 맛인가요?")
        )
    )
    with TestClient(create_app(runtime(hub, tmp_path, monkeypatch))) as client:
        reply = client.post(RECOMMEND, json={"query": "가" * 1600})
    assert reply.status_code == 200
    assert reply.json()["mode"] == "clarify" and reply.json()["cards"] == []


@pytest.mark.parametrize(
    ("path", "body", "status"),
    [
        ("/api/products/unknown/commentary", DETAIL, 404),
        ("/api/products/11:2/commentary", DETAIL, 404),
        (COMMENTARY, {**DETAIL, "snapshot": "old"}, 409),
        (COMMENTARY, {**DETAIL, "recommendation_id": "invalid"}, 422),
    ],
)
def test_unavailable_products_stale_snapshots_and_invalid_ids_do_not_trigger_writing(
    path: str,
    body: dict[str, str],
    status: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hub = FakeHub()
    with TestClient(create_app(runtime(hub, tmp_path, monkeypatch))) as client:
        assert client.post(path, json=body).status_code == status
    assert not hub.calls


@pytest.mark.parametrize("stage", ["understanding", "mediation", "writing"])
def test_failure_exposes_a_diagnostic_id_and_allows_a_fresh_retry(
    stage: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parsed = response(claim("drinking_context", "블랙"))
    bad = "private provider output"
    if stage == "writing":
        path, body = COMMENTARY, DETAIL
        hub = FakeHub(bad, GUIDE)
    else:
        path, body = RECOMMEND, {"query": "블랙"}
        hub = (
            FakeHub(bad, parsed, draft())
            if stage == "understanding"
            else FakeHub(parsed, bad, parsed, draft())
        )
    with TestClient(create_app(runtime(hub, tmp_path, monkeypatch))) as client:
        failed = client.post(path, json=body)
        assert failed.status_code == 503 and bad not in failed.text
        detail = failed.json()["detail"]
        assert detail["message"] and detail["run_id"]
        trace = json.loads((tmp_path / f"{detail['run_id']}.json").read_bytes())
        assert trace["failure"]["stage"] == stage
        retried = client.post(path, json=body)
        assert retried.status_code == 200
        assert retried.json()["run_id"] != detail["run_id"]
        if stage == "writing":
            assert not retried.json()["cached"]
            assert client.post(path, json=body).json()["cached"]
            assert len(hub.calls) == 2
        else:
            assert retried.json()["mode"] == "pick"


def test_cli_json_and_api_agree_except_for_run_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    parsed = response(claim("drinking_context", "드립"))
    service = runtime(FakeHub(parsed, draft(), parsed, draft()), tmp_path, monkeypatch)
    monkeypatch.setattr(bootstrap, "runtime", lambda **kwargs: nullcontext(service))
    with TestClient(create_app(service)) as client:
        api = client.post(RECOMMEND, json={"query": "드립"})
    assert api.status_code == 200
    assert cli.main(["curate", "드립", "--json"]) == 0
    terminal, web = json.loads(capsys.readouterr().out), api.json()
    assert terminal.pop("run_id") != web.pop("run_id")
    assert terminal == web
    assert terminal["cards"][0]["product"]["id"] == "11:1"


def test_cli_text_shows_matching_options_and_link_and_failure_hides_provider_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    service = runtime(
        FakeHub(
            response(claim("required", conditions={"grams": 100})),
            draft(),
            "private provider output",
        ),
        tmp_path,
        monkeypatch,
    )
    monkeypatch.setattr(bootstrap, "runtime", lambda **kwargs: nullcontext(service))
    assert cli.main(["curate", "100g"]) == 0
    text = capsys.readouterr().out
    assert "100g" in text and "200g" not in text and "https://unspecialty.com/" in text
    assert cli.main(["curate", "드립", "--json"]) == 1
    output = capsys.readouterr()
    assert not output.out and "private provider output" not in output.err
    assert "understanding" in output.err and "실행 ID" in output.err


@pytest.mark.parametrize(
    "args", [[" "], ["드립", "--top-k", "0"], ["드립", "--request-delay", "-1"]]
)
def test_invalid_cli_arguments_fail_before_startup(
    args: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    start = Mock()
    monkeypatch.setattr(bootstrap, "runtime", start)
    assert cli.main(["curate", *args]) == 2
    start.assert_not_called()
