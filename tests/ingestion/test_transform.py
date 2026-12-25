import json
from collections.abc import Callable
from pathlib import Path
from unittest.mock import Mock

import pytest

from coffee_curator.ingestion import cli, postgres, transform
from coffee_curator.ingestion.models import CoffeeProduct

type Factory = Callable[..., str]


def test_catalog_promotion_and_coffee_category_must_both_qualify(
    tmp_path: Path, snapshot_factory: Factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot_id = snapshot_factory(
        [
            {},
            {"category": "goods"},
            {"category": "easy"},
            {"category": "blend", "name": "A", "availability": {"available": False}},
        ]
    )
    saved: list[CoffeeProduct] = []
    monkeypatch.setattr(postgres, "replace", saved.extend)
    result = transform.run(snapshot_id, tmp_path)
    assert result.replaced
    assert (result.total, result.excluded, result.transformed) == (4, 2, 2)
    assert [(p.name, p.source.code) for p in saved] == [("Bean 0", "no0"), ("A", "no3")]
    assert saved[1].source.path == "categories/004.json" and saved[1].source.index == 0
    assert saved[1].source.snapshot_id == snapshot_id
    assert saved[1].source.page_url.endswith("product_no=41")


@pytest.mark.parametrize(
    ("event", "category", "reason"),
    [
        ("스페셜 월픽", "single-origin", "no_coffee_products"),
        ("스페셜 월픽", "unspecialty-blend", "no_coffee_products"),
        ("월픽", "easy", "no_coffee_products"),
        ("기타 행사", "single-origin", "unrecognized_event"),
        ("월픽", "mystery", "unrecognized_coffee_category"),
    ],
)
def test_no_or_uncertain_beans_prevent_database_replacement(
    event: str,
    category: str,
    reason: str,
    tmp_path: Path,
    snapshot_factory: Factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot_id = snapshot_factory([{"category": category}], event)
    save = Mock()
    monkeypatch.setattr(postgres, "replace", save)
    result = transform.run(snapshot_id, tmp_path)
    assert not result.replaced
    assert result.failures[0]["reason"] == reason
    save.assert_not_called()


def test_reported_storage_failures_never_expose_the_original_database_message(
    tmp_path: Path,
    snapshot_factory: Factory,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    snapshot_id = snapshot_factory([{}])
    failure = postgres.StorageError("connect", "OperationalError")
    failure.__cause__ = OSError("postgresql://user:top-secret@localhost/coffee_curator")
    monkeypatch.setattr(postgres, "replace", Mock(side_effect=failure))
    assert cli.main(["transform", snapshot_id, "--snapshot-root", str(tmp_path)]) == 1
    log = transform.ERROR_FILE.read_text(encoding="utf-8")
    captured = capsys.readouterr()
    assert "top-secret" not in log + captured.err + captured.out
    assert json.loads(log)["context"]["stage"] == "connect"


def test_partial_snapshot_with_a_failed_category_cannot_reach_storage(
    tmp_path: Path,
    source_request: Mock,
    source_documents: dict[str, bytes | BaseException],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from coffee_curator.ingestion import collect, snapshots, unspecialty

    url = unspecialty.category_url("blend")
    assert url is not None
    source_documents[url] = b"not json"
    result = collect.run(tmp_path)
    assert snapshots.inspect(tmp_path, result.snapshot.id).status == "incomplete"
    save = Mock()
    monkeypatch.setattr(postgres, "replace", save)
    assert (
        transform.run(result.snapshot.id, tmp_path).failures[0]["reason"]
        == "incomplete"
    )
    save.assert_not_called()


def test_all_product_failures_can_be_diagnosed_after_cli_exit_and_correct_items_still_run(
    tmp_path: Path,
    snapshot_factory: Factory,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    snapshot_id = snapshot_factory(
        [
            {
                "name": "First",
                "detail": {"gauges": [{"label": "산미", "value": 6, "max": 5}]},
            },
            {"title": "Valid product"},
            {
                "title": "Last",
                "detail": {
                    "specs": [{"label": "로스팅", "value": "Light #bad?token=secret"}]
                },
            },
        ]
    )
    save = Mock()
    monkeypatch.setattr(postgres, "replace", save)
    assert cli.main(["transform", snapshot_id, "--snapshot-root", str(tmp_path)]) == 1
    captured = capsys.readouterr()
    assert "transformed: 1" in captured.out
    assert "Database replaced: no" in captured.out
    save.assert_not_called()
    log = transform.ERROR_FILE.read_text(encoding="utf-8")
    records = [json.loads(line) for line in log.splitlines()]
    assert len(records) == 2
    assert len({r["run_id"] for r in records}) == 1
    assert all(r["context"]["snapshot_id"] == snapshot_id for r in records)
    first, last = [r["context"] for r in records]
    assert (first["product_no"], first["code"], first["name"]) == (41, "no0", "First")
    assert (first["path"], first["location"]) == ("categories/001.json", "/products/0")
    assert first["field"] == "detail.gauges[0].value" and first["value"] == 6
    assert first["stage"] == "normalize" and "1_to_5" in first["reason"]
    assert last["code"] == "no2" and last["location"] == "/products/2"
    assert last["reason"] == "invalid_roasting_specification"
    assert "secret" not in log + captured.err


def test_catalog_and_detail_must_resolve_to_one_product_in_the_same_category(
    tmp_path: Path, snapshot_factory: Factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot_id = snapshot_factory(
        [{}, {}],
        summaries=[
            {"code": "no0", "category": "special-single"},
            {"code": "no3", "category": "single-origin"},
        ],
    )
    save = Mock()
    monkeypatch.setattr(postgres, "replace", save)
    result = transform.run(snapshot_id, tmp_path)
    assert {problem["reason"] for problem in result.failures} == {
        "catalog_category_mismatch",
        "missing_catalog_product",
        "missing_detail_product",
    }
    save.assert_not_called()


def test_changed_or_unpublished_input_is_refused_before_database_access(
    tmp_path: Path, snapshot_factory: Factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot_id = snapshot_factory([{}])
    save = Mock()
    monkeypatch.setattr(postgres, "replace", save)
    directory = tmp_path / snapshot_id
    (directory / "categories/001.json").write_bytes(b"{}")
    assert transform.run(snapshot_id, tmp_path).failures[0]["stage"] == "inspect"
    (directory / "manifest.json").unlink()
    assert (
        transform.run(snapshot_id, tmp_path).failures[0]["reason"]
        == "manifest_not_published"
    )
    save.assert_not_called()
