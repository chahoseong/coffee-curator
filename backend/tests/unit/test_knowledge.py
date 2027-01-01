"""Unit tests for the shared coffee domain knowledge loader."""

from pathlib import Path

import pytest

from coffee_curator.knowledge import (
    DEFAULT_KNOWLEDGE_DIR,
    KnowledgeError,
    load_knowledge,
)


def test_published_knowledge_ids_remain_available_in_canonical_order() -> None:
    repo = load_knowledge(DEFAULT_KNOWLEDGE_DIR)

    expected_ids = (
        *(f"SEN-{i:02d}" for i in range(1, 11)),
        *(f"DRK-{i:02d}" for i in range(1, 6)),
        *(f"RST-{i:02d}" for i in range(1, 6)),
    )
    assert tuple(uid for uid in repo.ids if uid in expected_ids) == expected_ids
    assert len(set(repo.ids)) == len(repo.ids)

    drk04 = repo.get("DRK-04")
    assert drk04 is not None
    assert "우유" in drk04.title
    assert "우유" in drk04.body
    assert not drk04.body.endswith("---")

    prompt_text = drk04.format_for_prompt()
    assert "## [DRK-04]" in prompt_text
    assert "참고 출처" not in prompt_text
    assert "[SRC-" not in prompt_text


def test_select_and_missing_ids_track_valid_and_unknown_units() -> None:
    repo = load_knowledge(DEFAULT_KNOWLEDGE_DIR)

    selected = repo.select(["RST-05", "DRK-04", "DRK-04", "NON-99"])
    assert [u.id for u in selected] == ["DRK-04", "RST-05"]
    assert repo.missing_ids(["DRK-04", "NON-99", "NON-99", "BAD-01"]) == (
        "NON-99",
        "BAD-01",
    )


def test_load_knowledge_rejects_duplicate_unit_ids(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("## [SEN-01] First\n\nBody A\n", encoding="utf-8")
    (tmp_path / "b.md").write_text("## [SEN-01] Dup\n\nBody B\n", encoding="utf-8")

    with pytest.raises(KnowledgeError) as exc_info:
        load_knowledge(tmp_path)

    assert exc_info.value.reason == "duplicate_knowledge_id"


def test_load_knowledge_rejects_missing_or_empty_directory(tmp_path: Path) -> None:
    with pytest.raises(KnowledgeError) as missing_exc:
        load_knowledge(tmp_path / "nope")
    assert missing_exc.value.reason == "knowledge_dir_not_found"

    with pytest.raises(KnowledgeError) as empty_exc:
        load_knowledge(tmp_path)
    assert empty_exc.value.reason == "empty_knowledge_dir"


def test_knowledge_revision_ignores_line_endings_but_tracks_content_changes(
    tmp_path: Path,
) -> None:
    path = tmp_path / "notes.md"
    content = b"## [SEN-01] First\n\nBody\n"
    path.write_bytes(content)
    original = load_knowledge(tmp_path).content_sha256
    path.write_bytes(content.replace(b"\n", b"\r\n"))
    assert load_knowledge(tmp_path).content_sha256 == original
    path.write_bytes(content + b"More notes")
    assert load_knowledge(tmp_path).content_sha256 != original
