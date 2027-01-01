"""Shared read-only loader for the Coffee Curator coffee domain knowledge base."""

import hashlib
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from coffee_curator.paths import ROOT

DEFAULT_KNOWLEDGE_DIR = ROOT / "knowledge/coffee"

_UNIT_HEADING_PATTERN = re.compile(r"^## \[([A-Z]{2,6}-\d{2,3})\]\s+(.+?)\s*$")
_INLINE_SRC_PATTERN = re.compile(r"\s*`?\[(?:[^\[\]]*SRC-\d+[^\[\]]*)\]`?")
_DOMAIN_ORDER = {"SEN": 0, "DRK": 1, "RST": 2}


class KnowledgeError(Exception):
    """Structured error raised when coffee domain knowledge cannot be loaded or validated."""

    def __init__(self, reason: str, *, detail: str | None = None) -> None:
        super().__init__(reason if detail is None else f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


@dataclass(frozen=True)
class KnowledgeUnit:
    """Single canonical coffee domain knowledge unit (e.g. SEN-07, DRK-04, RST-05)."""

    id: str
    title: str
    domain: str
    body: str
    source_file: str

    def format_markdown(self) -> str:
        """Render the unit with its canonical heading and full body."""
        return f"## [{self.id}] {self.title}\n\n{self.body}"

    def format_for_prompt(self) -> str:
        """Render the unit for LLM prompt injection without SRC-XX bibliography tags."""
        lines = [
            _INLINE_SRC_PATTERN.sub("", line)
            for line in self.body.splitlines()
            if not line.lstrip().startswith("- **참고 출처**:")
        ]
        cleaned_body = "\n".join(lines).strip()
        return f"## [{self.id}] {self.title}\n\n{cleaned_body}"

    def to_judge_dict(self) -> dict[str, str]:
        """Serialize for Validity Judge knowledge input."""
        return {
            "id": self.id,
            "title": self.title,
            "content": self.body,
        }


@dataclass(frozen=True)
class KnowledgeRepository:
    """Immutable collection of coffee domain knowledge units loaded from disk."""

    root: Path
    content_sha256: str
    units: tuple[KnowledgeUnit, ...]

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(unit.id for unit in self.units)

    def get(self, unit_id: str) -> KnowledgeUnit | None:
        for unit in self.units:
            if unit.id == unit_id:
                return unit
        return None

    def contains(self, unit_id: str) -> bool:
        return self.get(unit_id) is not None

    def missing_ids(self, unit_ids: Iterable[str]) -> tuple[str, ...]:
        known = {unit.id for unit in self.units}
        seen: set[str] = set()
        missing: list[str] = []
        for raw_id in unit_ids:
            uid = raw_id.strip()
            if uid and uid not in known and uid not in seen:
                seen.add(uid)
                missing.append(uid)
        return tuple(missing)

    def select(self, unit_ids: Iterable[str]) -> tuple[KnowledgeUnit, ...]:
        """Return existing units matching unit_ids in canonical repository order (deduplicated)."""
        wanted = {uid.strip() for uid in unit_ids if uid.strip()}
        return tuple(unit for unit in self.units if unit.id in wanted)

    def format_all_for_prompt(self) -> str:
        """Format all knowledge units for full-context prompt injection."""
        return "\n\n---\n\n".join(unit.format_for_prompt() for unit in self.units)


def _strip_section_body(lines: list[str]) -> str:
    cleaned = list(lines)
    while cleaned and not cleaned[0].strip():
        cleaned.pop(0)
    while cleaned and (not cleaned[-1].strip() or cleaned[-1].strip() == "---"):
        cleaned.pop()
    return "\n".join(cleaned).strip()


def _parse_markdown_units(text: str, *, source_file: str) -> list[KnowledgeUnit]:
    units: list[KnowledgeUnit] = []
    current_id: str | None = None
    current_title: str | None = None
    current_lines: list[str] = []

    def _flush() -> None:
        if current_id is None or current_title is None:
            return
        body = _strip_section_body(current_lines)
        if not body:
            raise KnowledgeError(
                "empty_knowledge_unit",
                detail=f"{source_file}:{current_id}",
            )
        domain = current_id.split("-", maxsplit=1)[0]
        units.append(
            KnowledgeUnit(
                id=current_id,
                title=current_title,
                domain=domain,
                body=body,
                source_file=source_file,
            )
        )

    for line in text.splitlines():
        matched = _UNIT_HEADING_PATTERN.match(line)
        if matched:
            _flush()
            current_id = matched.group(1)
            current_title = matched.group(2).strip()
            current_lines = []
        elif current_id is not None:
            current_lines.append(line)

    _flush()
    return units


def _unit_sort_key(unit: KnowledgeUnit) -> tuple[int, str, int]:
    prefix, num_str = unit.id.split("-", maxsplit=1)
    return (_DOMAIN_ORDER.get(prefix, 99), prefix, int(num_str))


def load_knowledge(root: Path = DEFAULT_KNOWLEDGE_DIR) -> KnowledgeRepository:
    """Load and validate all coffee domain knowledge units from markdown files under root."""
    if not root.exists() or not root.is_dir():
        raise KnowledgeError("knowledge_dir_not_found", detail=str(root))

    md_files = sorted(path for path in root.glob("*.md") if path.is_file())
    if not md_files:
        raise KnowledgeError("empty_knowledge_dir", detail=str(root))

    hasher = hashlib.sha256()
    units: list[KnowledgeUnit] = []
    seen_ids: set[str] = set()

    for md_file in md_files:
        try:
            raw_bytes = md_file.read_bytes()
        except OSError as exc:
            raise KnowledgeError(
                "knowledge_file_unreadable", detail=str(md_file)
            ) from exc

        normalized_bytes = raw_bytes.replace(b"\r\n", b"\n")
        hasher.update(md_file.name.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(normalized_bytes)
        hasher.update(b"\0")

        try:
            text = normalized_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise KnowledgeError("invalid_knowledge_utf8", detail=str(md_file)) from exc

        parsed = _parse_markdown_units(text, source_file=md_file.name)
        for unit in parsed:
            if unit.id in seen_ids:
                raise KnowledgeError(
                    "duplicate_knowledge_id",
                    detail=f"{unit.id} ({md_file.name})",
                )
            seen_ids.add(unit.id)
            units.append(unit)

    if not units:
        raise KnowledgeError("no_knowledge_units_found", detail=str(root))

    units.sort(key=_unit_sort_key)
    return KnowledgeRepository(
        root=root,
        content_sha256=hasher.hexdigest(),
        units=tuple(units),
    )
