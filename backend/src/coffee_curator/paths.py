"""Shared assets live above the Python project. Keep CLI overrides cwd-relative."""

import os
from pathlib import Path


def project_root() -> Path:
    if root := os.getenv("COFFEE_CURATOR_ROOT"):
        return Path(root).resolve()
    cwd = Path.cwd()
    if cwd.name == "backend" and (cwd.parent / "PROJECT.md").is_file():
        return cwd.parent
    return cwd


ROOT = project_root()
