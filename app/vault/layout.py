"""Vault layout and path bookkeeping.

Paths are stored in SQLite relative to the data directory so a staged file and
a filed document can share one column. Absolute paths are rebuilt on demand and
always checked for containment.
"""

from __future__ import annotations

from pathlib import Path

from app.taxonomy import resolve_category
from app.vault.fsops import ensure_within, sanitize_component


def to_rel(data_dir: Path, path: Path) -> str:
    absolute = Path(path).resolve()
    return absolute.relative_to(Path(data_dir).resolve()).as_posix()


def from_rel(data_dir: Path, rel: str) -> Path:
    data_dir = Path(data_dir)
    candidate = (data_dir / rel).resolve()
    return ensure_within(data_dir, candidate)


def category_dir(vault: Path, root: str | None, sub: str | None) -> Path:
    root, sub = resolve_category(root, sub)
    directory = Path(vault) / sanitize_component(root) / sanitize_component(sub)
    ensure_within(Path(vault), directory)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def extension_of(path: str | Path) -> str:
    return Path(path).suffix.lower()
