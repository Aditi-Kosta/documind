"""Vault integrity verification."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from app.config import Settings
from app.core.db import Database
from app.core.repositories import documents
from app.vault import layout
from app.vault.fsops import sha256_file

log = logging.getLogger(__name__)


def check(db: Database, settings: Settings, *, hash_files: bool = True) -> dict[str, Any]:
    """Compare the database with what is actually on disk."""

    vault = Path(settings.vault_path)
    reported: set[Path] = set()
    missing: list[dict[str, Any]] = []
    mismatched: list[dict[str, Any]] = []
    checked = 0

    for document in documents.list_documents(db, limit=100000):
        if not document.get("rel_path"):
            continue
        try:
            path = layout.from_rel(settings.data_dir, document["rel_path"])
        except Exception:
            missing.append({"name": document["original_filename"], "reason": "invalid path"})
            continue

        if not path.exists():
            missing.append(
                {
                    "name": document.get("current_filename") or document["original_filename"],
                    "reason": "file not found",
                }
            )
            continue

        reported.add(path.resolve())
        if hash_files:
            checked += 1
            try:
                actual = sha256_file(path)
            except OSError as exc:
                mismatched.append({"name": path.name, "reason": str(exc)})
                continue
            if actual != document["sha256"]:
                mismatched.append(
                    {"name": path.name, "reason": "file content no longer matches its record"}
                )

    orphans: list[str] = []
    if vault.exists():
        for path in vault.rglob("*"):
            if not path.is_file():
                continue
            try:
                if path.resolve() in reported:
                    continue
            except OSError:
                continue
            orphans.append(str(path.relative_to(vault)))

    return {
        "checked": checked,
        "documents": len(reported),
        "missing": missing,
        "mismatched": mismatched,
        "orphans": orphans[:100],
        "orphan_count": len(orphans),
    }
