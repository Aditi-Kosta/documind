"""Journaled file moves with one-click undo."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from app.core.db import Database
from app.core.repositories import documents, file_ops
from app.core.util import now_iso
from app.vault import fsops, layout

log = logging.getLogger(__name__)


def move_to_vault(
    db: Database,
    *,
    document_id: str,
    data_dir: Path,
    src: Path,
    vault: Path,
    root: str,
    sub: str,
    stem: str,
    ext: str,
) -> dict[str, Any]:
    """Move a staged file into the vault, recording a reversible operation."""

    destination_dir = layout.category_dir(vault, root, sub)
    fsops.ensure_within(vault, destination_dir)

    op_id = file_ops.record(
        db,
        document_id=document_id,
        op="move",
        src=layout.to_rel(data_dir, src),
        dst=None,
    )

    try:
        destination = fsops.move_into(destination_dir, src, stem, ext)
    except Exception as exc:
        file_ops.set_status(db, op_id, "failed")
        raise RuntimeError(f"could not move file into vault: {exc}") from exc

    rel = layout.to_rel(data_dir, destination)
    with db.transaction() as conn:
        conn.execute(
            "UPDATE file_ops SET dst = ?, status = 'done' WHERE id = ?", (rel, op_id)
        )
        conn.execute(
            """
            UPDATE documents
            SET rel_path = ?, current_filename = ?, category = ?, subcategory = ?
            WHERE id = ?
            """,
            (rel, destination.name, root, sub, document_id),
        )

    log.info("filed %s -> %s", src.name, rel)
    return {"op_id": op_id, "path": destination, "rel": rel}


def undo_last_move(db: Database, data_dir: Path, document_id: str) -> dict[str, Any]:
    op = file_ops.latest_undoable(db, document_id)
    if op is None:
        raise ValueError("nothing to undo for this document")

    data_dir = Path(data_dir)
    destination = layout.from_rel(data_dir, op["dst"])
    original = layout.from_rel(data_dir, op["src"])

    if not destination.exists():
        file_ops.set_status(db, op["id"], "missing")
        raise FileNotFoundError(f"file no longer exists at {destination}")

    restored = fsops.unique_destination(
        original.parent, original.stem, original.suffix
    )
    fsops.move_file(destination, restored)

    restored_rel = layout.to_rel(data_dir, restored)
    document = documents.get_document(db, document_id)

    with db.transaction() as conn:
        conn.execute(
            "UPDATE file_ops SET undone_at = ?, status = 'undone' WHERE id = ?",
            (now_iso(), op["id"]),
        )
        conn.execute(
            "UPDATE documents SET rel_path = ?, current_filename = ? WHERE id = ?",
            (restored_rel, restored.name, document_id),
        )

    # The restored file sits outside the vault, so it is no longer filed.
    if document:
        documents.update_document(db, document_id, status="needs_review",
                                  review_reason="file was moved back to staging")

    return {"path": restored, "rel": restored_rel, "document": document}
