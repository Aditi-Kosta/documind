"""Append-only journal of file operations, used for undo and auditing."""

from __future__ import annotations

from typing import Any

from app.core.db import Database
from app.core.util import new_id, now_iso


def record(
    db: Database,
    *,
    document_id: str | None,
    op: str,
    src: str | None,
    dst: str | None,
    status: str = "pending",
) -> str:
    op_id = new_id()
    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO file_ops (id, document_id, op, src, dst, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (op_id, document_id, op, src, dst, status, now_iso()),
        )
    return op_id


def set_status(db: Database, op_id: str, status: str) -> None:
    with db.transaction() as conn:
        conn.execute("UPDATE file_ops SET status = ? WHERE id = ?", (status, op_id))


def get(db: Database, op_id: str) -> dict[str, Any] | None:
    row = db.query_one("SELECT * FROM file_ops WHERE id = ?", (op_id,))
    return dict(row) if row else None


def latest_undoable(db: Database, document_id: str) -> dict[str, Any] | None:
    row = db.query_one(
        """
        SELECT * FROM file_ops
        WHERE document_id = ? AND op = 'move' AND status = 'done' AND undone_at IS NULL
        ORDER BY created_at DESC LIMIT 1
        """,
        (document_id,),
    )
    return dict(row) if row else None


def mark_undone(db: Database, op_id: str) -> None:
    with db.transaction() as conn:
        conn.execute(
            "UPDATE file_ops SET undone_at = ?, status = 'undone' WHERE id = ?",
            (now_iso(), op_id),
        )


def recent(db: Database, limit: int = 50) -> list[dict[str, Any]]:
    rows = db.query("SELECT * FROM file_ops ORDER BY created_at DESC LIMIT ?", (limit,))
    return [dict(row) for row in rows]
