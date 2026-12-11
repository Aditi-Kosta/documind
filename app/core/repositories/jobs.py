"""Durable job queue stored in SQLite.

Only one worker consumes jobs, which keeps GPU use serialised.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from app.core.db import Database
from app.core.util import new_id, now_iso

PENDING = "pending"
PROCESSING = "processing"
DONE = "done"
FAILED = "failed"


def enqueue(
    db: Database,
    kind: str,
    document_id: str | None = None,
    *,
    max_attempts: int = 3,
    delay_seconds: int = 0,
) -> str:
    job_id = new_id()
    available = datetime.now(timezone.utc) + timedelta(seconds=delay_seconds)
    available_at = available.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO jobs (id, document_id, kind, status, max_attempts,
                              available_at, created_at)
            VALUES (?, ?, ?, 'pending', ?, ?, ?)
            """,
            (job_id, document_id, kind, max_attempts, available_at, now_iso()),
        )
    return job_id


def claim_next(db: Database) -> dict[str, Any] | None:
    with db.transaction() as conn:
        row = conn.execute(
            """
            SELECT * FROM jobs
            WHERE status = 'pending' AND available_at <= ?
            ORDER BY created_at
            LIMIT 1
            """,
            (now_iso(),),
        ).fetchone()
        if row is None:
            return None
        updated = conn.execute(
            """
            UPDATE jobs
            SET status = 'processing', attempts = attempts + 1, started_at = ?
            WHERE id = ? AND status = 'pending'
            """,
            (now_iso(), row["id"]),
        )
        if updated.rowcount != 1:
            return None
        return dict(conn.execute("SELECT * FROM jobs WHERE id = ?", (row["id"],)).fetchone())


def mark_done(db: Database, job_id: str) -> None:
    with db.transaction() as conn:
        conn.execute(
            "UPDATE jobs SET status = 'done', finished_at = ?, last_error = NULL WHERE id = ?",
            (now_iso(), job_id),
        )


def mark_failed(db: Database, job_id: str, error: str) -> None:
    with db.transaction() as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            return
        backoff = min(300, 15 * (2 ** max(0, row["attempts"] - 1)))
        retry_at = datetime.now(timezone.utc) + timedelta(seconds=backoff)
        available_at = retry_at.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        if row["attempts"] >= row["max_attempts"]:
            conn.execute(
                """
                UPDATE jobs SET status = 'failed', last_error = ?, finished_at = ?
                WHERE id = ?
                """,
                (error[:2000], now_iso(), job_id),
            )
        else:
            conn.execute(
                """
                UPDATE jobs SET status = 'pending', last_error = ?, available_at = ?
                WHERE id = ?
                """,
                (error[:2000], available_at, job_id),
            )


def requeue_interrupted(db: Database) -> int:
    """Anything left 'processing' after a crash goes back in the queue."""

    with db.transaction() as conn:
        cursor = conn.execute(
            """
            UPDATE jobs
            SET status = 'pending', available_at = ?, last_error = 'interrupted'
            WHERE status = 'processing'
            """,
            (now_iso(),),
        )
        return cursor.rowcount


def pending_count(db: Database) -> int:
    row = db.query_one(
        "SELECT COUNT(*) AS n FROM jobs WHERE status IN ('pending', 'processing')"
    )
    return int(row["n"]) if row else 0


def recent(db: Database, limit: int = 50) -> list[dict[str, Any]]:
    rows = db.query("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,))
    return [dict(row) for row in rows]
