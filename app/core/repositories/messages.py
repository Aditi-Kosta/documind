"""Chat history persistence."""

from __future__ import annotations

from typing import Any

from app.core.db import Database
from app.core.util import json_dumps, json_loads, new_id, now_iso


def add(
    db: Database,
    role: str,
    content: str,
    citations: list[dict[str, Any]] | None = None,
) -> str:
    message_id = new_id()
    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO messages (id, role, content, citations_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                message_id,
                role,
                content,
                json_dumps(citations) if citations else None,
                now_iso(),
            ),
        )
    return message_id


def recent(db: Database, limit: int = 50) -> list[dict[str, Any]]:
    rows = db.query(
        "SELECT * FROM messages ORDER BY created_at DESC LIMIT ?", (limit,)
    )
    messages = []
    for row in reversed(rows):
        item = dict(row)
        item["citations"] = json_loads(item.pop("citations_json", None), [])
        messages.append(item)
    return messages


def clear(db: Database) -> None:
    with db.transaction() as conn:
        conn.execute("DELETE FROM messages")
