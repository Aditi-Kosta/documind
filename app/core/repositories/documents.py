"""Document and chunk persistence."""

from __future__ import annotations

from typing import Any, Iterable

from app.core.db import Database
from app.core.util import json_dumps, new_id, now_iso

STATUSES = (
    "staged",
    "extracting",
    "analysing",
    "filing",
    "indexing",
    "ready",
    "needs_review",
    "failed",
)

ACTIVE_STATUSES = ("staged", "extracting", "analysing", "filing", "indexing")


def create_document(
    db: Database,
    *,
    sha256: str,
    original_filename: str,
    rel_path: str,
    mime: str,
    size_bytes: int,
) -> dict[str, Any]:
    doc_id = new_id()
    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO documents
                (id, sha256, original_filename, rel_path, mime, size_bytes,
                 status, uploaded_at)
            VALUES (?, ?, ?, ?, ?, ?, 'staged', ?)
            """,
            (doc_id, sha256, original_filename, rel_path, mime, size_bytes, now_iso()),
        )
    return get_document(db, doc_id)  # type: ignore[return-value]


def get_document(db: Database, doc_id: str) -> dict[str, Any] | None:
    row = db.query_one("SELECT * FROM documents WHERE id = ?", (doc_id,))
    return dict(row) if row else None


def get_by_hash(db: Database, sha256: str) -> dict[str, Any] | None:
    row = db.query_one("SELECT * FROM documents WHERE sha256 = ?", (sha256,))
    return dict(row) if row else None


def list_documents(
    db: Database,
    *,
    query: str | None = None,
    category: str | None = None,
    status: str | None = None,
    limit: int = 200,
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []

    if category:
        clauses.append("category = ?")
        params.append(category)
    if status:
        clauses.append("status = ?")
        params.append(status)
    if query:
        like = f"%{query.strip()}%"
        clauses.append(
            "(original_filename LIKE ? OR current_filename LIKE ? OR title LIKE ? "
            "OR summary LIKE ? OR metadata_json LIKE ?)"
        )
        params.extend([like, like, like, like, like])

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(limit)
    rows = db.query(
        f"SELECT * FROM documents {where} ORDER BY uploaded_at DESC LIMIT ?", params
    )
    return [dict(row) for row in rows]


def update_document(db: Database, doc_id: str, **fields: Any) -> None:
    if not fields:
        return
    allowed = {
        "current_filename",
        "rel_path",
        "mime",
        "page_count",
        "category",
        "subcategory",
        "doc_type",
        "title",
        "summary",
        "metadata_json",
        "status",
        "needs_review",
        "review_reason",
        "error",
        "ocr_used",
        "ai_model",
        "schema_version",
        "processed_at",
        "indexed_at",
    }
    sets: list[str] = []
    params: list[Any] = []
    for key, value in fields.items():
        if key not in allowed:
            raise ValueError(f"cannot update documents.{key}")
        sets.append(f"{key} = ?")
        params.append(value)
    params.append(doc_id)
    with db.transaction() as conn:
        conn.execute(f"UPDATE documents SET {', '.join(sets)} WHERE id = ?", params)


def set_status(
    db: Database,
    doc_id: str,
    status: str,
    *,
    error: str | None = None,
    review_reason: str | None = None,
    needs_review: bool | None = None,
) -> None:
    fields: dict[str, Any] = {"status": status}
    if error is not None or status in ("ready", "needs_review", "failed"):
        fields["error"] = error
    if status in ("ready", "needs_review", "failed"):
        fields["review_reason"] = review_reason
    elif review_reason is not None:
        fields["review_reason"] = review_reason
    if needs_review is not None:
        fields["needs_review"] = 1 if needs_review else 0
    if status in ("ready", "needs_review", "failed"):
        fields["processed_at"] = now_iso()
    update_document(db, doc_id, **fields)


def set_analysis(db: Database, doc_id: str, analysis: dict[str, Any]) -> None:
    update_document(
        db,
        doc_id,
        doc_type=analysis["doc_type"],
        category=analysis["category"],
        subcategory=analysis["subcategory"],
        title=analysis["title"],
        summary=analysis["summary"],
        metadata_json=json_dumps(analysis["metadata"]),
        ai_model=analysis.get("ai_model"),
        schema_version=1,
    )


def delete_document(db: Database, doc_id: str) -> None:
    with db.transaction() as conn:
        conn.execute("DELETE FROM chunks_fts WHERE document_id = ?", (doc_id,))
        conn.execute("DELETE FROM chunks WHERE document_id = ?", (doc_id,))
        conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))


def clear_chunks(db: Database, doc_id: str) -> None:
    """Remove a document's chunks before reprocessing it."""

    with db.transaction() as conn:
        conn.execute("DELETE FROM chunks_fts WHERE document_id = ?", (doc_id,))
        conn.execute("DELETE FROM chunks WHERE document_id = ?", (doc_id,))


def counts(db: Database) -> dict[str, int]:
    rows = db.query("SELECT status, COUNT(*) AS n FROM documents GROUP BY status")
    result = {row["status"]: row["n"] for row in rows}
    result["total"] = sum(result.values())
    return result


def review_count(db: Database) -> int:
    row = db.query_one(
        "SELECT COUNT(*) AS n FROM documents "
        "WHERE needs_review = 1 OR status = 'failed'"
    )
    return int(row["n"]) if row else 0


def list_review(db: Database, *, limit: int = 200) -> list[dict[str, Any]]:
    """Documents a human should look at: flagged, or failed during processing."""

    rows = db.query(
        """
        SELECT * FROM documents
        WHERE needs_review = 1 OR status = 'failed'
        ORDER BY CASE status WHEN 'failed' THEN 0 ELSE 1 END, uploaded_at DESC
        LIMIT ?
        """,
        (limit,),
    )
    return [dict(row) for row in rows]


# -- chunks ---------------------------------------------------------------
def add_chunks(
    db: Database, doc_id: str, chunks: Iterable[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Insert chunks and return them with their generated ids."""

    created = now_iso()
    prepared: list[dict[str, Any]] = []
    rows = []
    for chunk in chunks:
        chunk_id = new_id()
        record = {
            "id": chunk_id,
            "document_id": doc_id,
            "page_no": chunk.get("page_no"),
            "line_start": chunk.get("line_start"),
            "chunk_index": chunk["chunk_index"],
            "text": chunk["text"],
            "token_count": chunk.get("token_count", 0),
        }
        prepared.append(record)
        rows.append(
            (
                chunk_id,
                doc_id,
                record["page_no"],
                record["line_start"],
                record["chunk_index"],
                record["text"],
                record["token_count"],
                created,
            )
        )
    if not rows:
        return []
    with db.transaction() as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO chunks
                (id, document_id, page_no, line_start, chunk_index, text,
                 token_count, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
    return prepared


def chunks_for_document(db: Database, doc_id: str) -> list[dict[str, Any]]:
    rows = db.query(
        "SELECT * FROM chunks WHERE document_id = ? ORDER BY chunk_index", (doc_id,)
    )
    return [dict(row) for row in rows]


def chunks_without_embeddings(db: Database, limit: int = 64) -> list[dict[str, Any]]:
    rows = db.query(
        "SELECT * FROM chunks WHERE embedding IS NULL ORDER BY created_at LIMIT ?",
        (limit,),
    )
    return [dict(row) for row in rows]


def set_embedding(db: Database, chunk_id: str, blob: bytes) -> None:
    with db.transaction() as conn:
        conn.execute("UPDATE chunks SET embedding = ? WHERE id = ?", (blob, chunk_id))
