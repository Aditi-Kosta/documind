"""BM25 lexical search over chunk text using SQLite FTS5."""

from __future__ import annotations

import re
from typing import Any

from app.core.db import Database

TOKEN = re.compile(r"[^\W_]+(?:'[^\W_]+)?", re.UNICODE)

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "is",
    "are", "was", "were", "my", "me", "i", "you", "do", "does", "did", "what",
    "when", "which", "who", "how", "that", "this", "it", "at", "by", "from",
    "all", "any", "find", "show", "give", "tell",
}


def build_match_query(raw: str, *, max_terms: int = 12) -> str | None:
    """Turn free text into a safe FTS5 expression."""

    terms: list[str] = []
    for token in TOKEN.findall(raw or ""):
        lowered = token.lower()
        if lowered in STOPWORDS or len(lowered) < 2:
            continue
        if lowered not in terms:
            terms.append(lowered)
    if not terms:
        return None

    parts = []
    for term in terms[:max_terms]:
        escaped = term.replace('"', '""')
        parts.append(f'"{escaped}"*')
    return " OR ".join(parts)


def index_chunks(db: Database, document: dict[str, Any], chunks: list[dict[str, Any]]) -> None:
    if not chunks:
        return
    title = document.get("title") or document.get("current_filename") or ""
    category = document.get("category") or ""
    rows = [
        (chunk["id"], document["id"], chunk["text"], title, category)
        for chunk in chunks
    ]
    with db.transaction() as conn:
        conn.execute("DELETE FROM chunks_fts WHERE document_id = ?", (document["id"],))
        conn.executemany(
            "INSERT INTO chunks_fts (chunk_id, document_id, text, title, category) "
            "VALUES (?, ?, ?, ?, ?)",
            rows,
        )


def remove_document(db: Database, doc_id: str) -> None:
    with db.transaction() as conn:
        conn.execute("DELETE FROM chunks_fts WHERE document_id = ?", (doc_id,))


def search(
    db: Database,
    query: str,
    *,
    limit: int = 30,
    category: str | None = None,
) -> list[dict[str, Any]]:
    match = build_match_query(query)
    if match is None:
        return []

    params: list[Any] = [match]
    category_clause = ""
    if category:
        category_clause = "AND d.category = ?"
        params.append(category)
    params.append(limit)

    sql = f"""
        SELECT c.id AS chunk_id, c.document_id, c.page_no, c.line_start,
               c.chunk_index, c.text,
               d.title, d.category, d.subcategory, d.doc_type, d.metadata_json,
               d.uploaded_at, d.current_filename, d.rel_path,
               bm25(chunks_fts) AS rank
        FROM chunks_fts
        JOIN chunks c ON c.id = chunks_fts.chunk_id
        JOIN documents d ON d.id = c.document_id
        WHERE chunks_fts MATCH ? {category_clause}
        ORDER BY rank
        LIMIT ?
    """
    try:
        rows = db.query(sql, params)
    except Exception:  # malformed FTS expression must never break search
        return []

    results = []
    for row in rows:
        item = dict(row)
        item.pop("rank", None)
        results.append(item)
    return results
