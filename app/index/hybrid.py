"""Retrieval: reciprocal-rank fusion of BM25 and vector hits."""

from __future__ import annotations

import logging
import re
from typing import Any

from app.ai.ollama_client import OllamaClient
from app.config import Settings
from app.core.db import Database
from app.core.util import json_loads
from app.index import lexical, vectors

log = logging.getLogger(__name__)

RRF_K = 60

# Phrases in a question that imply a document type. Used to nudge matching
# documents up the ranking without excluding everything else.
TYPE_HINTS: tuple[tuple[str, str], ...] = (
    (r"research papers?|papers?\b", "research_paper"),
    (r"certificates?", "certificate"),
    (r"offer letters?|internship letters?", "offer_letter"),
    (r"r[eé]sum[eé]|curriculum vitae|\bcv\b", "resume"),
    (r"invoices?|receipts?|bills?", "invoice"),
    (r"assignments?", "assignment"),
    (r"notes?\b", "notes"),
    (r"presentations?|slides?\b", "presentation"),
    (r"transcripts?|marksheet|grade card", "academic_record"),
)

TYPE_BOOST = 1.6


def detect_type_hint(question: str) -> str | None:
    text = f" {question.lower()} "
    for pattern, doc_type in TYPE_HINTS:
        if re.search(pattern, text):
            return doc_type
    return None


def _fetch_chunks(db: Database, chunk_ids: list[str]) -> dict[str, dict[str, Any]]:
    if not chunk_ids:
        return {}
    placeholders = ",".join("?" for _ in chunk_ids)
    rows = db.query(
        f"""
        SELECT c.id AS chunk_id, c.document_id, c.page_no, c.line_start,
               c.chunk_index, c.text,
               d.title, d.category, d.subcategory, d.doc_type, d.metadata_json,
               d.uploaded_at, d.current_filename, d.rel_path
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE c.id IN ({placeholders})
        """,
        chunk_ids,
    )
    return {row["chunk_id"]: dict(row) for row in rows}


def _document_date(row: dict[str, Any]) -> str:
    metadata = json_loads(row.get("metadata_json"), {}) or {}
    date = metadata.get("document_date") or ""
    if date:
        return date
    return str(row.get("uploaded_at") or "")[:10]


async def retrieve(
    db: Database,
    client: OllamaClient,
    question: str,
    settings: Settings,
    *,
    category: str | None = None,
) -> list[dict[str, Any]]:
    lexical_hits = lexical.search(
        db, question, limit=settings.retrieval_candidate_k, category=category
    )

    vector_hits: list[dict[str, Any]] = []
    query_vectors = await client.embed([question], kind="query")
    if query_vectors:
        vector_hits = vectors.search(
            db,
            query_vectors[0],
            limit=settings.retrieval_candidate_k,
            min_similarity=settings.vector_min_similarity,
        )
        if vector_hits:
            best = vector_hits[0]["similarity"]
            floor = max(settings.vector_min_similarity, best * settings.vector_relative_floor)
            vector_hits = [hit for hit in vector_hits if hit["similarity"] >= floor][:12]

    scores: dict[str, float] = {}
    for rank, hit in enumerate(lexical_hits):
        scores[hit["chunk_id"]] = scores.get(hit["chunk_id"], 0.0) + 1.0 / (RRF_K + rank)
    for rank, hit in enumerate(vector_hits):
        scores[hit["chunk_id"]] = scores.get(hit["chunk_id"], 0.0) + 1.0 / (RRF_K + rank)

    if not scores:
        return []

    metadata = {hit["chunk_id"]: hit for hit in lexical_hits}
    missing = [chunk_id for chunk_id in scores if chunk_id not in metadata]
    metadata.update(_fetch_chunks(db, missing))

    type_hint = detect_type_hint(question)
    if type_hint:
        boosted = False
        for chunk_id, score in scores.items():
            row = metadata.get(chunk_id)
            if row and row.get("doc_type") == type_hint:
                scores[chunk_id] = score * TYPE_BOOST
                boosted = True
        if boosted:
            log.info("boosted %s excerpts for type hint %r", type_hint, type_hint)

    ranked_ids = sorted(scores, key=lambda key: scores[key], reverse=True)

    contexts: list[dict[str, Any]] = []
    per_document: dict[str, int] = {}
    seen_text: set[str] = set()

    for chunk_id in ranked_ids:
        row = metadata.get(chunk_id)
        if not row:
            continue
        doc_id = row["document_id"]
        if per_document.get(doc_id, 0) >= settings.retrieval_max_per_doc:
            continue
        fingerprint = (row["text"] or "").strip()[:200]
        if fingerprint in seen_text:
            continue
        seen_text.add(fingerprint)
        per_document[doc_id] = per_document.get(doc_id, 0) + 1

        contexts.append(
            {
                "ref": len(contexts) + 1,
                "chunk_id": chunk_id,
                "doc_id": doc_id,
                "page_no": row.get("page_no"),
                "line_start": row.get("line_start"),
                "text": row.get("text") or "",
                "title": row.get("title"),
                "category": row.get("category"),
                "doc_type": row.get("doc_type"),
                "date": _document_date(row),
                "filename": row.get("current_filename"),
                "rel_path": row.get("rel_path"),
                "score": scores[chunk_id],
            }
        )
        if len(contexts) >= settings.retrieval_chunks:
            break

    log.info(
        "retrieval: %d lexical, %d vector -> %d contexts%s",
        len(lexical_hits),
        len(vector_hits),
        len(contexts),
        f" (type hint {type_hint})" if type_hint else "",
    )
    return contexts
