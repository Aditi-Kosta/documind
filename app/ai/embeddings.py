"""Embedding generation and storage."""

from __future__ import annotations

import logging

import numpy as np

from app.ai.ollama_client import OllamaClient
from app.config import Settings
from app.core.db import Database
from app.core.repositories import documents
from app.core.util import new_id

log = logging.getLogger(__name__)


async def embed_pending_chunks(
    db: Database,
    client: OllamaClient,
    settings: Settings,
    *,
    limit: int = 96,
) -> int:
    """Embed chunks that do not have a vector yet. Returns how many were done."""

    pending = documents.chunks_without_embeddings(db, limit=limit)
    if not pending:
        return 0

    vectors = await client.embed([row["text"] for row in pending], kind="doc")
    if vectors is None:
        log.warning("embedding model unavailable; skipping %d chunks", len(pending))
        return 0

    if len(vectors) != len(pending):
        log.error("embedding count mismatch: %d vectors for %d chunks", len(vectors), len(pending))
        return 0

    for row, vector in zip(pending, vectors):
        documents.set_embedding(db, row["id"], np.asarray(vector, dtype=np.float32).tobytes())

    # Invalidate the in-memory matrix.
    db.set_meta("vectors_version", new_id())
    log.info("embedded %d chunks", len(pending))
    return len(pending)
