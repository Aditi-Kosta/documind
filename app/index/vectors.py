"""Vector search with numpy.

A few thousand chunks is small enough that a brute-force dot product beats any
ANN index, and it removes the need for a SQLite extension.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

import numpy as np

from app.core.db import Database

log = logging.getLogger(__name__)

_cache: dict[str, tuple[str, list[str], np.ndarray]] = {}
_lock = threading.Lock()


def invalidate(db: Database) -> None:
    with _lock:
        _cache.pop(str(db.path), None)


def _load(db: Database) -> tuple[list[str], np.ndarray]:
    version = db.get_meta("vectors_version", "") or ""
    key = str(db.path)
    with _lock:
        cached = _cache.get(key)
        if cached and cached[0] == version:
            return cached[1], cached[2]

    rows = db.query(
        "SELECT id, embedding FROM chunks WHERE embedding IS NOT NULL ORDER BY id"
    )
    if not rows:
        matrix = np.zeros((0, 0), dtype=np.float32)
        ids: list[str] = []
    else:
        ids = [row["id"] for row in rows]
        matrix = np.vstack(
            [np.frombuffer(row["embedding"], dtype=np.float32) for row in rows]
        ).astype(np.float32, copy=False)

    with _lock:
        _cache[key] = (version, ids, matrix)
    return ids, matrix


def search(
    db: Database,
    query_vector: np.ndarray,
    *,
    limit: int = 30,
    min_similarity: float = 0.30,
) -> list[dict[str, Any]]:
    ids, matrix = _load(db)
    if not ids or matrix.size == 0:
        return []

    query = np.asarray(query_vector, dtype=np.float32)
    if query.shape[0] != matrix.shape[1]:
        log.warning(
            "embedding dimension mismatch: query %d, index %d",
            query.shape[0],
            matrix.shape[1],
        )
        return []

    norm = float(np.linalg.norm(query))
    if norm > 0:
        query = query / norm

    scores = matrix @ query
    top = min(limit, len(scores))
    if top <= 0:
        return []

    best = np.argpartition(-scores, top - 1)[:top]
    best = best[np.argsort(-scores[best])]

    results = []
    for index in best:
        score = float(scores[index])
        if score < min_similarity:
            continue
        results.append({"chunk_id": ids[int(index)], "similarity": score})
    return results
