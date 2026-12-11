"""Rebuild the lexical search index from stored chunks.

Usage:  .venv\\Scripts\\python.exe scripts\\reindex.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.core.db import Database  # noqa: E402
from app.ingest.pipeline import reindex_documents  # noqa: E402


def main() -> int:
    settings = get_settings()
    settings.ensure_dirs()
    db = Database(settings.db_path)
    db.connect()
    try:
        result = reindex_documents(db)
    finally:
        db.close()
    print(f"reindexed {result['documents']} documents ({result['chunks']} chunks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
