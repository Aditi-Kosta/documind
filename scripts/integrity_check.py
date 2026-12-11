"""Verify the database against the files actually on disk.

Usage:  .venv\\Scripts\\python.exe scripts\\integrity_check.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.core.db import Database  # noqa: E402
from app.vault import integrity  # noqa: E402


def main() -> int:
    settings = get_settings()
    db = Database(settings.db_path)
    db.connect()
    try:
        report = integrity.check(db, settings)
    finally:
        db.close()

    print(json.dumps(report, indent=2))
    problems = bool(report["missing"] or report["mismatched"] or report["orphan_count"])
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
