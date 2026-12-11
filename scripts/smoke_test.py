"""End-to-end smoke test against a running server.

Uploads every file in samples/, waits for processing, then asks a question and
prints the grounded answer. Requires the app to be running.

Usage:  .venv\\Scripts\\python.exe scripts\\smoke_test.py [question]
"""

from __future__ import annotations

import html
import re
import sqlite3
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:8000"
DB = ROOT / "data" / "documind.db"
ACTIVE = ("staged", "extracting", "analysing", "filing", "indexing")


def strip_html(value: str) -> str:
    value = re.sub(r"<script.*?</script>", " ", value, flags=re.S)
    value = re.sub(r"<[^>]+>", " ", value)
    return re.sub(r"\s+", " ", html.unescape(value)).strip()


def documents() -> list[sqlite3.Row]:
    connection = sqlite3.connect(DB)
    connection.row_factory = sqlite3.Row
    try:
        return connection.execute(
            "SELECT id, original_filename, current_filename, rel_path, status, "
            "category, subcategory, doc_type, title, error, needs_review "
            "FROM documents ORDER BY uploaded_at"
        ).fetchall()
    finally:
        connection.close()


def main() -> int:
    question = sys.argv[1] if len(sys.argv) > 1 else "When did I complete my Python course?"

    with httpx.Client(base_url=BASE, timeout=180.0) as client:
        health = client.get("/api/health").json()
        print(f"server ok={health['ok']} docs={health['documents']}")
        if not health["ok"]:
            print("model is not ready; aborting")
            return 1

        samples = sorted(path for path in (ROOT / "samples").iterdir() if path.is_file())
        print(f"\nuploading {len(samples)} files")
        for path in samples:
            response = client.post(
                "/upload",
                files={"files": (path.name, path.read_bytes())},
            )
            text = strip_html(response.text)
            print(f"  {path.name:34} {response.status_code}  {text[:90]}")

        print("\nwaiting for the worker", end="", flush=True)
        deadline = time.time() + 900
        while time.time() < deadline:
            rows = documents()
            pending = [row for row in rows if row["status"] in ACTIVE]
            if not pending:
                break
            print(".", end="", flush=True)
            time.sleep(4)
        print()

        print(f"{'file':30} {'status':13} {'category':22} title")
        print("-" * 110)
        for row in documents():
            category = f"{row['category'] or '-'}/{row['subcategory'] or '-'}"
            print(
                f"{row['original_filename'][:30]:30} {row['status']:13} "
                f"{category[:22]:22} {(row['title'] or '')[:45]}"
            )
            if row["error"]:
                print(f"    error: {row['error']}")
            if row["needs_review"]:
                print("    flagged for review")

        print(f"\nquestion: {question}")
        response = client.post("/chat", data={"question": question})
        print("answer:", strip_html(response.text)[:900])

        response = client.post("/chat", data={"question": "What is my passport number?"})
        print("\nnegative test (should refuse):", strip_html(response.text)[:400])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
