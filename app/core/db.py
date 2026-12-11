"""SQLite access layer.

One connection guarded by a re-entrant lock. SQLite in WAL mode handles this
fine for a single-user local app and keeps transaction handling simple.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

log = logging.getLogger(__name__)

MIGRATIONS: list[list[str]] = [
    [
        """
        CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY,
            sha256 TEXT NOT NULL UNIQUE,
            original_filename TEXT NOT NULL,
            current_filename TEXT,
            rel_path TEXT,
            mime TEXT,
            size_bytes INTEGER NOT NULL DEFAULT 0,
            page_count INTEGER,
            category TEXT,
            subcategory TEXT,
            doc_type TEXT,
            title TEXT,
            summary TEXT,
            metadata_json TEXT,
            status TEXT NOT NULL,
            needs_review INTEGER NOT NULL DEFAULT 0,
            review_reason TEXT,
            error TEXT,
            ocr_used INTEGER NOT NULL DEFAULT 0,
            ai_model TEXT,
            schema_version INTEGER NOT NULL DEFAULT 1,
            uploaded_at TEXT NOT NULL,
            processed_at TEXT,
            indexed_at TEXT
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(status)",
        "CREATE INDEX IF NOT EXISTS idx_documents_category ON documents(category)",
        "CREATE INDEX IF NOT EXISTS idx_documents_uploaded ON documents(uploaded_at DESC)",
        """
        CREATE TABLE IF NOT EXISTS chunks (
            id TEXT PRIMARY KEY,
            document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            page_no INTEGER,
            chunk_index INTEGER NOT NULL,
            text TEXT NOT NULL,
            token_count INTEGER NOT NULL DEFAULT 0,
            embedding BLOB,
            created_at TEXT NOT NULL,
            UNIQUE (document_id, chunk_index)
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id)",
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            chunk_id UNINDEXED,
            document_id UNINDEXED,
            text,
            title,
            category,
            tokenize = 'porter unicode61 remove_diacritics 2'
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY,
            document_id TEXT,
            kind TEXT NOT NULL,
            status TEXT NOT NULL,
            attempts INTEGER NOT NULL DEFAULT 0,
            max_attempts INTEGER NOT NULL DEFAULT 3,
            last_error TEXT,
            available_at TEXT NOT NULL,
            created_at TEXT NOT NULL,
            started_at TEXT,
            finished_at TEXT
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_jobs_claim ON jobs(status, available_at)",
        """
        CREATE TABLE IF NOT EXISTS file_ops (
            id TEXT PRIMARY KEY,
            document_id TEXT,
            op TEXT NOT NULL,
            src TEXT,
            dst TEXT,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            undone_at TEXT
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_file_ops_created ON file_ops(created_at DESC)",
        """
        CREATE TABLE IF NOT EXISTS messages (
            id TEXT PRIMARY KEY,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            citations_json TEXT,
            created_at TEXT NOT NULL
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_messages_created ON messages(created_at)",
        """
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """,
    ],
    # 2: source files are chunked by line, not by page.
    [
        "ALTER TABLE chunks ADD COLUMN line_start INTEGER",
    ],
]


class Database:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None

    # -- connection --------------------------------------------------------
    def connect(self) -> sqlite3.Connection:
        with self._lock:
            if self._conn is not None:
                return self._conn

            self.path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(
                str(self.path),
                check_same_thread=False,
                timeout=30.0,
                isolation_level=None,
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=10000")
            self._conn = conn
            self._migrate(conn)
            log.info("database ready at %s", self.path)
            return conn

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    # -- migrations --------------------------------------------------------
    def _migrate(self, conn: sqlite3.Connection) -> None:
        current = int(conn.execute("PRAGMA user_version").fetchone()[0])
        if current > len(MIGRATIONS):
            raise RuntimeError(
                f"database schema version {current} is newer than this app "
                f"({len(MIGRATIONS)}); refusing to start"
            )
        for version in range(current, len(MIGRATIONS)):
            log.info("applying migration %d", version + 1)
            conn.execute("BEGIN")
            try:
                for statement in MIGRATIONS[version]:
                    conn.execute(statement)
                conn.execute(f"PRAGMA user_version = {version + 1}")
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    # -- primitives --------------------------------------------------------
    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        conn = self.connect()
        with self._lock:
            if conn.in_transaction:
                yield conn
                return
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            else:
                conn.execute("COMMIT")

    def execute(self, sql: str, params: tuple | list | dict = ()) -> sqlite3.Cursor:
        conn = self.connect()
        with self._lock:
            return conn.execute(sql, params)

    def query(self, sql: str, params: tuple | list | dict = ()) -> list[sqlite3.Row]:
        conn = self.connect()
        with self._lock:
            return list(conn.execute(sql, params).fetchall())

    def query_one(self, sql: str, params: tuple | list | dict = ()) -> sqlite3.Row | None:
        conn = self.connect()
        with self._lock:
            return conn.execute(sql, params).fetchone()

    # -- meta --------------------------------------------------------------
    def get_meta(self, key: str, default: str | None = None) -> str | None:
        row = self.query_one("SELECT value FROM meta WHERE key = ?", (key,))
        return row["value"] if row else default

    def set_meta(self, key: str, value: str) -> None:
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )


def row_to_dict(row: sqlite3.Row | None) -> dict | None:
    return dict(row) if row is not None else None
