"""Single-consumer background worker."""

from __future__ import annotations

import asyncio
import logging

from app.ai.embeddings import embed_pending_chunks
from app.core.repositories import documents, jobs
from app.core.util import now_iso
from app.ingest.pipeline import Deps, process_document, reindex_documents

log = logging.getLogger(__name__)


class Worker:
    """Processes one job at a time so the GPU is never shared."""

    def __init__(self, deps: Deps) -> None:
        self.deps = deps
        self._task: asyncio.Task | None = None
        self._event = asyncio.Event()
        self._stopping = False

    async def start(self) -> None:
        requeued = jobs.requeue_interrupted(self.deps.db)
        if requeued:
            log.info("requeued %d interrupted jobs", requeued)
        self._task = asyncio.create_task(self._run(), name="documind-worker")

    async def stop(self) -> None:
        self._stopping = True
        self._event.set()
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    def kick(self) -> None:
        self._event.set()

    async def _run(self) -> None:
        log.info("worker started")
        while not self._stopping:
            job = jobs.claim_next(self.deps.db)
            if job is None:
                self._event.clear()
                try:
                    await asyncio.wait_for(self._event.wait(), timeout=2.0)
                except asyncio.TimeoutError:
                    pass
                continue
            await self._execute(job)
        log.info("worker stopped")

    async def _execute(self, job: dict) -> None:
        db = self.deps.db
        kind = job["kind"]
        try:
            if kind == "ingest" and job["document_id"]:
                await process_document(job["document_id"], self.deps)
            elif kind == "embed":
                await self._embed(job)
            elif kind == "reindex":
                result = reindex_documents(db)
                log.info("reindex complete: %s", result)
            else:
                log.warning("unknown job kind %s", kind)
            jobs.mark_done(db, job["id"])
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.exception("job %s (%s) failed", job["id"], kind)
            jobs.mark_failed(db, job["id"], str(exc))
            if kind == "ingest" and job["document_id"]:
                doc = documents.get_document(db, job["document_id"])
                if doc and doc["status"] not in ("ready", "needs_review"):
                    documents.set_status(db, job["document_id"], "failed", error=str(exc)[:500])

    async def _embed(self, job: dict) -> None:
        db = self.deps.db
        total = 0
        for _ in range(30):
            done = await embed_pending_chunks(
                db, self.deps.client, self.deps.settings, limit=96
            )
            if done == 0:
                break
            total += done

        if job["document_id"] and total:
            documents.update_document(db, job["document_id"], indexed_at=now_iso())

        remaining = db.query_one(
            "SELECT COUNT(*) AS n FROM chunks WHERE embedding IS NULL"
        )
        if remaining and int(remaining["n"]) > 0 and total > 0:
            jobs.enqueue(db, "embed", job["document_id"], delay_seconds=2)
            self.kick()
