"""Upload endpoint.

Files are streamed to staging while hashing, deduplicated by content, then
handed to the worker. The request never waits for AI processing.
"""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Request, UploadFile
from fastapi.responses import HTMLResponse, Response

from app.api import navigation
from app.core.repositories import documents, jobs
from app.core.util import new_id
from app.state import AppState
from app.vault import layout

log = logging.getLogger(__name__)

router = APIRouter()

CHUNK = 1024 * 1024


def _state(request: Request) -> AppState:
    return request.app.state.documind


async def _save_stream(upload: UploadFile, staging: Path, max_bytes: int) -> tuple[Path, str, int]:
    suffix = Path(upload.filename or "").suffix.lower()
    suffix = suffix[:12] if suffix.isalnum() or suffix.startswith(".") else ""
    target = staging / f"{new_id()}{suffix}"

    digest = hashlib.sha256()
    size = 0
    try:
        with open(target, "wb") as handle:
            while True:
                block = await upload.read(CHUNK)
                if not block:
                    break
                size += len(block)
                if size > max_bytes:
                    raise ValueError(
                        f"file is larger than the {max_bytes // (1024 * 1024)} MB limit"
                    )
                digest.update(block)
                handle.write(block)
            handle.flush()
            os.fsync(handle.fileno())
    except Exception:
        target.unlink(missing_ok=True)
        raise

    return target, digest.hexdigest(), size


async def ingest_upload(state: AppState, upload: UploadFile) -> dict[str, Any]:
    settings = state.settings
    name = Path(upload.filename or "upload").name
    staging = settings.staging_path
    staging.mkdir(parents=True, exist_ok=True)

    temp, sha, size = await _save_stream(upload, staging, settings.max_upload_mb * 1024 * 1024)

    if size == 0:
        temp.unlink(missing_ok=True)
        return {"kind": "error", "text": f"{name}: file is empty"}

    existing = documents.get_by_hash(state.db, sha)
    if existing:
        temp.unlink(missing_ok=True)
        return {
            "kind": "duplicate",
            "text": f"{name}: already in your library",
            "doc_id": existing["id"],
        }

    rel = layout.to_rel(settings.data_dir, temp)
    document = documents.create_document(
        state.db,
        sha256=sha,
        original_filename=name,
        rel_path=rel,
        mime=upload.content_type or "application/octet-stream",
        size_bytes=size,
    )
    jobs.enqueue(state.db, "ingest", document["id"])
    log.info("queued %s (%s, %d bytes)", name, document["id"], size)
    return {"kind": "ok", "text": f"{name}: queued for processing", "doc_id": document["id"]}


@router.post("/upload", response_class=HTMLResponse)
async def upload(
    request: Request,
    files: list[UploadFile] = File(...),
) -> HTMLResponse:
    state = _state(request)
    notices: list[dict[str, Any]] = []
    total = state.settings.max_upload_mb * 1024 * 1024

    if sum(1 for _ in files) > 50:
        return HTMLResponse('<div class="notice error">Too many files in one upload (max 50).</div>')

    for upload_file in files:
        if not upload_file.filename:
            continue
        try:
            notices.append(await ingest_upload(state, upload_file))
        except Exception as exc:
            log.warning("upload failed for %s: %s", upload_file.filename, exc)
            notices.append({"kind": "error", "text": f"{upload_file.filename}: {exc}"})
        finally:
            await upload_file.close()

    state.worker.kick()

    response = state.templates.TemplateResponse(
        request, "partials/upload_result.html", {"notices": notices}
    )
    response.headers["HX-Trigger"] = "documents-changed"
    return response


@router.post("/documents/{doc_id}/retry")
async def retry(request: Request, doc_id: str, next: str = "") -> Response:
    state = _state(request)
    document = documents.get_document(state.db, doc_id)
    if document is None:
        return HTMLResponse('<div class="notice error">Document not found.</div>', status_code=404)

    documents.set_status(state.db, doc_id, "staged", error=None, review_reason=None, needs_review=False)
    jobs.enqueue(state.db, "ingest", doc_id)
    state.worker.kick()

    target = navigation.safe_next(next, f"/documents/{doc_id}")
    return navigation.redirect(request, target)
