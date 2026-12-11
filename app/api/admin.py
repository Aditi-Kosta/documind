"""Health, maintenance and diagnostics."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

from app.core.repositories import documents, file_ops, jobs
from app.state import AppState
from app.vault import integrity

log = logging.getLogger(__name__)

router = APIRouter()


def _state(request: Request) -> AppState:
    return request.app.state.documind


@router.get("/health")
async def health_alias(request: Request) -> JSONResponse:
    return await api_health(request)


@router.get("/api/health")
async def api_health(request: Request) -> JSONResponse:
    state = _state(request)
    ollama = await state.client.health()
    counts = documents.counts(state.db)
    db_size = state.settings.db_path.stat().st_size if state.settings.db_path.exists() else 0
    return JSONResponse(
        {
            "ok": ollama["reachable"] and ollama["llm_ready"],
            "ollama": ollama,
            "ocr": {
                "tesseract": bool(state.ocr.cmd),
                "engine": state.ocr.cmd or "vision fallback only",
            },
            "documents": counts,
            "jobs_pending": jobs.pending_count(state.db),
            "database_bytes": db_size,
            "vault": str(state.settings.vault_path),
        }
    )


@router.get("/admin", response_class=HTMLResponse)
async def admin_page(request: Request) -> HTMLResponse:
    state = _state(request)
    ollama = await state.client.health()
    return state.templates.TemplateResponse(
        request,
        "admin.html",
        {
            "request": request,
            "title": "System",
            "health": ollama,
            "ocr_cmd": state.ocr.cmd,
            "counts": documents.counts(state.db),
            "jobs": jobs.recent(state.db, 15),
            "file_ops": file_ops.recent(state.db, 15),
            "settings": state.settings,
            "pending_jobs": jobs.pending_count(state.db),
        },
    )


@router.post("/admin/reindex")
async def reindex(request: Request) -> Response:
    state = _state(request)
    jobs.enqueue(state.db, "reindex")
    state.worker.kick()
    return RedirectResponse("/admin", status_code=303)


@router.post("/admin/integrity", response_class=HTMLResponse)
async def run_integrity(request: Request) -> HTMLResponse:
    state = _state(request)
    report = await asyncio.to_thread(integrity.check, state.db, state.settings)
    return state.templates.TemplateResponse(
        request, "partials/integrity.html", {"request": request, "report": report}
    )
