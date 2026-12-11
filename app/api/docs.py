"""Document browsing, file streaming and lifecycle actions."""

from __future__ import annotations

import logging
from pathlib import Path
from urllib.parse import urlencode

from fastapi import APIRouter, Form, Request
from fastapi.responses import FileResponse, HTMLResponse, Response

from app.api import navigation
from app.api.viewer import build_viewer
from app.core.repositories import documents, file_ops
from app.core.util import json_loads
from app.state import AppState
from app.taxonomy import resolve_category
from app.vault import fsops, journal, layout
from app.vault.fsops import readable_size, sanitize_component

log = logging.getLogger(__name__)

router = APIRouter()


def _state(request: Request) -> AppState:
    return request.app.state.documind


def list_context(
    state: AppState,
    *,
    q: str = "",
    category: str = "",
    status: str = "",
) -> dict:
    rows = documents.list_documents(
        state.db,
        query=q or None,
        category=category or None,
        status=status or None,
        limit=300,
    )
    for row in rows:
        row["size_label"] = readable_size(row.get("size_bytes") or 0)
        row["metadata"] = json_loads(row.get("metadata_json"), {})
    poll = "/documents/rows"
    query = urlencode({k: v for k, v in (("q", q), ("category", category), ("status", status)) if v})
    if query:
        poll = f"{poll}?{query}"
    return {
        "documents": rows,
        "counts": documents.counts(state.db),
        "poll_url": poll,
        "q": q,
        "category": category,
        "status": status,
        "categories": sorted({row["category"] for row in rows if row.get("category")}),
    }


@router.get("/", response_class=HTMLResponse)
async def library(request: Request, q: str = "", category: str = "", status: str = "") -> HTMLResponse:
    state = _state(request)
    context = list_context(state, q=q, category=category, status=status)
    context.update({"request": request, "title": "Library"})
    return state.templates.TemplateResponse(request, "library.html", context)


@router.get("/documents/rows", response_class=HTMLResponse)
async def document_rows(
    request: Request, q: str = "", category: str = "", status: str = ""
) -> HTMLResponse:
    state = _state(request)
    context = list_context(state, q=q, category=category, status=status)
    context["request"] = request
    return state.templates.TemplateResponse(request, "partials/doc_rows.html", context)


@router.get("/documents/{doc_id}", response_class=HTMLResponse)
async def document_detail(
    request: Request,
    doc_id: str,
    page: int = 0,
    line: int = 0,
    chunk: str = "",
    quote: str = "",
) -> HTMLResponse:
    state = _state(request)
    document = documents.get_document(state.db, doc_id)
    if document is None:
        return HTMLResponse("<h1>Document not found</h1>", status_code=404)

    document["metadata"] = json_loads(document.get("metadata_json"), {})
    document["size_label"] = readable_size(document.get("size_bytes") or 0)
    chunks = documents.chunks_for_document(state.db, doc_id)
    ops = [op for op in file_ops.recent(state.db, 50) if op["document_id"] == doc_id]
    can_undo = bool(file_ops.latest_undoable(state.db, doc_id))
    context = {
        "request": request,
        "title": document.get("title") or document["original_filename"],
        "document": document,
        "chunks": chunks[:12],
        "chunk_count": len(chunks),
        "file_ops": ops,
        "can_undo": can_undo,
        "exists": _document_path(state, document) is not None,
        "viewer": build_viewer(
            state,
            document,
            chunks,
            page=page,
            line=line,
            chunk_id=chunk,
            quote=quote,
        ),
    }
    return state.templates.TemplateResponse(request, "document.html", context)


def _document_path(state: AppState, document: dict) -> Path | None:
    rel = document.get("rel_path")
    if not rel:
        return None
    try:
        return layout.from_rel(state.settings.data_dir, rel)
    except Exception:
        return None


@router.get("/documents/{doc_id}/file")
async def document_file(request: Request, doc_id: str, download: int = 0) -> Response:
    state = _state(request)
    document = documents.get_document(state.db, doc_id)
    if document is None:
        return HTMLResponse("Document not found", status_code=404)

    path = _document_path(state, document)
    if path is None or not path.exists():
        return HTMLResponse("The original file is missing from disk.", status_code=404)

    return FileResponse(
        path,
        media_type=document.get("mime") or "application/octet-stream",
        filename=document.get("current_filename") or document["original_filename"],
        content_disposition_type="attachment" if download else "inline",
    )


@router.post("/documents/{doc_id}/delete")
async def delete_document(request: Request, doc_id: str, next: str = "") -> Response:
    state = _state(request)
    document = documents.get_document(state.db, doc_id)
    if document is None:
        return HTMLResponse("Document not found", status_code=404)

    path = _document_path(state, document)
    if path is not None and path.exists():
        # Move to trash first: the row is only removed once the file is safe.
        trash = state.settings.trash_path
        trash.mkdir(parents=True, exist_ok=True)
        try:
            fsops.move_into(trash, path, path.stem, path.suffix)
        except Exception as exc:
            log.error("could not move %s to trash: %s", path, exc)
            return HTMLResponse(
                f'<div class="notice error">Could not remove file: {exc}</div>', status_code=500
            )

    documents.delete_document(state.db, doc_id)
    response = navigation.redirect(request, navigation.safe_next(next, "/"))
    response.headers["HX-Trigger"] = "documents-changed"
    return response


@router.post("/documents/{doc_id}/accept")
async def accept_document(request: Request, doc_id: str, next: str = "") -> Response:
    state = _state(request)
    document = documents.get_document(state.db, doc_id)
    if document is None:
        return HTMLResponse("Document not found", status_code=404)
    if document["status"] == "failed":
        return HTMLResponse(
            '<div class="notice error">A failed document must be reprocessed '
            "or deleted.</div>",
            status_code=400,
        )
    if document["status"] in documents.ACTIVE_STATUSES:
        return HTMLResponse(
            '<div class="notice warn">This document is still being processed.</div>',
            status_code=409,
        )

    documents.set_status(
        state.db, doc_id, "ready", error=None, review_reason=None, needs_review=False
    )
    return navigation.redirect(request, navigation.safe_next(next, "/review"))


@router.post("/documents/{doc_id}/refile")
async def refile_document(
    request: Request,
    doc_id: str,
    target: str = Form(...),
    title: str = Form(""),
    next: str = "",
) -> Response:
    """Apply a human correction: new category and/or title, then accept."""

    state = _state(request)
    document = documents.get_document(state.db, doc_id)
    if document is None:
        return HTMLResponse("Document not found", status_code=404)
    if document["status"] == "failed":
        return HTMLResponse(
            '<div class="notice error">A failed document must be reprocessed '
            "or deleted.</div>",
            status_code=400,
        )
    if document["status"] in documents.ACTIVE_STATUSES:
        return HTMLResponse(
            '<div class="notice warn">This document is still being processed.</div>',
            status_code=409,
        )

    path = _document_path(state, document)
    if path is None or not path.exists():
        return HTMLResponse(
            '<div class="notice error">The stored file is missing from disk.</div>',
            status_code=404,
        )

    root, _, sub = target.partition("/")
    root, sub = resolve_category(root, sub)

    current_name = document.get("current_filename") or document["original_filename"]
    submitted = title.strip()
    changed_title = bool(submitted) and submitted != (document.get("title") or "")
    if changed_title:
        stem = sanitize_component(submitted, fallback="Document", max_len=110)
    else:
        stem = sanitize_component(Path(current_name).stem, fallback="Document", max_len=110)

    destination_dir = layout.category_dir(state.settings.vault_path, root, sub)
    try:
        already_there = (
            path.resolve().parent == destination_dir.resolve() and path.stem == stem
        )
    except OSError:
        already_there = False

    if not already_there:
        try:
            journal.move_to_vault(
                state.db,
                document_id=doc_id,
                data_dir=state.settings.data_dir,
                src=path,
                vault=state.settings.vault_path,
                root=root,
                sub=sub,
                stem=stem,
                ext=Path(current_name).suffix,
            )
        except Exception as exc:
            log.warning("refile failed for %s: %s", doc_id, exc)
            return HTMLResponse(
                f'<div class="notice error">Could not move the file: {exc}</div>',
                status_code=500,
            )

    if changed_title:
        documents.update_document(
            state.db, doc_id, title=sanitize_component(submitted, fallback="Document", max_len=120)
        )

    documents.set_status(
        state.db, doc_id, "ready", error=None, review_reason=None, needs_review=False
    )
    return navigation.redirect(request, navigation.safe_next(next, "/review"))


@router.post("/documents/{doc_id}/undo")
async def undo_move(request: Request, doc_id: str) -> Response:
    state = _state(request)
    try:
        journal.undo_last_move(state.db, state.settings.data_dir, doc_id)
    except Exception as exc:
        log.warning("undo failed for %s: %s", doc_id, exc)
        return HTMLResponse(f'<div class="notice error">{exc}</div>', status_code=400)

    return navigation.redirect(request, f"/documents/{doc_id}")
