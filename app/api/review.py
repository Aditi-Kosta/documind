"""Review queue: documents the pipeline was unsure about, or that failed."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from app.core.repositories import documents
from app.core.util import json_loads
from app.state import AppState
from app.taxonomy import CATEGORIES
from app.vault.fsops import readable_size

router = APIRouter()


def _state(request: Request) -> AppState:
    return request.app.state.documind


@router.get("/review", response_class=HTMLResponse)
async def review_page(request: Request) -> HTMLResponse:
    state = _state(request)
    rows = documents.list_review(state.db)
    for row in rows:
        row["size_label"] = readable_size(row.get("size_bytes") or 0)
        row["metadata"] = json_loads(row.get("metadata_json"), {})
        category = row.get("category") or "Other"
        subcategory = row.get("subcategory") or "Other"
        row["target"] = f"{category}/{subcategory}"

    targets = [
        f"{root}/{sub}" for root, subs in CATEGORIES.items() for sub in subs
    ]
    return state.templates.TemplateResponse(
        request,
        "review.html",
        {
            "request": request,
            "title": "Review queue",
            "documents": rows,
            "targets": targets,
        },
    )
