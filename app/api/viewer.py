"""In-app document viewer.

PDF pages are rendered by PyMuPDF and served as cached PNGs. The citation quote
is located on the page with PyMuPDF's text search and drawn as an overlay, so a
grounded answer visibly points at the exact passage. Text, Markdown and source
files use a line-aware extracted-text view with the same quote highlighted.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any
from urllib.parse import quote as url_quote
from urllib.parse import urlencode

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, HTMLResponse, Response

from app.config import Settings
from app.core.repositories import documents
from app.core.util import normalize_for_match
from app.state import AppState
from app.vault import layout, render
from app.vault.render import RenderError

log = logging.getLogger(__name__)

router = APIRouter()

MAX_QUOTE = 400


def _state(request: Request) -> AppState:
    return request.app.state.documind


def viewer_href(
    doc_id: str,
    *,
    page_no: int | None = None,
    line_start: int | None = None,
    chunk_id: str | None = None,
    quote: str | None = None,
) -> str:
    params: dict[str, Any] = {}
    if page_no:
        params["page"] = int(page_no)
    if line_start:
        params["line"] = int(line_start)
    if chunk_id:
        params["chunk"] = chunk_id
    if quote:
        params["quote"] = str(quote)[:MAX_QUOTE]
    base = f"/documents/{url_quote(doc_id, safe='')}"
    return f"{base}?{urlencode(params)}" if params else base


def citation_href(citation: dict[str, Any]) -> str:
    """Deep-link a citation into the viewer at its page, line and passage."""

    return viewer_href(
        str(citation.get("doc_id") or ""),
        page_no=citation.get("page_no"),
        line_start=citation.get("line_start"),
        chunk_id=citation.get("chunk_id"),
        quote=citation.get("quote"),
    )


def _document_path(settings: Settings, document: dict[str, Any]) -> Path | None:
    rel = document.get("rel_path")
    if not rel:
        return None
    try:
        return layout.from_rel(settings.data_dir, rel)
    except Exception:
        return None


def _kind(document: dict[str, Any]) -> str:
    mime = (document.get("mime") or "").lower()
    if mime == "application/pdf":
        return "pdf"
    if mime.startswith("image/"):
        return "image"
    return "text"


def _normalized_with_map(text: str) -> tuple[str, list[int]]:
    """Normalise like ``normalize_for_match`` while retaining source offsets."""

    output: list[str] = []
    mapping: list[int] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char.isspace():
            start = index
            while index < len(text) and text[index].isspace():
                index += 1
            output.append(" ")
            mapping.append(start)
            continue

        if char in "\u2019\u2018":
            replacement = "'"
        elif char in "\u201c\u201d":
            replacement = '"'
        elif char in "\u2013\u2014":
            replacement = "-"
        else:
            replacement = char.lower()

        if not replacement:
            index += 1
            continue
        for piece in replacement:
            output.append(piece)
            mapping.append(index)
        index += 1

    return "".join(output), mapping


def find_quote_span(text: str, quote: str) -> tuple[int, int] | None:
    """Find a verified quote in the original text, returning source offsets."""

    if not text or not quote:
        return None

    normalized, mapping = _normalized_with_map(text)
    needle = normalize_for_match(quote)
    if not needle:
        return None

    position = normalized.find(needle)
    if position < 0:
        # Quotes are occasionally truncated to their first clause.
        words = needle.split()
        for count in (18, 12, 10, 8, 6):
            if len(words) <= count:
                continue
            probe = " ".join(words[:count])
            position = normalized.find(probe)
            if position >= 0:
                needle = probe
                break
    if position < 0 or not mapping:
        return None

    end_position = position + len(needle) - 1
    if end_position >= len(mapping):
        return None
    return mapping[position], mapping[end_position] + 1


def _text_lines(
    text: str,
    quote: str,
    *,
    line_start: int | None,
    requested_line: int = 0,
) -> tuple[list[dict[str, Any]], bool, int | None]:
    """Split chunk text into template-friendly lines, marking the quote."""

    source = text.replace("\r\n", "\n").replace("\r", "\n")
    span = find_quote_span(source, quote)
    start, end = span if span else (-1, -1)

    numbered = line_start is not None
    base = int(line_start or 1)
    lines: list[dict[str, Any]] = []
    cursor = 0
    target_line: int | None = None

    for offset, body in enumerate(source.split("\n")):
        line_end = cursor + len(body)
        number = base + offset if numbered else None

        before = ""
        marked = ""
        after = body
        if span and start < line_end and end > cursor:
            local_start = max(0, start - cursor)
            local_end = min(len(body), end - cursor)
            before = body[:local_start]
            marked = body[local_start:local_end]
            after = body[local_end:]
            if target_line is None and number is not None:
                target_line = number

        lines.append(
            {
                "number": number,
                "before": before,
                "match": marked,
                "after": after,
                "marked": bool(marked),
                "target": False,
            }
        )
        cursor = line_end + 1

    if numbered and requested_line and target_line is None:
        target_line = max(base, min(base + len(lines) - 1, int(requested_line)))
        for offset, line in enumerate(lines):
            if line["number"] == target_line:
                line["target"] = True
                break
    elif target_line is not None:
        for line in lines:
            if line["number"] == target_line:
                line["target"] = True
                break
    elif span:
        for line in lines:
            if line["marked"]:
                line["target"] = True
                break

    return lines, bool(span), target_line


def _select_chunk(
    chunks: list[dict[str, Any]],
    *,
    chunk_id: str = "",
    quote: str = "",
    page_no: int = 0,
    line: int = 0,
) -> dict[str, Any] | None:
    if not chunks:
        return None

    if chunk_id:
        for chunk in chunks:
            if chunk.get("id") == chunk_id:
                return chunk

    needle = normalize_for_match(quote)
    if needle:
        for chunk in chunks:
            if needle in normalize_for_match(chunk.get("text") or ""):
                return chunk

    if line:
        candidates = [
            chunk
            for chunk in chunks
            if chunk.get("line_start")
            and int(chunk["line_start"]) <= int(line)
        ]
        if candidates:
            return max(candidates, key=lambda chunk: int(chunk["line_start"]))

    if page_no:
        for chunk in chunks:
            if int(chunk.get("page_no") or 0) == int(page_no):
                return chunk

    return chunks[0]


def _chunk_label(chunk: dict[str, Any]) -> str:
    if chunk.get("page_no"):
        return f"Page {chunk['page_no']}"
    if chunk.get("line_start"):
        return f"Line {chunk['line_start']}"
    return f"Section {int(chunk.get('chunk_index') or 0) + 1}"


def _chunk_links(
    doc_id: str,
    chunks: list[dict[str, Any]],
    *,
    selected_id: str = "",
    quote: str = "",
) -> list[dict[str, Any]]:
    links: list[dict[str, Any]] = []
    for chunk in chunks[:200]:
        keep_quote = chunk.get("id") == selected_id
        links.append(
            {
                "id": chunk.get("id"),
                "label": _chunk_label(chunk),
                "active": chunk.get("id") == selected_id,
                "href": viewer_href(
                    doc_id,
                    page_no=chunk.get("page_no"),
                    line_start=chunk.get("line_start"),
                    chunk_id=chunk.get("id"),
                    quote=quote if keep_quote else None,
                ),
            }
        )
    return links


def build_viewer(
    state: AppState,
    document: dict[str, Any],
    chunks: list[dict[str, Any]],
    *,
    page: int = 0,
    line: int = 0,
    chunk_id: str = "",
    quote: str = "",
) -> dict[str, Any]:
    settings = state.settings
    quote = (quote or "").strip()[:MAX_QUOTE]
    kind = _kind(document)
    path = _document_path(settings, document)
    exists = bool(path and path.exists())
    selected = _select_chunk(
        chunks,
        chunk_id=chunk_id,
        quote=quote,
        page_no=page,
        line=line,
    )

    context: dict[str, Any] = {
        "kind": kind,
        "exists": exists,
        "quote": quote,
        "selected": selected,
        "chunks": _chunk_links(
            document["id"], chunks, selected_id=(selected or {}).get("id", ""), quote=quote
        ),
        "chunk_count": len(chunks),
        "file_url": f"/documents/{document['id']}/file",
        "download_url": f"/documents/{document['id']}/file?download=1",
        "page_no": page or (selected or {}).get("page_no") or 1,
        "highlighted": False,
        "highlights": [],
        "lines": [],
        "transcript": [],
        "transcript_highlighted": False,
        "page_count": int(document.get("page_count") or 0),
        "page_url": "",
        "prev_href": "",
        "next_href": "",
        "location": _chunk_label(selected) if selected else "",
        "quote_page": int((selected or {}).get("page_no") or 0) if quote else 0,
        "quote_href": "",
    }

    if quote:
        context["quote_href"] = viewer_href(
            document["id"],
            page_no=context["quote_page"] or None,
            line_start=(selected or {}).get("line_start"),
            chunk_id=(selected or {}).get("id"),
            quote=quote,
        )

    if kind == "pdf":
        active_page = int(page or (selected or {}).get("page_no") or 1)
        if exists and path is not None:
            try:
                actual_count = render.page_count(path)
                if actual_count:
                    context["page_count"] = actual_count
            except RenderError as exc:
                log.debug("cannot inspect PDF %s: %s", document["id"], exc)
        count = max(1, int(context["page_count"] or 1))
        active_page = max(1, min(active_page, count))
        context["page_no"] = active_page
        context["page_url"] = f"/documents/{document['id']}/pages/{active_page}.png"
        context["page_label"] = f"Page {active_page} of {count}"

        if quote and exists and path is not None:
            context["highlights"] = render.page_highlights(
                settings, source=path, page_no=active_page, quote=quote
            )
            context["highlighted"] = bool(context["highlights"])

        cite_page = int(context["quote_page"] or 0)
        context["prev_href"] = (
            viewer_href(
                document["id"],
                page_no=active_page - 1,
                quote=quote if quote and active_page - 1 == cite_page else None,
            )
            if active_page > 1
            else ""
        )
        context["next_href"] = (
            viewer_href(
                document["id"],
                page_no=active_page + 1,
                quote=quote if quote and active_page + 1 == cite_page else None,
            )
            if active_page < count
            else ""
        )
        return context

    if kind == "image":
        if selected:
            lines, highlighted, _ = _text_lines(
                selected.get("text") or "", quote, line_start=None, requested_line=line
            )
            context["transcript"] = lines
            context["transcript_highlighted"] = highlighted
        return context

    if selected:
        lines, highlighted, target = _text_lines(
            selected.get("text") or "",
            quote,
            line_start=selected.get("line_start"),
            requested_line=line,
        )
        context["lines"] = lines
        context["highlighted"] = highlighted
        context["target_line"] = target
        context["numbered"] = selected.get("line_start") is not None
        context["line_start"] = selected.get("line_start") or 1
        context["location"] = _chunk_label(selected)
        # For source code the cited passage can sit later in a multi-line
        # chunk. Point at the passage, not merely at the chunk's first line.
        if selected.get("line_start") and target:
            context["location"] = f"Line {target}"
        context["chunk_href"] = viewer_href(
            document["id"], chunk_id=selected.get("id"), quote=quote or None
        )
    return context


@router.get("/documents/{doc_id}/pages/{page_no}.png")
async def document_page_image(
    request: Request, doc_id: str, page_no: int, dpi: int | None = None
) -> Response:
    state = _state(request)
    document = documents.get_document(state.db, doc_id)
    if document is None:
        return HTMLResponse("Document not found", status_code=404)
    if (document.get("mime") or "").lower() != "application/pdf":
        return HTMLResponse("Not a PDF", status_code=404)

    path = _document_path(state.settings, document)
    if path is None or not path.exists():
        return HTMLResponse("The original file is missing from disk.", status_code=404)

    try:
        target = await asyncio.to_thread(
            render.render_page_png,
            state.settings,
            sha256=document.get("sha256") or "",
            source=path,
            page_no=page_no,
            dpi=dpi,
        )
    except RenderError as exc:
        log.warning("page render failed for %s page %s: %s", doc_id, page_no, exc)
        return HTMLResponse(str(exc), status_code=404)

    return FileResponse(
        target,
        media_type="image/png",
        headers={"Cache-Control": "private, max-age=31536000, immutable"},
    )
