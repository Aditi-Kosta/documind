"""Small helpers shared by the HTML endpoints."""

from __future__ import annotations

from fastapi import Request
from fastapi.responses import RedirectResponse, Response


def safe_next(value: str | None, default: str) -> str:
    """Only allow redirects to a local path."""

    if value and value.startswith("/") and not value.startswith("//"):
        return value
    return default


def redirect(request: Request, target: str) -> Response:
    """Redirect normally, or tell htmx to navigate client-side."""

    if request.headers.get("hx-request"):
        return Response(headers={"HX-Redirect": target})
    return RedirectResponse(target, status_code=303)
