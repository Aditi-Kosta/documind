"""On-demand page rendering for the in-app document viewer.

PyMuPDF is already a dependency for extraction and OCR, so reusing it here keeps
the viewer fully local and avoids shipping a browser PDF engine. Rendered pages
are content-addressed by the document's SHA-256 and cached under ``data/cache``.
"""

from __future__ import annotations

import logging
import re
import threading
from pathlib import Path
from typing import Any

import pymupdf

from app.config import Settings
from app.core.util import normalize_for_match

log = logging.getLogger(__name__)

MAX_HIGHLIGHTS = 12
MAX_QUOTE = 400
_DRAW_LOCK = threading.Lock()


class RenderError(RuntimeError):
    """A page could not be rendered or the source is not a readable PDF."""


def _safe_sha(sha256: str) -> str:
    value = re.sub(r"[^0-9a-fA-F]", "", sha256 or "")[:64]
    if not value:
        raise RenderError("document has no content hash")
    return value.lower()


def cache_dir(settings: Settings, sha256: str) -> Path:
    return settings.cache_path / "pages" / _safe_sha(sha256)


def page_count(source: Path) -> int:
    try:
        with pymupdf.open(source) as document:
            if document.needs_pass:
                raise RenderError("PDF is password protected")
            return int(document.page_count)
    except RenderError:
        raise
    except Exception as exc:
        raise RenderError(f"cannot open PDF: {exc}") from exc


def render_page_png(
    settings: Settings,
    *,
    sha256: str,
    source: Path,
    page_no: int,
    dpi: int | None = None,
) -> Path:
    """Return a cached PNG of ``page_no`` (1-based), rendering it if needed."""

    try:
        page_no = int(page_no)
    except (TypeError, ValueError):
        raise RenderError("page number is not an integer") from None
    if page_no < 1:
        raise RenderError("page number must be positive")

    wanted_dpi = int(dpi or settings.viewer_dpi)
    wanted_dpi = max(72, min(wanted_dpi, settings.viewer_max_dpi))
    target = cache_dir(settings, sha256) / f"{page_no:04d}-{wanted_dpi}.png"
    if target.exists() and target.stat().st_size > 0:
        return target

    with _DRAW_LOCK:
        # Another request may have rendered it while this one waited.
        if target.exists() and target.stat().st_size > 0:
            return target

        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            with pymupdf.open(source) as document:
                if document.needs_pass:
                    raise RenderError("PDF is password protected")
                if page_no > document.page_count:
                    raise RenderError(
                        f"page {page_no} does not exist (document has "
                        f"{document.page_count})"
                    )
                page = document.load_page(page_no - 1)
                pixmap = page.get_pixmap(dpi=wanted_dpi, alpha=False)
                temporary = target.with_name(
                    f".{target.stem}.{threading.get_ident()}.tmp.png"
                )
                try:
                    pixmap.save(str(temporary))
                    temporary.replace(target)
                finally:
                    temporary.unlink(missing_ok=True)
        except RenderError:
            raise
        except Exception as exc:
            raise RenderError(f"cannot render page {page_no}: {exc}") from exc

    return target


def _variants(quote: str) -> list[str]:
    """Search variants, from the exact quote down to its first few words."""

    raw = (quote or "").strip()[:MAX_QUOTE]
    if not raw:
        return []

    collapsed = " ".join(raw.split())
    typographic = (
        collapsed.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", "-")
        .replace("\u2014", "-")
    )

    variants: list[str] = [raw, collapsed, typographic]

    # A verified quote is sometimes the model's first clause of a longer
    # sentence. Try the longest clauses too, not just its opening words.
    for part in sorted(
        (piece.strip() for piece in re.split(r"(?<=[.!?;:])\s+", collapsed)),
        key=len,
        reverse=True,
    )[:3]:
        if len(part) >= 16:
            variants.append(part)

    words = collapsed.split()
    for count in (18, 14, 12, 10, 8, 6):
        if len(words) > count:
            variants.append(" ".join(words[:count]))

    seen: set[str] = set()
    result: list[str] = []
    for variant in variants:
        variant = variant.strip(" \t\r\n\"'")
        if len(variant) < 4 or variant in seen:
            continue
        seen.add(variant)
        result.append(variant)
    return result


def _box(rect: Any, page: Any) -> dict[str, float]:
    width = float(page.rect.width) or 1.0
    height = float(page.rect.height) or 1.0
    if getattr(page, "rotation", 0):
        try:
            rect = rect * page.rotation_matrix
        except Exception:
            pass
    x = max(0.0, min(float(rect.x0), width))
    y = max(0.0, min(float(rect.y0), height))
    x1 = max(0.0, min(float(rect.x1), width))
    y1 = max(0.0, min(float(rect.y1), height))
    return {
        "x": round(x / width * 100, 3),
        "y": round(y / height * 100, 3),
        "w": round(max(0.0, x1 - x) / width * 100, 3),
        "h": round(max(0.0, y1 - y) / height * 100, 3),
    }


def _candidate_tokens(quote: str) -> list[list[str]]:
    """Ordered token candidates, longest/most exact first."""

    seen: set[tuple[str, ...]] = set()
    result: list[list[str]] = []
    for variant in _variants(quote):
        tokens = normalize_for_match(variant).split()
        if len(tokens) < 2:
            continue
        key = tuple(tokens)
        if key in seen:
            continue
        seen.add(key)
        result.append(tokens)
        # Clause-level fallbacks make line-wrapped quotes searchable without
        # falling all the way back to a short, repetitive phrase.
        for count in (len(tokens) - 1, max(4, len(tokens) // 2)):
            if count < 2 or count >= len(tokens):
                continue
            shorter = tuple(tokens[:count])
            if shorter not in seen:
                seen.add(shorter)
                result.append(list(shorter))
    return result


def _word_boxes(page: Any, quote: str) -> list[dict[str, float]]:
    """Match the quote as a run of extracted words.

    ``Page.search_for`` is intentionally literal: PDF extraction often inserts
    large spaces or line breaks that the model's quote does not contain. Matching
    normalised word runs is both more forgiving and produces cleaner line-level
    highlights.
    """

    try:
        words = page.get_text("words", sort=True) or []
    except Exception:
        return []
    if not words:
        return []

    page_words = [(normalize_for_match(str(word[4])), word) for word in words]
    page_tokens = [item[0] for item in page_words]

    for candidate in _candidate_tokens(quote):
        length = len(candidate)
        if length < 2:
            continue
        for start in range(0, len(page_tokens) - length + 1):
            if page_tokens[start : start + length] != candidate:
                continue

            lines: dict[tuple[int, int], Any] = {}
            for _, word in page_words[start : start + length]:
                key = (int(word[5]), int(word[6]))
                rect = pymupdf.Rect(word[:4])
                lines[key] = rect if key not in lines else lines[key] | rect

            boxes = [_box(rect, page) for rect in lines.values()]
            boxes = [box for box in boxes if box["w"] > 0 and box["h"] > 0]
            if boxes:
                return boxes[:MAX_HIGHLIGHTS]
    return []


def _normalised_boxes(page: Any, quote: str) -> list[dict[str, float]]:
    boxes = _word_boxes(page, quote)
    if boxes:
        return boxes

    # Last-resort literal search for excerpts whose word extraction is unusual.
    for variant in _variants(quote):
        try:
            hits = page.search_for(variant) or []
        except Exception:
            hits = []
        if not hits:
            continue
        boxes = [_box(rect, page) for rect in hits[:MAX_HIGHLIGHTS]]
        boxes = [box for box in boxes if box["w"] > 0 and box["h"] > 0]
        if boxes:
            return boxes
    return []


def page_highlights(
    settings: Settings,
    *,
    source: Path,
    page_no: int,
    quote: str,
) -> list[dict[str, float]]:
    """Return quote rectangles as percentages of the rendered page."""

    if not quote or not source.exists():
        return []
    try:
        with pymupdf.open(source) as document:
            if document.needs_pass or page_no < 1 or page_no > document.page_count:
                return []
            page = document.load_page(page_no - 1)
            return _normalised_boxes(page, quote)
    except Exception as exc:
        log.debug("could not locate quote on page %s: %s", page_no, exc)
        return []
