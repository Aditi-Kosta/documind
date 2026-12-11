"""PDF text extraction with per-page image rendering for OCR."""

from __future__ import annotations

from pathlib import Path

import pymupdf

from app.config import Settings
from app.ingest.extractors.base import BaseExtractor, Extraction, ExtractionError, Page, register


@register
class PdfExtractor(BaseExtractor):
    kinds = ("pdf",)

    def extract(self, path: Path, settings: Settings) -> Extraction:
        try:
            document = pymupdf.open(path)
        except Exception as exc:
            raise ExtractionError(f"cannot open PDF: {exc}") from exc

        try:
            if document.needs_pass:
                raise ExtractionError("PDF is password protected")
            if document.page_count == 0:
                raise ExtractionError("PDF has no pages")

            warnings: list[str] = []
            limit = min(document.page_count, settings.max_pages)
            if document.page_count > limit:
                warnings.append(
                    f"only the first {limit} of {document.page_count} pages were processed"
                )

            pages: list[Page] = []
            for index in range(limit):
                page = document.load_page(index)
                text = page.get_text("text", sort=True) or ""
                image = None
                sparse = len(text.strip()) < settings.ocr_min_chars_per_page
                # Only render pages that plausibly need OCR: scanned pages carry
                # images, and truly empty pages may be photographs.
                if sparse and (page.get_images() or len(text.strip()) < 20):
                    try:
                        pixmap = page.get_pixmap(dpi=settings.ocr_dpi)
                        image = pixmap.tobytes("png")
                    except Exception as exc:  # rendering a broken page must not stop the doc
                        warnings.append(f"page {index + 1} could not be rendered: {exc}")
                pages.append(Page(page_no=index + 1, text=text, image=image))

            metadata = {
                "page_count": document.page_count,
                "pdf_title": (document.metadata or {}).get("title") or "",
                "pdf_author": (document.metadata or {}).get("author") or "",
            }
            return Extraction(pages=pages, warnings=warnings, metadata=metadata)
        finally:
            document.close()
