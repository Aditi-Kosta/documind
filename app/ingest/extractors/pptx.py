"""PPTX extraction, one page per slide."""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation

from app.config import Settings
from app.ingest.extractors.base import BaseExtractor, Extraction, ExtractionError, Page, register


@register
class PptxExtractor(BaseExtractor):
    kinds = ("pptx",)

    def extract(self, path: Path, settings: Settings) -> Extraction:
        try:
            presentation = Presentation(str(path))
        except Exception as exc:
            raise ExtractionError(f"cannot open PPTX: {exc}") from exc

        pages: list[Page] = []
        for index, slide in enumerate(presentation.slides, start=1):
            parts: list[str] = []
            for shape in slide.shapes:
                if not getattr(shape, "has_text_frame", False):
                    continue
                for paragraph in shape.text_frame.paragraphs:
                    text = "".join(run.text for run in paragraph.runs).strip()
                    if text:
                        parts.append(text)
            try:
                notes = slide.notes_slide.notes_text_frame.text.strip()
                if notes:
                    parts.append(f"Notes: {notes}")
            except Exception:
                pass
            pages.append(Page(page_no=index, text="\n".join(parts)))

        if len(pages) > settings.max_pages:
            pages = pages[: settings.max_pages]

        return Extraction(pages=pages, metadata={"page_count": len(pages)})
