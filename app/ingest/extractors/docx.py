"""DOCX extraction."""

from __future__ import annotations

from pathlib import Path

from docx import Document

from app.config import Settings
from app.ingest.extractors.base import BaseExtractor, Extraction, ExtractionError, Page, register


@register
class DocxExtractor(BaseExtractor):
    kinds = ("docx",)

    def extract(self, path: Path, settings: Settings) -> Extraction:
        try:
            document = Document(str(path))
        except Exception as exc:
            raise ExtractionError(f"cannot open DOCX: {exc}") from exc

        blocks: list[str] = []
        for paragraph in document.paragraphs:
            text = paragraph.text.strip()
            if text:
                blocks.append(text)

        for table in document.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells]
                line = " | ".join(cell for cell in cells if cell)
                if line:
                    blocks.append(line)

        text = "\n".join(blocks)
        warnings = [] if text.strip() else ["no text found in DOCX"]
        return Extraction(
            pages=[Page(page_no=None, text=text)],
            warnings=warnings,
            metadata={"page_count": None},
        )
