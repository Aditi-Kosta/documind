"""Source code and configuration extraction.

Code is kept verbatim: newlines and indentation are part of the content, so the
text is not collapsed the way prose is. Chunking happens in ``chunk_code``.
"""

from __future__ import annotations

from pathlib import Path

from app.config import Settings
from app.ingest.extractors.base import (
    BaseExtractor,
    Extraction,
    ExtractionError,
    Page,
    register,
)
from app.ingest.extractors.text import decode_bytes

MAX_CODE_BYTES = 16 * 1024 * 1024


@register
class CodeExtractor(BaseExtractor):
    kinds = ("code",)

    def extract(self, path: Path, settings: Settings) -> Extraction:
        try:
            raw = Path(path).read_bytes()
        except OSError as exc:
            raise ExtractionError(f"cannot read file: {exc}") from exc

        truncated = len(raw) > MAX_CODE_BYTES
        if truncated:
            raw = raw[:MAX_CODE_BYTES]

        try:
            text = decode_bytes(raw)
        except ExtractionError:
            if not truncated:
                raise
            # A byte cut can land inside a character; replacement is better
            # than refusing to index the rest of a large file.
            text = raw.decode("utf-8", errors="replace")

        text = text.replace("\r\n", "\n").replace("\r", "\n")
        if not text.strip():
            raise ExtractionError("file contains no text")

        warnings = []
        if truncated:
            warnings.append("only the first 16 MB of source was indexed")

        return Extraction(
            pages=[Page(page_no=None, text=text)],
            warnings=warnings,
            metadata={
                "page_count": None,
                "line_count": text.count("\n") + 1,
            },
        )
