"""Plain-text and Markdown extraction."""

from __future__ import annotations

from pathlib import Path

from app.config import Settings
from app.ingest.extractors.base import BaseExtractor, Extraction, ExtractionError, Page, register


def decode_bytes(raw: bytes) -> str:
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig", errors="replace")
    for encoding in ("utf-8", "cp1252"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ExtractionError("text file has an unknown encoding")


@register
class TextExtractor(BaseExtractor):
    kinds = ("text",)

    def extract(self, path: Path, settings: Settings) -> Extraction:
        try:
            raw = Path(path).read_bytes()
        except OSError as exc:
            raise ExtractionError(f"cannot read file: {exc}") from exc

        text = decode_bytes(raw[: 4 * 1024 * 1024])
        if not text.strip():
            raise ExtractionError("file contains no text")

        return Extraction(
            pages=[Page(page_no=None, text=text)],
            metadata={"page_count": None},
        )
