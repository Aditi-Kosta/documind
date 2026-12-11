"""Image documents: rendered to PNG, then OCR'd by the pipeline."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image

from app.config import Settings
from app.ingest.extractors.base import BaseExtractor, Extraction, ExtractionError, Page, register

MAX_SIDE = 3200


@register
class ImageExtractor(BaseExtractor):
    kinds = ("image",)

    def extract(self, path: Path, settings: Settings) -> Extraction:
        try:
            with Image.open(path) as image:
                image = image.convert("RGB")
                if max(image.size) > MAX_SIDE:
                    ratio = MAX_SIDE / max(image.size)
                    image = image.resize(
                        (int(image.width * ratio), int(image.height * ratio))
                    )
                buffer = io.BytesIO()
                image.save(buffer, format="PNG")
        except Exception as exc:
            raise ExtractionError(f"cannot read image: {exc}") from exc

        return Extraction(
            pages=[Page(page_no=1, text="", image=buffer.getvalue())],
            metadata={"page_count": 1},
        )
