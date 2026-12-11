"""OCR: Tesseract first, local vision model as a rescue path.

Tesseract is fast and accurate on dense text. When it is missing, or returns
very little with low confidence, the page image is handed to the local
vision-capable model instead.
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import os
import shutil
from pathlib import Path

from PIL import Image

from app.ai.ollama_client import OllamaClient, OllamaError
from app.config import Settings

log = logging.getLogger(__name__)

TESSERACT_HINTS = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
)

VISION_PROMPT = """Transcribe every piece of text visible in this image exactly.
Preserve line breaks. Do not add commentary, descriptions or translations.
If the image contains no text, reply with an empty response."""


class OcrEngine:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.cmd = self._find_tesseract(settings.tesseract_cmd)
        self._pytesseract = None
        if self.cmd:
            try:
                import pytesseract

                pytesseract.pytesseract.tesseract_cmd = self.cmd
                self._pytesseract = pytesseract
            except ImportError:  # pragma: no cover
                log.warning("pytesseract is not installed")
        if not self.available:
            log.warning("Tesseract not found; OCR will rely on the vision model")

    @staticmethod
    def _find_tesseract(configured: str | None) -> str | None:
        candidates = [configured] if configured else []
        candidates.append(shutil.which("tesseract"))
        candidates.extend(TESSERACT_HINTS)
        for candidate in candidates:
            if candidate and Path(candidate).exists():
                return candidate
        return None

    @property
    def available(self) -> bool:
        return self._pytesseract is not None and self.cmd is not None

    # -- tesseract ---------------------------------------------------------
    def _run_tesseract(self, png: bytes) -> tuple[str, float]:
        if not self.available:
            return "", 0.0
        try:
            image = Image.open(io.BytesIO(png))
            data = self._pytesseract.image_to_data(
                image,
                config="--psm 3",
                output_type=self._pytesseract.Output.DICT,
            )
        except Exception as exc:
            log.warning("tesseract failed: %s", exc)
            return "", 0.0

        words: list[str] = []
        confidences: list[float] = []
        for text, conf in zip(data.get("text", []), data.get("conf", [])):
            text = (text or "").strip()
            if not text:
                continue
            try:
                score = float(conf)
            except (TypeError, ValueError):
                continue
            if score < 0:
                continue
            words.append(text)
            confidences.append(score)

        if not words:
            return "", 0.0
        mean = sum(confidences) / len(confidences)
        return " ".join(words), mean

    # -- combined ----------------------------------------------------------
    async def read(
        self,
        png: bytes,
        client: OllamaClient | None,
        settings: Settings,
    ) -> tuple[str, float, str]:
        """Return (text, confidence, method)."""

        text, confidence = await asyncio.to_thread(self._run_tesseract, png)
        text = text.replace("\x0c", " ").strip()

        good_enough = (
            len(text) >= settings.ocr_min_chars_per_page
            and confidence >= settings.ocr_confidence_floor
        )
        if good_enough:
            return text, confidence, "tesseract"

        if settings.vision_fallback and client is not None:
            try:
                encoded = base64.b64encode(png).decode("ascii")
                vision_text = await client.describe_image(encoded, VISION_PROMPT)
                vision_text = vision_text.strip()
                if len(vision_text) > len(text):
                    log.info("vision OCR produced %d chars (tesseract %d)", len(vision_text), len(text))
                    return vision_text, -1.0, "vision"
            except (OllamaError, Exception) as exc:  # noqa: B014 - never fail ingestion on OCR
                log.warning("vision OCR unavailable: %s", exc)

        return text, confidence, "tesseract"
