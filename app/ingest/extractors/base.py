"""Extractor contract and registry."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from app.config import Settings


class ExtractionError(RuntimeError):
    """The document cannot be read (corrupt, encrypted, unsupported)."""


@dataclass
class Page:
    page_no: int | None
    text: str = ""
    # Rendered page image, present when the page needs OCR.
    image: bytes | None = None


@dataclass
class Extraction:
    pages: list[Page] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    @property
    def text(self) -> str:
        parts = []
        for page in self.pages:
            body = (page.text or "").strip()
            if not body:
                continue
            if page.page_no:
                parts.append(f"[page {page.page_no}]\n{body}")
            else:
                parts.append(body)
        return "\n\n".join(parts)


class BaseExtractor:
    kinds: tuple[str, ...] = ()

    def extract(self, path: Path, settings: Settings) -> Extraction:
        raise NotImplementedError

    def needs_ocr(self, page: Page, settings: Settings) -> bool:
        return bool(page.image) and len(page.text.strip()) < settings.ocr_min_chars_per_page


_REGISTRY: dict[str, BaseExtractor] = {}
_INSTANCES: dict[type[BaseExtractor], BaseExtractor] = {}


def register(cls: type[BaseExtractor]) -> type[BaseExtractor]:
    """Class decorator: register a stateless extractor instance per kind."""

    instance = cls()
    for kind in cls.kinds:
        _REGISTRY[kind] = instance
    _INSTANCES[cls] = instance
    return cls


def get_extractor(kind: str) -> BaseExtractor:
    try:
        return _REGISTRY[kind]
    except KeyError:
        raise ExtractionError(f"no extractor registered for {kind!r}") from None
