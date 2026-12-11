"""Extractor registry.

Importing this package registers every built-in extractor.
"""

from __future__ import annotations

from app.ingest.extractors import code, docx, image, pdf, pptx, text  # noqa: F401
from app.ingest.extractors.base import (  # noqa: F401
    BaseExtractor,
    Extraction,
    ExtractionError,
    Page,
    get_extractor,
    register,
)
