"""Structured-output schemas and the validation applied to model responses.

The LLM is treated as an untrusted text generator: anything it returns is
checked and normalised here before it can influence a filename or a database row.
"""

from __future__ import annotations

import re
from typing import Any

from app.taxonomy import CATEGORY_ROOTS, DOC_TYPES, resolve_category
from app.vault.fsops import sanitize_component

_MONTHS = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

_ISO = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_DMY = re.compile(r"\b(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})\b")
_D_MONTH_Y = re.compile(r"\b(\d{1,2})\s+([A-Za-z]{3,9})\.?,?\s+(\d{4})\b")
_MONTH_D_Y = re.compile(r"\b([A-Za-z]{3,9})\.?\s+(\d{1,2}),?\s+(\d{4})\b")
_MONTH_Y = re.compile(r"\b([A-Za-z]{3,9})\.?,?\s+(\d{4})\b")


def parse_date(value: str | None) -> str:
    """Best-effort conversion of a human date to ISO YYYY-MM-DD."""

    text = (value or "").strip()
    if not text:
        return ""

    match = _ISO.search(text)
    if match:
        year, month, day = (int(part) for part in match.groups())
        if 1 <= month <= 12 and 1 <= day <= 31:
            return f"{year:04d}-{month:02d}-{day:02d}"

    match = _DMY.search(text)
    if match:
        day, month, year = (int(part) for part in match.groups())
        if 1 <= month <= 12 and 1 <= day <= 31:
            return f"{year:04d}-{month:02d}-{day:02d}"

    match = _D_MONTH_Y.search(text)
    if match:
        day_text, month_text, year_text = match.groups()
        month = _MONTHS.get(month_text.lower())
        if month:
            day, year = int(day_text), int(year_text)
            if 1 <= day <= 31:
                return f"{year:04d}-{month:02d}-{day:02d}"

    match = _MONTH_D_Y.search(text)
    if match:
        month_text, day_text, year_text = match.groups()
        month = _MONTHS.get(month_text.lower())
        if month:
            day, year = int(day_text), int(year_text)
            if 1 <= day <= 31:
                return f"{year:04d}-{month:02d}-{day:02d}"

    match = _MONTH_Y.search(text)
    if match:
        month_text, year_text = match.groups()
        month = _MONTHS.get(month_text.lower())
        if month:
            return f"{int(year_text):04d}-{month:02d}-01"

    return ""


ANALYSIS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "doc_type": {"type": "string", "enum": list(DOC_TYPES)},
        "category": {"type": "string", "enum": list(CATEGORY_ROOTS)},
        "subcategory": {"type": "string"},
        "title": {"type": "string"},
        "summary": {"type": "string"},
        "issuer": {"type": "string"},
        "subject": {"type": "string"},
        "document_date": {"type": "string"},
        "person": {"type": "string"},
        "start_date": {"type": "string"},
        "end_date": {"type": "string"},
        "key_facts": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "number"},
    },
    "required": [
        "doc_type",
        "category",
        "subcategory",
        "title",
        "summary",
        "document_date",
        "confidence",
    ],
}

ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "ref": {"type": "integer"},
                    "quote": {"type": "string"},
                },
                "required": ["ref", "quote"],
            },
        },
        "confidence": {"type": "number"},
        "missing_info": {"type": "string"},
    },
    "required": ["answer", "citations", "confidence"],
}


def _clean(value: Any, limit: int) -> str:
    text = str(value or "").strip()
    text = re.sub(r"\s+", " ", text)
    return text[:limit].strip()


def validate_analysis(
    payload: dict[str, Any],
    *,
    fallback_title: str,
    fallback_date: str = "",
) -> dict[str, Any]:
    """Normalise model output. Raises ValueError if it is unusable."""

    if not isinstance(payload, dict):
        raise ValueError("analysis payload is not an object")

    warnings: list[str] = []

    doc_type = _clean(payload.get("doc_type"), 40).lower().replace(" ", "_")
    if doc_type not in DOC_TYPES:
        warnings.append(f"unknown doc_type {doc_type!r}")
        doc_type = "other"

    category, subcategory = resolve_category(
        _clean(payload.get("category"), 40), _clean(payload.get("subcategory"), 40)
    )

    title = _clean(payload.get("title"), 160) or fallback_title
    summary = _clean(payload.get("summary"), 700)
    if not summary:
        raise ValueError("summary is missing")

    document_date = parse_date(payload.get("document_date")) or parse_date(fallback_date)
    start_date = parse_date(payload.get("start_date"))
    end_date = parse_date(payload.get("end_date"))
    if end_date and start_date and end_date < start_date:
        start_date, end_date = end_date, start_date
        warnings.append("start/end dates were swapped")

    key_facts: list[str] = []
    raw_facts = payload.get("key_facts") or []
    if isinstance(raw_facts, str):
        raw_facts = [raw_facts]
    if isinstance(raw_facts, list):
        for item in raw_facts[:6]:
            fact = _clean(item, 240)
            if fact:
                key_facts.append(fact)

    try:
        confidence = float(payload.get("confidence") or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    metadata = {
        "issuer": _clean(payload.get("issuer"), 160),
        "subject": _clean(payload.get("subject"), 160),
        "person": _clean(payload.get("person"), 120),
        "document_date": document_date,
        "start_date": start_date,
        "end_date": end_date,
        "key_facts": key_facts,
    }

    if not document_date:
        warnings.append("no document date found")

    return {
        "doc_type": doc_type,
        "category": category,
        "subcategory": subcategory,
        "title": sanitize_component(title, fallback=fallback_title, max_len=120),
        "summary": summary,
        "document_date": document_date,
        "metadata": metadata,
        "confidence": confidence,
        "warnings": warnings,
    }
