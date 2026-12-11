"""Deterministic filename construction from validated analysis output."""

from __future__ import annotations

from pathlib import Path

from app.taxonomy import DOC_TYPE_LABELS
from app.vault.fsops import sanitize_component

MAX_STEM = 110


def propose_stem(analysis: dict, original_filename: str, upload_date: str) -> str:
    """Build a readable, safe filename stem. Never uses raw model text directly."""

    document_date = (analysis.get("document_date") or upload_date or "")[:10]
    label = DOC_TYPE_LABELS.get(analysis.get("doc_type", "other"), "Document")
    metadata = analysis.get("metadata") or {}

    issuer = sanitize_component(metadata.get("issuer", ""), fallback="", max_len=60)
    subject = sanitize_component(metadata.get("subject", ""), fallback="", max_len=60)
    title = sanitize_component(analysis.get("title", ""), fallback="", max_len=70)

    parts: list[str] = []
    seen: set[str] = set()
    for part in (document_date, label, issuer or subject, title):
        if not part:
            continue
        key = part.lower()
        if key in seen:
            continue
        # Avoid "Certificate - Python Certificate" style repeats.
        if any(key in existing.lower() for existing in seen):
            continue
        seen.add(key)
        parts.append(part)

    if not parts:
        parts = [sanitize_component(Path(original_filename).stem, fallback="Document")]

    stem = " - ".join(parts)
    if len(stem) > MAX_STEM:
        stem = stem[:MAX_STEM].rstrip(" .-")
        # Do not leave a dangling separator after truncation.
        if " - " in stem and stem.rsplit(" - ", 1)[-1].strip() == "":
            stem = stem.rsplit(" - ", 1)[0]
    return sanitize_component(stem, fallback="Document", max_len=MAX_STEM)
