"""Cheap deterministic hints extracted before the LLM runs.

These ground the model (and are useful for search filters on their own).
"""

from __future__ import annotations

import re

from app.ai.schemas import parse_date

EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]{2,}\b")
URL = re.compile(r"https?://[^\s)>\]]+")
DATE = re.compile(
    r"\b(?:\d{1,2}[/.-]\d{1,2}[/.-]\d{4}"
    r"|\d{4}-\d{1,2}-\d{1,2}"
    r"|\d{1,2}\s+[A-Za-z]{3,9},?\s+\d{4}"
    r"|[A-Za-z]{3,9}\.?\s+\d{1,2},?\s+\d{4})\b"
)
YEAR = re.compile(r"\b(19[89]\d|20[0-5]\d)\b")
MONEY = re.compile(r"(?:Rs\.?|INR|₹|\$|USD)\s?[\d,]+(?:\.\d{2})?")


def extract_hints(text: str, filename: str = "") -> dict[str, object]:
    sample = text[:20000]

    dates: list[str] = []
    for match in DATE.finditer(sample):
        iso = parse_date(match.group(0))
        if iso and iso not in dates:
            dates.append(iso)
        if len(dates) >= 8:
            break

    emails = sorted(set(EMAIL.findall(sample)))[:5]
    urls = sorted(set(URL.findall(sample)))[:5]
    years = sorted({int(y) for y in YEAR.findall(sample)})
    amounts = sorted(set(MONEY.findall(sample)))[:5]

    names = []
    for line in sample.splitlines()[:40]:
        clean = line.strip()
        if 2 <= len(clean) <= 60 and clean.lower().startswith(
            ("name", "student", "candidate", "employee", "issued to")
        ):
            names.append(clean)

    return {
        "filename": filename,
        "dates": dates,
        "emails": emails,
        "urls": urls,
        "years": years,
        "amounts": amounts,
        "identity_lines": names[:5],
    }


def render_hints(hints: dict[str, object]) -> str:
    parts = []
    for key, label in (
        ("dates", "dates seen"),
        ("years", "years seen"),
        ("emails", "emails"),
        ("amounts", "amounts"),
        ("identity_lines", "name lines"),
    ):
        value = hints.get(key)
        if value:
            parts.append(f"- {label}: {', '.join(str(v) for v in value)}")
    return "\n".join(parts) if parts else "- (no obvious structured facts)"
