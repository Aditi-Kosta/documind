"""Document lookup intent.

Questions like "find my internship offer letter" are not asking for a fact
inside a document - they are asking which document matches. Answering them with
the language model produced refusals, so they get a deterministic document list
instead. Nothing is invented; the matches come straight from retrieval.
"""

from __future__ import annotations

import re
from typing import Any

LOOKUP_PATTERN = re.compile(
    r"\b("
    r"find|show(?:\s+me)?|list|locate|display|give\s+me|"
    r"where(?:'s|\s+is|\s+are)|do\s+i\s+have|"
    r"which\b[^?]{0,40}\bdo\s+i\s+have|"
    r"any\b[^?]{0,40}\b(?:related|about)|"
    r"how\s+many\b"
    r")\b",
    re.IGNORECASE,
)


def is_lookup_question(question: str) -> bool:
    return bool(LOOKUP_PATTERN.search(question or ""))


def _excerpt(text: str, limit: int = 220) -> str:
    text = re.sub(r"\s+", " ", (text or "").strip())
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(". ", 1)[0]
    if len(cut) < 60:
        cut = text[:limit]
    return cut.rstrip(" ,;") + "…"


def build_lookup_result(
    contexts: list[dict[str, Any]],
    *,
    doc_type: str | None = None,
    max_docs: int = 5,
) -> dict[str, Any]:
    """Turn retrieved chunks into a de-duplicated list of matching documents."""

    pool = contexts
    narrowed = False
    if doc_type:
        typed = [context for context in contexts if context.get("doc_type") == doc_type]
        if typed:
            pool = typed
            narrowed = True

    citations: list[dict[str, Any]] = []
    titles: list[str] = []
    seen: set[str] = set()

    for context in pool:
        doc_id = context["doc_id"]
        if doc_id in seen:
            continue
        seen.add(doc_id)
        title = context.get("title") or context.get("filename") or "Untitled"
        titles.append(title)
        citations.append(
            {
                "doc_id": doc_id,
                "chunk_id": context.get("chunk_id"),
                "page_no": context.get("page_no"),
                "line_start": context.get("line_start"),
                "quote": _excerpt(context.get("text") or ""),
                "title": context.get("title"),
                "filename": context.get("filename"),
                "rel_path": context.get("rel_path"),
            }
        )
        if len(citations) >= max_docs:
            break

    if not citations:
        return {
            "answer": "I couldn't find that in your documents.",
            "citations": [],
            "confidence": 0.0,
            "missing_info": "Nothing in your library matched that description.",
            "grounded": False,
            "lookup": True,
        }

    if len(citations) == 1:
        answer = f"Closest matching document: {titles[0]}."
    else:
        joined = ", ".join(titles[:-1])
        answer = f"Closest matching documents ({len(citations)}): {joined} and {titles[-1]}."

    missing = ""
    if doc_type and not narrowed:
        friendly = doc_type.replace("_", " ")
        missing = (
            f"No {friendly} document matched that description, so these are the "
            "closest results from your whole library."
        )

    return {
        "answer": answer,
        "citations": citations,
        "confidence": 1.0,
        "missing_info": missing,
        "grounded": True,
        "lookup": True,
    }
