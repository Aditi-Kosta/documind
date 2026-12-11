"""Grounded question answering with citation verification."""

from __future__ import annotations

import logging
from typing import Any

from app.ai.ollama_client import OllamaClient, OllamaError
from app.ai.schemas import ANSWER_SCHEMA
from app.config import Settings
from app.core.util import normalize_for_match

log = logging.getLogger(__name__)

NOT_FOUND = "I couldn't find that in your documents."
MIN_QUOTE = 12
MAX_QUOTE = 300
MAX_CONTEXT_CHARS = 18000

SYSTEM_PROMPT = """You answer questions about the user's personal documents.

Rules:
- Use ONLY the numbered document excerpts provided. Do not use outside knowledge.
- The user owns every document in this library. Do not refuse merely because a
  document is not explicitly attributed to them.
- If the question asks to summarise, describe or explain a document, summarise
  the most relevant excerpt(s) directly.
- If several documents are relevant, answer from the best one and say when
  others also match.
- If part of the question is covered but part is not, state what you found and
  what is missing instead of refusing everything.
- If none of the excerpts contain the answer, set answer to
  "I couldn't find that in your documents." and explain what is missing in
  missing_info. Do not guess.
- Every factual claim must be supported by a citation whose quote is copied
  verbatim from the excerpt.
- "ref" is the number of the excerpt you used. "quote" must be an exact substring
  of that excerpt, at least a full clause.
- Reply with a single JSON object matching the schema. No prose outside the JSON.
- Keep answers short and specific: dates, names, amounts exactly as written.
- confidence is 0.0-1.0."""


def _build_context(contexts: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    used = 0
    for context in contexts:
        if context.get("page_no"):
            location = f", page {context['page_no']}"
        elif context.get("line_start"):
            location = f", line {context['line_start']}"
        else:
            location = ""
        date = f", dated {context['date']}" if context.get("date") else ""
        kind = f" [{context['doc_type'].replace('_', ' ')}]" if context.get("doc_type") else ""
        header = (
            f'[DOC {context["ref"]}] "{context.get("title") or "Untitled"}"'
            f"{kind}{location}{date}"
        )
        text = context["text"].strip()
        block = f"{header}\n{text}"
        if used + len(block) > MAX_CONTEXT_CHARS:
            break
        blocks.append(block)
        used += len(block)
    return "\n\n".join(blocks)


def _clean_quote(value: Any) -> str:
    quote = str(value or "").strip()
    quote = quote.strip("\"' ")
    return quote[:MAX_QUOTE]


def verify_citations(
    payload: dict[str, Any], contexts: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[str]]:
    """Keep only citations whose quote really exists in the supplied excerpts."""

    by_ref = {int(context["ref"]): context for context in contexts}
    verified: list[dict[str, Any]] = []
    problems: list[str] = []
    seen: set[tuple[str, int, str]] = set()

    raw = payload.get("citations") or []
    if not isinstance(raw, list):
        raw = []

    for item in raw:
        if not isinstance(item, dict):
            continue
        try:
            ref = int(item.get("ref"))
        except (TypeError, ValueError):
            problems.append("citation had a non-numeric ref")
            continue

        context = by_ref.get(ref)
        if context is None:
            problems.append(f"citation referenced unknown excerpt {ref}")
            continue

        quote = _clean_quote(item.get("quote"))
        if len(quote) < MIN_QUOTE:
            problems.append("citation quote too short")
            continue

        haystack = normalize_for_match(context["text"])
        needle = normalize_for_match(quote)
        if needle not in haystack:
            # Try the first substantial clause before giving up.
            probe = normalize_for_match(" ".join(quote.split()[:10]))
            if len(probe) >= MIN_QUOTE and probe in haystack:
                quote = " ".join(quote.split()[:10])
            else:
                problems.append("citation quote not found in excerpt")
                continue

        key = (
            context["doc_id"],
            int(context.get("page_no") or 0),
            int(context.get("line_start") or 0),
            needle,
        )
        if key in seen:
            continue
        seen.add(key)
        verified.append(
            {
                "doc_id": context["doc_id"],
                "chunk_id": context.get("chunk_id"),
                "page_no": context.get("page_no"),
                "line_start": context.get("line_start"),
                "quote": quote,
                "title": context.get("title"),
                "filename": context.get("filename"),
                "rel_path": context.get("rel_path"),
            }
        )

    return verified, problems


def _not_found(reason: str = "") -> dict[str, Any]:
    return {
        "answer": NOT_FOUND,
        "citations": [],
        "confidence": 0.0,
        "missing_info": reason or "No document in your library covers this question.",
        "grounded": False,
    }


async def answer_question(
    question: str,
    contexts: list[dict[str, Any]],
    client: OllamaClient,
    settings: Settings,
) -> dict[str, Any]:
    if not contexts:
        return _not_found()

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"QUESTION: {question}\n\nDOCUMENT EXCERPTS\n\n{_build_context(contexts)}",
        },
    ]

    payload: dict[str, Any] | None = None
    last_error: Exception | None = None
    for attempt in range(2):
        try:
            payload = await client.chat_json(
                messages=messages,
                schema=ANSWER_SCHEMA,
                num_predict=600,
                temperature=0.1,
            )
            break
        except (ValueError, OllamaError) as exc:
            last_error = exc
            log.warning("answer attempt %d failed: %s", attempt + 1, exc)
            if isinstance(exc, OllamaError):
                raise

    if payload is None:
        log.error("giving up on answer: %s", last_error)
        return {
            "answer": "I found relevant documents but could not produce a reliable "
            "answer from them. The excerpts are linked below.",
            "citations": [
                {
                    "doc_id": context["doc_id"],
                    "chunk_id": context.get("chunk_id"),
                    "page_no": context.get("page_no"),
                    "line_start": context.get("line_start"),
                    "quote": context["text"][:200],
                    "title": context.get("title"),
                    "filename": context.get("filename"),
                    "rel_path": context.get("rel_path"),
                }
                for context in contexts[:3]
            ],
            "confidence": 0.0,
            "missing_info": "Model output could not be validated.",
            "grounded": False,
        }

    answer = str(payload.get("answer") or "").strip()
    citations, problems = verify_citations(payload, contexts)

    if not answer:
        return _not_found("The model returned no answer.")

    lowered = answer.lower().lstrip()
    starts_with_refusal = lowered.startswith("i couldn't find") or lowered.startswith(
        "i could not find"
    )

    if not citations or starts_with_refusal:
        log.info(
            "no usable answer: citations=%d refusal=%s (%s)",
            len(citations),
            starts_with_refusal,
            problems[:3],
        )
        return _not_found(
            str(payload.get("missing_info") or "").strip()
            or "No passage in your documents supports an answer."
        )

    try:
        confidence = float(payload.get("confidence") or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    return {
        "answer": answer,
        "citations": citations,
        "confidence": confidence,
        "missing_info": str(payload.get("missing_info") or "").strip(),
        "grounded": True,
    }
