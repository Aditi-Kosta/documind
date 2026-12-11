"""Document understanding: type, category, metadata, summary.

The LLM proposes; Python validates. If the model is unavailable the pipeline
still produces a usable (flagged) result instead of losing the document.
"""

from __future__ import annotations

import asyncio
import logging
import re
from pathlib import Path
from typing import Any

from app.ai.ollama_client import OllamaClient, OllamaError
from app.ai.schemas import ANALYSIS_SCHEMA, validate_analysis
from app.config import Settings
from app.ingest.hints import extract_hints, render_hints
from app.taxonomy import CATEGORIES, DOC_TYPE_LABELS
from app.vault.fsops import sanitize_component

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You extract structured facts from one document for a private,
local document manager. You are a careful librarian, not a creative writer.

Follow these rules exactly:
- Reply with a single JSON object matching the schema. No prose, no markdown.
- Never invent values. If something is not written in the document, use "".
- document_date is the date printed on the document (completion, issue, signature).
- summary is 1-2 factual sentences about what the document is and what it says.
- title is a short human label, at most 8 words, no file extension.
- key_facts are short verifiable facts copied from the document (max 5).
- confidence is 0.0-1.0 and reflects how certain you are about the extracted fields.
- category and subcategory must come from the allowed lists."""


def _taxonomy_prompt() -> str:
    lines = []
    for root, subs in CATEGORIES.items():
        lines.append(f"- {root}: {', '.join(subs)}")
    return "\n".join(lines)


def _document_dates(text: str) -> str:
    hints = extract_hints(text)
    return render_hints(hints)


def build_messages(
    text: str,
    filename: str,
    settings: Settings,
    *,
    kind: str = "document",
    repair_note: str | None = None,
) -> list[dict[str, Any]]:
    head = text[: settings.analysis_head_chars]
    tail = ""
    if len(text) > settings.analysis_head_chars + settings.analysis_tail_chars:
        tail = text[-settings.analysis_tail_chars :]

    body = head
    if tail:
        body = head + "\n\n[...]\n\n" + tail

    doc_types = ", ".join(DOC_TYPE_LABELS.values())
    kind_note = ""
    if kind == "code":
        kind_note = (
            "\nThis file is source code or configuration. Use doc_type code "
            "(config for settings/build files) and category Projects, "
            "subcategory Code.\n"
        )

    user = f"""FILENAME HINT: {filename}

ALLOWED CATEGORIES (category: subcategories)
{_taxonomy_prompt()}

ALLOWED DOC TYPES: {doc_types}
{kind_note}
DETERMINISTIC HINTS
{_document_dates(text)}

DOCUMENT TEXT
---
{body}
---"""

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
    if repair_note:
        messages.append(
            {
                "role": "user",
                "content": f"Your previous reply was rejected: {repair_note}. "
                "Return only corrected JSON.",
            }
        )
    return messages


def fallback_analysis(
    filename: str,
    text: str,
    *,
    reason: str,
    kind: str = "document",
    ai_model: str | None = None,
) -> dict[str, Any]:
    """Deterministic result used when the LLM cannot be trusted or reached."""

    stem = Path(filename).stem
    title = sanitize_component(stem, fallback="Document", max_len=80)
    summary = re.sub(r"\s+", " ", text).strip()[:300]
    if not summary:
        summary = "No readable text could be extracted from this document."

    doc_type = "other"
    category, subcategory = "Other", "Other"
    if kind == "code":
        doc_type = "code"
        category, subcategory = "Projects", "Code"
        summary = f"Source file {Path(filename).name}. {summary}".strip()[:300]

    return {
        "doc_type": doc_type,
        "category": category,
        "subcategory": subcategory,
        "title": title,
        "summary": summary,
        "document_date": "",
        "metadata": {
            "issuer": "",
            "subject": "",
            "person": "",
            "document_date": "",
            "start_date": "",
            "end_date": "",
            "key_facts": [],
        },
        "confidence": 0.0,
        "warnings": [reason],
        "ai_model": ai_model,
        "used_llm": False,
    }


async def analyse_document(
    client: OllamaClient,
    text: str,
    filename: str,
    settings: Settings,
    *,
    kind: str = "document",
) -> dict[str, Any]:
    if not settings.enable_llm:
        return fallback_analysis(
            filename, text, reason="LLM disabled in settings", kind=kind
        )

    if not text.strip():
        return fallback_analysis(
            filename, "", reason="no extractable text", kind=kind
        )

    repair_note: str | None = None
    for attempt in range(1, settings.ai_max_attempts + 1):
        try:
            payload = await client.chat_json(
                messages=build_messages(
                    text,
                    filename,
                    settings,
                    kind=kind,
                    repair_note=repair_note,
                ),
                schema=ANALYSIS_SCHEMA,
                num_predict=800,
                temperature=0.0,
            )
            analysis = validate_analysis(
                payload,
                fallback_title=sanitize_component(
                    Path(filename).stem, fallback="Document"
                ),
            )
            analysis["ai_model"] = client.llm_model
            analysis["used_llm"] = True
            return analysis
        except (ValueError, KeyError) as exc:
            repair_note = str(exc)[:300]
            log.warning("analysis attempt %d rejected: %s", attempt, exc)
            await asyncio.sleep(0)
        except OllamaError as exc:
            log.warning("analysis failed, using fallback: %s", exc)
            return fallback_analysis(
                filename,
                text,
                reason=f"model unavailable: {exc}",
                kind=kind,
                ai_model=client.llm_model,
            )

    return fallback_analysis(
        filename,
        text,
        reason=f"model output failed validation: {repair_note}",
        kind=kind,
        ai_model=client.llm_model,
    )
