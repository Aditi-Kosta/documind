"""The ingestion pipeline.

Deterministic work (hashing, chunking, moving, indexing) stays in Python.
The model is only asked to interpret content. Every step is resumable: the
document row records how far processing got.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.ai.classify import analyse_document
from app.ai.naming import propose_stem
from app.ai.ollama_client import OllamaClient
from app.config import Settings
from app.core.db import Database
from app.core.repositories import documents, jobs
from app.core.util import json_dumps, now_iso
from app.ingest import detect
from app.ingest.chunker import chunk_code, chunk_pages
from app.ingest.extractors import get_extractor
from app.ingest.extractors.base import ExtractionError
from app.ingest.ocr import OcrEngine
from app.index import lexical
from app.vault import journal, layout
from app.vault.fsops import sanitize_component

log = logging.getLogger(__name__)

MIN_WORTHWHILE_TEXT = 40
LOW_CONFIDENCE = 0.40

# Document types that normally carry a printed date. For everything else a
# missing date is normal and should not send the document to review.
DATE_BEARING = {"certificate", "offer_letter", "invoice", "academic_record", "id_document"}

# Warnings that are informational rather than a reason to distrust the result.
INFORMATIONAL = ("only the first",)


@dataclass
class Deps:
    db: Database
    settings: Settings
    client: OllamaClient
    ocr: OcrEngine


def _fail(db: Database, doc_id: str, message: str) -> None:
    log.error("document %s failed: %s", doc_id, message)
    documents.set_status(db, doc_id, "failed", error=message)


async def _ocr_pages(extraction, deps: Deps) -> tuple[int, list[str]]:
    """OCR every rendered page that still has little usable text."""

    used = 0
    notes: list[str] = []
    for page in extraction.pages:
        if not page.image:
            continue
        if len(page.text.strip()) >= deps.settings.ocr_min_chars_per_page:
            continue
        try:
            text, confidence, method = await deps.ocr.read(
                page.image, deps.client, deps.settings
            )
        except Exception as exc:  # OCR must never abort ingestion
            log.warning("OCR failed on page %s: %s", page.page_no, exc)
            continue

        text = text.strip()
        if len(text) > len(page.text.strip()):
            page.text = text
            used += 1
            if method == "vision":
                notes.append(f"page {page.page_no} transcribed by the vision model")
            elif confidence and confidence < deps.settings.ocr_confidence_floor:
                notes.append(
                    f"page {page.page_no} OCR confidence was low ({confidence:.0f}%)"
                )
    return used, notes


async def process_document(doc_id: str, deps: Deps) -> None:
    db = deps.db
    settings = deps.settings

    document = documents.get_document(db, doc_id)
    if document is None:
        log.warning("document %s no longer exists", doc_id)
        return
    if document["status"] == "ready" and document.get("rel_path"):
        return
    if not document.get("rel_path"):
        _fail(db, doc_id, "document has no stored file path")
        return

    try:
        source = layout.from_rel(settings.data_dir, document["rel_path"])
    except Exception as exc:
        _fail(db, doc_id, f"saved path is invalid: {exc}")
        return

    if not source.exists():
        _fail(db, doc_id, "the uploaded file is missing")
        return

    try:
        # 1. identify -------------------------------------------------------
        documents.set_status(db, doc_id, "extracting")
        detected = detect.sniff(source)
        documents.update_document(db, doc_id, mime=detected.mime)

        # 2. read -----------------------------------------------------------
        extractor = get_extractor(detected.kind)
        extraction = await asyncio.to_thread(extractor.extract, source, settings)
        warnings: list[str] = list(extraction.warnings)

        ocr_pages, ocr_notes = await _ocr_pages(extraction, deps)
        warnings.extend(ocr_notes)

        text = extraction.text
        if detected.kind != "code" and len(text.strip()) < MIN_WORTHWHILE_TEXT:
            warnings.append("almost no readable text was extracted")

        # 3. chunk ----------------------------------------------------------
        documents.set_status(db, doc_id, "analysing")
        if detected.kind == "code":
            chunks = chunk_code(
                text,
                chunk_tokens=settings.chunk_tokens,
                overlap_tokens=settings.chunk_overlap,
            )
        else:
            chunks = chunk_pages(
                extraction.pages,
                chunk_tokens=settings.chunk_tokens,
                overlap_tokens=settings.chunk_overlap,
            )

        # 4. understand -----------------------------------------------------
        analysis = await analyse_document(
            deps.client,
            text,
            document["original_filename"],
            settings,
            kind=detected.kind,
        )
        warnings.extend(analysis.get("warnings") or [])

        # 5. file safely ----------------------------------------------------
        documents.set_status(db, doc_id, "filing")
        if detected.kind == "code":
            # Source files are filed under their original name: imports and
            # build scripts depend on it, and a date prefix adds nothing.
            stem = sanitize_component(
                Path(document["original_filename"]).stem,
                fallback="source",
                max_len=110,
            )
        else:
            stem = propose_stem(
                analysis, document["original_filename"], document["uploaded_at"]
            )

        already_filed = False
        try:
            already_filed = settings.vault_path.resolve() in source.resolve().parents
        except OSError:
            already_filed = False

        if not already_filed:
            journal.move_to_vault(
                db,
                document_id=doc_id,
                data_dir=settings.data_dir,
                src=source,
                vault=settings.vault_path,
                root=analysis["category"],
                sub=analysis["subcategory"],
                stem=stem,
                ext=detected.ext,
            )

        # 6. persist analysis ----------------------------------------------
        documents.set_analysis(db, doc_id, analysis)
        documents.update_document(
            db,
            doc_id,
            page_count=extraction.metadata.get("page_count"),
            ocr_used=1 if ocr_pages else 0,
        )

        # 7. index ----------------------------------------------------------
        documents.clear_chunks(db, doc_id)
        records = documents.add_chunks(
            db,
            doc_id,
            [
                {
                    "chunk_index": chunk.chunk_index,
                    "page_no": chunk.page_no,
                    "line_start": chunk.line_start,
                    "text": chunk.text,
                    "token_count": chunk.token_count,
                }
                for chunk in chunks
            ],
        )
        refreshed = documents.get_document(db, doc_id) or document
        refreshed = {**refreshed, "title": analysis["title"], "category": analysis["category"]}
        lexical.index_chunks(db, refreshed, records)
        db.set_meta("vectors_version", now_iso())

        # 8. decide whether a human should look at it -----------------------
        reasons: list[str] = []
        if not analysis.get("used_llm"):
            reasons.append((analysis.get("warnings") or ["analysed without the model"])[0])
        if analysis["confidence"] < LOW_CONFIDENCE:
            reasons.append(f"low confidence ({analysis['confidence']:.2f})")
        if not chunks:
            reasons.append("no indexable text, so search will not find this document")
        if len(text.strip()) < MIN_WORTHWHILE_TEXT and not ocr_pages and detected.kind != "code":
            reasons.append("no readable text could be extracted")
        for warning in warnings:
            if not warning or warning in reasons:
                continue
            if warning.startswith(INFORMATIONAL):
                continue
            if warning == "no document date found" and analysis["doc_type"] not in DATE_BEARING:
                continue
            reasons.append(warning)
            if len(reasons) >= 4:
                break

        if chunks:
            jobs.enqueue(db, "embed", doc_id)

        status = "needs_review" if reasons else "ready"
        documents.set_status(
            db,
            doc_id,
            status,
            review_reason="; ".join(reasons) if reasons else None,
            needs_review=bool(reasons),
            error=None,
        )
        log.info(
            "processed %s -> %s (%d chunks, used_llm=%s)",
            doc_id,
            status,
            len(chunks),
            analysis.get("used_llm"),
        )
    except (ExtractionError, detect.UnsupportedDocument) as exc:
        _fail(db, doc_id, str(exc))
    except Exception as exc:  # pragma: no cover - unexpected
        log.exception("unexpected failure processing %s", doc_id)
        _fail(db, doc_id, f"unexpected error: {exc}")


def reindex_documents(db: Database, *, limit: int = 10000) -> dict[str, int]:
    """Rebuild the lexical index from stored chunks."""

    documents_list = documents.list_documents(db, limit=limit)
    indexed = 0
    chunks_indexed = 0
    for document in documents_list:
        chunks = documents.chunks_for_document(db, document["id"])
        if not chunks:
            continue
        lexical.index_chunks(db, document, chunks)
        indexed += 1
        chunks_indexed += len(chunks)
    db.set_meta("vectors_version", json_dumps({"reindexed": indexed}))
    return {"documents": indexed, "chunks": chunks_indexed}
