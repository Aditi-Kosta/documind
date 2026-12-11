"""Generate a small sample corpus so the pipeline can be tried immediately.

Usage:  .venv\\Scripts\\python.exe scripts\\make_samples.py
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pymupdf  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

SAMPLES = ROOT / "samples"


def write_pdf(path: Path, title: str, body: str) -> None:
    document = pymupdf.open()
    page = document.new_page(width=595, height=842)
    page.insert_text((56, 64), title, fontsize=16, fontname="hebo")
    page.insert_textbox(
        pymupdf.Rect(56, 90, 540, 790),
        body,
        fontsize=11,
        fontname="helv",
        lineheight=1.5,
    )
    document.save(path)
    document.close()


def certificate() -> None:
    write_pdf(
        SAMPLES / "python_certificate.pdf",
        "Certificate of Completion",
        """This is to certify that

Pulkit Sharma

has successfully completed the

Python Programming

course conducted by ABC Institute of Technology.

Completed on: 15 August 2026
Certificate ID: ABC-PY-2026-0417
Instructor: Dr. R. Mehta
Duration: 8 weeks, 40 hours

Verify this certificate at https://abc-institute.example/verify
""",
    )


def offer_letter() -> None:
    write_pdf(
        SAMPLES / "internship_offer.pdf",
        "ACME Corporation - Offer of Internship",
        """Date: 20 May 2026

To: Pulkit Sharma
Email: pulkit.sharma@example.com

Dear Pulkit,

We are pleased to offer you a position as a Software Engineering Intern
with the Platform Engineering team at ACME Corporation, Pune.

Position: Software Engineering Intern
Start date: 1 June 2026
End date: 31 July 2026
Duration: 2 months
Stipend: INR 25,000 per month
Reporting to: Ms. Anita Desai, Engineering Manager

Your work will focus on internal developer tooling and the payments
platform. Please confirm your acceptance by 28 May 2026.

Sincerely,
Rahul Verma
Head of Talent, ACME Corporation
""",
    )


def research_paper() -> None:
    document = pymupdf.open()
    first = document.new_page(width=595, height=842)
    first.insert_text((56, 64), "Retrieval-Augmented Generation for Personal Document Archives", fontsize=14, fontname="hebo")
    first.insert_textbox(
        pymupdf.Rect(56, 92, 540, 790),
        """Abstract

Personal document collections contain certificates, contracts and notes whose
value is often lost because they cannot be searched semantically. We study a
fully local retrieval pipeline that combines BM25 with dense embeddings and a
4-billion-parameter language model. On a corpus of 1,200 household documents
the hybrid retriever improves recall at five from 0.61 to 0.78 compared with
BM25 alone. Citation verification removes 94 percent of unsupported claims.

1. Introduction

Cloud assistants require uploading private documents to third parties. For
certificates, identity papers and employment contracts this is undesirable.
We instead evaluate a pipeline that runs entirely on a consumer laptop with a
6 GB GPU.

2. Method

Documents are chunked per page, embedded with a small sentence encoder, and
indexed in SQLite. Queries are answered by a quantised 4B model constrained to
return JSON with verbatim quotes. A validator rejects any quote that does not
appear in the retrieved context.
""",
        fontsize=10.5,
        lineheight=1.45,
    )
    second = document.new_page(width=595, height=842)
    second.insert_textbox(
        pymupdf.Rect(56, 64, 540, 790),
        """3. Results

Latency averaged 11 seconds per answer on a 6 GB laptop GPU, with retrieval
taking under 50 milliseconds. Users preferred grounded answers with page-level
links over free-form summaries.

4. Limitations

Small models occasionally omit dates that are present in the source. Strict
citation checking converts these into explicit refusals rather than errors,
which we consider the safer failure mode.

5. Conclusion

Local-first document assistants are practical on consumer hardware when the
language model is restricted to interpretation and all filesystem operations
remain deterministic.
""",
        fontsize=10.5,
        lineheight=1.45,
    )
    document.save(SAMPLES / "rag_research_paper.pdf")
    document.close()


def scanned_receipt() -> None:
    """An image-only PDF, so the OCR path has something to chew on."""

    image = Image.new("RGB", (1240, 1754), "white")
    draw = ImageDraw.Draw(image)
    lines = [
        "CITY BOOKSTORE",
        "Invoice No: INV-2026-1187",
        "Date: 3 September 2026",
        "",
        "Operating Systems: Design and Implementation    INR 1450",
        "Computer Networks, 5th Edition                  INR 1890",
        "",
        "Subtotal                                        INR 3340",
        "GST (18%)                                        INR 601",
        "Total                                           INR 3941",
        "",
        "Paid by card ending 4412",
        "Thank you for shopping with us",
    ]
    y = 200
    for index, line in enumerate(lines):
        size = 34 if index < 3 else 28
        draw.text((120, y), line, fill="black")
        y += 58 if line else 34

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    png = buffer.getvalue()

    document = pymupdf.open()
    page = document.new_page(width=595, height=842)
    page.insert_image(pymupdf.Rect(30, 30, 565, 812), stream=png)
    document.save(SAMPLES / "bookstore_invoice_scan.pdf")
    document.close()


def assignment_docx() -> None:
    from docx import Document

    document = Document()
    document.add_heading("CS-402 Operating Systems - Assignment 3", level=1)
    document.add_paragraph("Student: Pulkit Sharma")
    document.add_paragraph("Submitted: 12 April 2026")
    document.add_paragraph(
        "Question 1. Explain how a copy-on-write fork reduces the cost of process "
        "creation. Describe the page-table changes that occur on the first write."
    )
    document.add_paragraph(
        "Answer. A copy-on-write fork marks every writable page as read-only in both "
        "address spaces and increments a per-page reference count. A write fault then "
        "allocates a private copy for the faulting process before the write proceeds."
    )
    document.add_paragraph(
        "Question 2. Compare the average waiting time of first-come-first-served and "
        "shortest-remaining-time scheduling for the workload given in the lab sheet."
    )
    document.save(SAMPLES / "os_assignment_3.docx")


def notes() -> None:
    (SAMPLES / "dbms_revision_notes.md").write_text(
        """# DBMS Revision Notes

## Normalisation
- 1NF: atomic attributes only.
- 2NF: no partial dependency on part of a composite key.
- 3NF: no transitive dependency on a non-key attribute.
- BCNF: every determinant is a candidate key.

## Indexing
B+ trees keep all values in leaves and link leaves for range scans.
A covering index answers a query without touching the table.

## Transactions
ACID properties. Isolation levels trade consistency for concurrency.
Write-ahead logging guarantees durability before pages are flushed.

Exam reminder: 28 November 2026, Hall B.
""",
        encoding="utf-8",
    )


def retry_queue_code() -> None:
    """A small source file so the line-aware path has a sample."""

    (SAMPLES / "retry_queue.py").write_text(
        '''"""Bounded retry queue used by the sample ingestion worker."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field


@dataclass
class Task:
    name: str
    attempts: int = 0
    max_attempts: int = 3
    not_before: float = 0.0
    payload: dict = field(default_factory=dict)


class RetryQueue:
    def __init__(self, capacity: int = 128, backoff: float = 2.0) -> None:
        self.capacity = capacity
        self.backoff = backoff
        self._items: deque[Task] = deque()

    def push(self, task: Task) -> None:
        if len(self._items) >= self.capacity:
            raise RuntimeError("retry queue is full")
        self._items.append(task)

    def pop_ready(self, now: float | None = None) -> Task | None:
        now = time.time() if now is None else now
        for task in list(self._items):
            if task.not_before <= now:
                self._items.remove(task)
                return task
        return None

    def fail(self, task: Task) -> bool:
        """Return True if the task will be retried, False if it is exhausted."""

        task.attempts += 1
        if task.attempts >= task.max_attempts:
            return False
        task.not_before = time.time() + self.backoff ** task.attempts
        self.push(task)
        return True
''',
        encoding="utf-8",
    )


def pipeline_config() -> None:
    (SAMPLES / "documind_config.yaml").write_text(
        """# Local pipeline configuration (sample)

llm:
  model: qwen3.5:4b
  num_ctx: 8192
  think: false
  keep_alive: 30m

embeddings:
  model: nomic-embed-text
  dimensions: 768
  num_gpu: 0

retrieval:
  chunk_tokens: 800
  chunk_overlap: 120
  candidate_k: 30
  rrf_k: 60
  vector_relative_floor: 0.88

vault:
  root: data/vault
  staging: data/staging
  trash: data/trash
""",
        encoding="utf-8",
    )


def main() -> int:
    SAMPLES.mkdir(parents=True, exist_ok=True)
    certificate()
    offer_letter()
    research_paper()
    scanned_receipt()
    assignment_docx()
    notes()
    retry_queue_code()
    pipeline_config()
    print(f"wrote sample documents to {SAMPLES}")
    for path in sorted(SAMPLES.iterdir()):
        print(f"  {path.name} ({path.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
