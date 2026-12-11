from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import pymupdf

from app.ai.answer import verify_citations
from app.api.viewer import (
    _text_lines,
    build_viewer,
    citation_href,
    find_quote_span,
    viewer_href,
)
from app.config import Settings
from app.vault import render


def make_pdf(path: Path, text: str = "") -> Path:
    document = pymupdf.open()
    page = document.new_page()
    if text:
        page.insert_text((72, 72), text, fontsize=12)
    document.save(path)
    document.close()
    return path


def context(ref=1, text="The internship ran from 1 June 2026 to 31 July 2026 at Acme Corp."):
    return {
        "ref": ref,
        "chunk_id": "chunk-1",
        "doc_id": "doc-1",
        "page_no": 2,
        "text": text,
        "title": "Offer Letter",
        "filename": "offer.pdf",
        "rel_path": "vault/Work/Offers/offer.pdf",
    }


def test_citation_keeps_chunk_id_for_viewer():
    payload = {"citations": [{"ref": 1, "quote": "1 June 2026 to 31 July 2026"}]}
    verified, problems = verify_citations(payload, [context()])
    assert problems == []
    assert verified[0]["chunk_id"] == "chunk-1"


def test_quote_span_maps_typography_and_whitespace_back_to_source():
    text = "The certificate was issued on 15 August 2026 to Pulkit\u2019s account."
    span = find_quote_span(text, "issued on 15 August 2026")
    assert span is not None
    start, end = span
    assert text[start:end] == "issued on 15 August 2026"


def test_text_lines_mark_the_quote_and_number_source_lines():
    text = "def retry():\n    return queue.retry()\n\n# RetryQueue lives here"
    lines, highlighted, target = _text_lines(
        text, "queue.retry()", line_start=40, requested_line=41
    )
    assert highlighted is True
    assert target == 41
    assert [(line["number"], line["marked"], line["target"]) for line in lines] == [
        (40, False, False),
        (41, True, True),
        (42, False, False),
        (43, False, False),
    ]
    assert lines[1]["match"] == "queue.retry()"


def test_text_lines_can_jump_by_line_without_a_quote():
    text = "alpha\nbeta\ngamma"
    lines, highlighted, target = _text_lines(
        text, "", line_start=1, requested_line=3
    )
    assert highlighted is False
    assert target == 3
    assert [line["target"] for line in lines] == [False, False, True]


def test_pdf_page_renders_and_caches(tmp_path):
    source = make_pdf(tmp_path / "sample.pdf", "The stipend is 50000 rupees per month.")
    settings = Settings(data_dir=tmp_path / "data", viewer_dpi=72)

    first = render.render_page_png(
        settings, sha256="a" * 64, source=source, page_no=1
    )
    second = render.render_page_png(
        settings, sha256="a" * 64, source=source, page_no=1
    )

    assert first == second
    assert first.exists()
    assert first.read_bytes().startswith(b"\x89PNG")


def test_pdf_highlight_boxes_track_the_quoted_words(tmp_path):
    source = make_pdf(
        tmp_path / "sample.pdf",
        "The internship stipend is 50000 rupees per month.",
    )
    boxes = render.page_highlights(
        Settings(data_dir=tmp_path / "data"),
        source=source,
        page_no=1,
        quote="stipend is 50000 rupees",
    )
    assert boxes
    assert all(0 <= box["x"] <= 100 and 0 <= box["y"] <= 100 for box in boxes)
    assert all(box["w"] > 0 and box["h"] > 0 for box in boxes)


def test_pdf_highlight_spans_wrapped_lines(tmp_path):
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "The quoted clause starts at the end", fontsize=12)
    page.insert_text((72, 90), "of one line and continues here.", fontsize=12)
    source = tmp_path / "wrapped.pdf"
    document.save(source)
    document.close()

    boxes = render.page_highlights(
        Settings(data_dir=tmp_path / "data"),
        source=source,
        page_no=1,
        quote="starts at the end of one line",
    )
    assert len(boxes) >= 2


def test_pdf_without_a_text_layer_has_no_highlights(tmp_path):
    source = make_pdf(tmp_path / "scan.pdf")
    boxes = render.page_highlights(
        Settings(data_dir=tmp_path / "data"),
        source=source,
        page_no=1,
        quote="OCR-only passage",
    )
    assert boxes == []


def test_viewer_href_and_citation_href_carry_source_context():
    href = citation_href(
        {
            "doc_id": "abc",
            "page_no": 3,
            "line_start": 12,
            "chunk_id": "c1",
            "quote": 'A "quoted" passage',
        }
    )
    parsed = urlparse(href)
    assert parsed.path == "/documents/abc"
    query = parse_qs(parsed.query)
    assert query["page"] == ["3"]
    assert query["line"] == ["12"]
    assert query["chunk"] == ["c1"]
    assert query["quote"] == ['A "quoted" passage']
    assert viewer_href("abc") == "/documents/abc"


def test_build_viewer_selects_the_cited_code_chunk(tmp_path):
    source = tmp_path / "retry_queue.py"
    source.write_text("line one\nline two\nRetryQueue()\n", encoding="utf-8")
    document = {
        "id": "doc-code",
        "sha256": "b" * 64,
        "mime": "text/plain",
        "rel_path": "vault/Projects/Code/retry_queue.py",
        "page_count": None,
        "title": "retry_queue.py",
        "original_filename": "retry_queue.py",
    }
    chunks = [
        {
            "id": "chunk-a",
            "chunk_index": 0,
            "page_no": None,
            "line_start": 1,
            "text": "line one\nline two\nRetryQueue()",
        }
    ]
    state = SimpleNamespace(settings=Settings(data_dir=tmp_path / "data"))
    viewer = build_viewer(state, document, chunks, quote="RetryQueue()", line=3)

    assert viewer["kind"] == "text"
    assert viewer["selected"]["id"] == "chunk-a"
    assert viewer["highlighted"] is True
    assert viewer["numbered"] is True
    assert viewer["target_line"] == 3
    assert viewer["lines"][2]["match"] == "RetryQueue()"
