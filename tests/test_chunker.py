from __future__ import annotations

from app.ingest.chunker import chunk_pages
from app.ingest.extractors.base import Page


def test_chunks_never_cross_pages():
    pages = [
        Page(page_no=1, text="Page one sentence. " * 40),
        Page(page_no=2, text="Page two sentence. " * 40),
    ]
    chunks = chunk_pages(pages, chunk_tokens=100, overlap_tokens=20)
    assert chunks
    assert {chunk.page_no for chunk in chunks} == {1, 2}
    for chunk in chunks:
        assert chunk.text.strip()


def test_chunk_indexes_are_sequential():
    chunks = chunk_pages([Page(page_no=1, text="Sentence one. " * 200)], chunk_tokens=80)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))


def test_chunks_stay_near_target_size():
    text = " ".join(f"This is sentence number {i}." for i in range(500))
    chunks = chunk_pages([Page(page_no=None, text=text)], chunk_tokens=100, overlap_tokens=20)
    assert len(chunks) > 1
    for chunk in chunks:
        # 100 tokens ~= 400 chars, allow the final unit to overshoot a little.
        assert len(chunk.text) < 800, len(chunk.text)


def test_long_unbroken_text_is_split():
    text = "x" * 5000
    chunks = chunk_pages([Page(page_no=1, text=text)], chunk_tokens=100)
    assert len(chunks) > 1
    assert all(len(chunk.text) <= 500 for chunk in chunks)


def test_blank_pages_are_skipped():
    chunks = chunk_pages([Page(page_no=1, text="   "), Page(page_no=2, text="")])
    assert chunks == []


def test_overlap_carries_context_forward():
    text = " ".join(f"Sentence {i} has some words in it." for i in range(120))
    chunks = chunk_pages([Page(page_no=1, text=text)], chunk_tokens=60, overlap_tokens=20)
    assert len(chunks) >= 2
    first_tail = chunks[0].text.split()[-4:]
    second_head = chunks[1].text.split()[:8]
    assert any(word in second_head for word in first_tail)
