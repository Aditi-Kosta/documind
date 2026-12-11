"""Page-aware chunking.

Chunks never cross a page boundary, which keeps citation page numbers exact.
Source files use ``chunk_code`` instead: layout is preserved and line numbers
are tracked for citations.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.core.util import approx_tokens
from app.ingest.extractors.base import Page

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
PARAGRAPH_SPLIT = re.compile(r"\n\s*\n|\n(?=[0-9]+\.\s)")
MIN_CHUNK_CHARS = 20


@dataclass
class Chunk:
    chunk_index: int
    page_no: int | None
    text: str
    token_count: int
    # First source line, set for code files so citations can say "line N".
    line_start: int | None = None


def _split_long(text: str, target_chars: int) -> list[str]:
    pieces: list[str] = []
    remaining = text.strip()
    while len(remaining) > target_chars:
        cut = remaining.rfind(" ", 0, target_chars)
        if cut < target_chars // 2:
            cut = target_chars
        pieces.append(remaining[:cut].strip())
        remaining = remaining[cut:].strip()
    if remaining:
        pieces.append(remaining)
    return pieces


def _units(text: str, target_chars: int) -> list[str]:
    units: list[str] = []
    for paragraph in PARAGRAPH_SPLIT.split(text):
        paragraph = " ".join(paragraph.split())
        if not paragraph:
            continue
        if len(paragraph) <= target_chars:
            units.append(paragraph)
            continue
        for sentence in SENTENCE_SPLIT.split(paragraph):
            sentence = sentence.strip()
            if not sentence:
                continue
            if len(sentence) <= target_chars:
                units.append(sentence)
            else:
                units.extend(_split_long(sentence, target_chars))
    return units


def _tail(text: str, overlap_chars: int) -> str:
    if overlap_chars <= 0 or len(text) <= overlap_chars:
        return ""
    tail = text[-overlap_chars:]
    # Start at a sentence boundary when one is available.
    match = re.search(r"(?<=[.!?])\s", tail)
    if match:
        tail = tail[match.end() :]
    else:
        space = tail.find(" ")
        if space > 0:
            tail = tail[space + 1 :]
    return tail.strip()


def chunk_pages(
    pages: list[Page],
    *,
    chunk_tokens: int = 800,
    overlap_tokens: int = 120,
    max_chunks: int = 4000,
) -> list[Chunk]:
    target_chars = max(400, chunk_tokens * 4)
    overlap_chars = max(0, min(overlap_tokens * 4, target_chars // 2))
    chunks: list[Chunk] = []
    seen: set[str] = set()

    for page in pages:
        text = (page.text or "").strip()
        if not text:
            continue

        current = ""
        for unit in _units(text, target_chars):
            if not current:
                current = unit
            elif len(current) + 1 + len(unit) <= target_chars:
                current = f"{current}\n{unit}"
            else:
                body = current.strip()
                if len(body) >= MIN_CHUNK_CHARS and body not in seen:
                    seen.add(body)
                    chunks.append(
                        Chunk(
                            chunk_index=len(chunks),
                            page_no=page.page_no,
                            text=body,
                            token_count=approx_tokens(body),
                        )
                    )
                    if len(chunks) >= max_chunks:
                        return chunks
                current = _tail(body, overlap_chars)
                if current:
                    # Keep the invariant that no chunk exceeds the target size.
                    budget = target_chars - len(unit) - 1
                    if budget <= 0:
                        current = ""
                    elif len(current) > budget:
                        current = current[-budget:]
                current = f"{current}\n{unit}".strip() if current else unit

        body = current.strip()
        if len(body) >= MIN_CHUNK_CHARS and body not in seen:
            seen.add(body)
            chunks.append(
                Chunk(
                    chunk_index=len(chunks),
                    page_no=page.page_no,
                    text=body,
                    token_count=approx_tokens(body),
                )
            )
            if len(chunks) >= max_chunks:
                return chunks

    return chunks


# -- source code ----------------------------------------------------------
# Prose chunking collapses whitespace and splits on sentences, which destroys
# indentation and merges unrelated lines. Code keeps every line verbatim and is
# grouped at blank-line boundaries (usually function/class boundaries) with a
# line budget. Runs of blank lines between groups collapse to one.


def _code_blocks(text: str) -> list[list[tuple[int, str]]]:
    blocks: list[list[tuple[int, str]]] = []
    current: list[tuple[int, str]] = []
    for number, line in enumerate(text.split("\n"), start=1):
        if line.strip():
            current.append((number, line))
        elif current:
            blocks.append(current)
            current = []
    if current:
        blocks.append(current)
    return blocks


def _split_long_block(
    block: list[tuple[int, str]], target_chars: int
) -> list[list[tuple[int, str]]]:
    pieces: list[list[tuple[int, str]]] = []
    current: list[tuple[int, str]] = []
    size = 0
    for number, line in block:
        width = len(line) + 1
        if current and size + width > target_chars:
            pieces.append(current)
            current = []
            size = 0
        current.append((number, line))
        size += width
    if current:
        pieces.append(current)
    return pieces


def chunk_code(
    text: str,
    *,
    chunk_tokens: int = 800,
    overlap_tokens: int = 120,
    max_chunks: int = 4000,
) -> list[Chunk]:
    target_chars = max(400, chunk_tokens * 4)
    overlap_lines = max(1, min(overlap_tokens // 25, 20))
    chunks: list[Chunk] = []
    seen: set[str] = set()
    buffer: list[tuple[int, str]] = []
    buffer_chars = 0

    def flush() -> bool:
        nonlocal buffer, buffer_chars
        body = "\n".join(line for _, line in buffer).rstrip()
        if body.strip() and body not in seen:
            seen.add(body)
            chunks.append(
                Chunk(
                    chunk_index=len(chunks),
                    page_no=None,
                    text=body,
                    token_count=approx_tokens(body),
                    line_start=buffer[0][0],
                )
            )
            if len(chunks) >= max_chunks:
                buffer = []
                buffer_chars = 0
                return False
        buffer = []
        buffer_chars = 0
        return True

    for block in _code_blocks(text.replace("\r\n", "\n").replace("\r", "\n")):
        block_chars = sum(len(line) + 1 for _, line in block)
        pieces = (
            _split_long_block(block, target_chars)
            if block_chars > target_chars
            else [block]
        )
        for index, piece in enumerate(pieces):
            piece_chars = sum(len(line) + 1 for _, line in piece)
            if buffer and buffer_chars + piece_chars > target_chars:
                tail = buffer[-overlap_lines:] if len(buffer) > 1 else []
                if not flush():
                    return chunks
                buffer = tail
                buffer_chars = sum(len(line) + 1 for _, line in buffer)
            if index == 0 and buffer:
                # Keep one blank line between top-level groups.
                buffer.append((0, ""))
                buffer_chars += 1
            buffer.extend(piece)
            buffer_chars += piece_chars

    flush()
    return chunks
