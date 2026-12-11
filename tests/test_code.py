from __future__ import annotations

import pytest

from app.ai.classify import fallback_analysis
from app.ingest.chunker import chunk_code
from app.ingest.detect import UnsupportedDocument, sniff


def test_python_file_is_detected_as_code(tmp_path):
    path = tmp_path / "worker.py"
    path.write_text(
        "import os\n\n\ndef main():\n    return os.getcwd()\n", encoding="utf-8"
    )
    detected = sniff(path)
    assert detected.kind == "code"
    assert detected.note == "Python"
    assert detected.ext == ".py"


def test_dockerfile_without_suffix_is_code(tmp_path):
    path = tmp_path / "Dockerfile"
    path.write_text('FROM python:3.14-slim\nCMD ["python", "run.py"]\n', encoding="utf-8")
    detected = sniff(path)
    assert detected.kind == "code"
    assert detected.note == "Dockerfile"
    assert detected.ext == ""


def test_plain_text_stays_text(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("just some prose", encoding="utf-8")
    assert sniff(path).kind == "text"


def test_binary_file_with_source_extension_is_rejected(tmp_path):
    path = tmp_path / "fake.py"
    path.write_bytes(b"\x00\x01\x02binary")
    with pytest.raises(UnsupportedDocument):
        sniff(path)


def test_code_chunks_keep_layout_and_line_numbers():
    text = "def a():\n    return 1\n\n\ndef b():\n    return 2\n"
    chunks = chunk_code(text, chunk_tokens=100)
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.line_start == 1
    assert "    return 1" in chunk.text
    assert "\n\n" in chunk.text


def test_code_chunks_respect_budget_and_stay_ordered():
    lines = [f"value_{i} = {i}" for i in range(400)]
    chunks = chunk_code("\n".join(lines), chunk_tokens=50, overlap_tokens=10)
    assert len(chunks) > 1
    assert chunks[0].line_start == 1
    starts = [chunk.line_start for chunk in chunks]
    assert starts == sorted(starts)
    for chunk in chunks:
        assert len(chunk.text) < 550


def test_code_fallback_uses_projects_folder():
    analysis = fallback_analysis(
        "worker.py", "import os\n", reason="model offline", kind="code"
    )
    assert analysis["doc_type"] == "code"
    assert (analysis["category"], analysis["subcategory"]) == ("Projects", "Code")
