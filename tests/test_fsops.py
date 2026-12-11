from __future__ import annotations

from pathlib import Path

import pytest

from app.vault import fsops


def test_sanitize_removes_windows_illegal_characters():
    assert fsops.sanitize_component('a<b>c:d"e/f\\g|h?i*j') == "a b c d e f g h i j"


def test_sanitize_blocks_reserved_names():
    assert fsops.sanitize_component("CON").startswith("_")
    # Reserved names are reserved case-insensitively on Windows.
    assert fsops.sanitize_component("nul").startswith("_")
    assert fsops.sanitize_component("LPT1").startswith("_")


def test_sanitize_strips_trailing_dots_and_spaces():
    assert fsops.sanitize_component("report...   ") == "report"
    assert fsops.sanitize_component("   ") == "document"


def test_sanitize_truncates_to_budget():
    long_name = "word " * 100
    result = fsops.sanitize_component(long_name, max_len=50)
    assert len(result) <= 50
    assert not result.endswith(" ")


def test_unique_destination_never_overwrites(tmp_path: Path):
    first = fsops.unique_destination(tmp_path, "report", ".pdf")
    first.write_text("one", encoding="utf-8")

    second = fsops.unique_destination(tmp_path, "report", ".pdf")
    assert second != first
    assert second.name == "report - 2.pdf"

    second.write_text("two", encoding="utf-8")
    third = fsops.unique_destination(tmp_path, "report", ".pdf")
    assert third.name == "report - 3.pdf"


def test_ensure_within_rejects_escape(tmp_path: Path):
    root = tmp_path / "vault"
    root.mkdir()
    with pytest.raises(fsops.UnsafePathError):
        fsops.ensure_within(root, tmp_path / "outside.txt")
    inside = root / "nested" / "file.txt"
    assert fsops.ensure_within(root, inside) == inside.resolve()


def test_move_into_does_not_clobber(tmp_path: Path):
    source_dir = tmp_path / "in"
    source_dir.mkdir()
    target_dir = tmp_path / "out"
    target_dir.mkdir()

    (target_dir / "notes.txt").write_text("existing", encoding="utf-8")
    source = source_dir / "notes.txt"
    source.write_text("new", encoding="utf-8")

    destination = fsops.move_into(target_dir, source, "notes", ".txt")
    assert destination.name == "notes - 2.txt"
    assert destination.read_text(encoding="utf-8") == "new"
    assert (target_dir / "notes.txt").read_text(encoding="utf-8") == "existing"
    assert not source.exists()


def test_move_is_checksum_verified(tmp_path: Path):
    source = tmp_path / "a.txt"
    source.write_bytes(b"hello world")
    digest = fsops.sha256_file(source)
    destination = tmp_path / "b.txt"
    fsops.move_file(source, destination)
    assert fsops.sha256_file(destination) == digest
    assert not source.exists()
