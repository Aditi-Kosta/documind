"""Content sniffing.

Binary types are decided by the first bytes, never by the extension. For text
the bytes only prove that the file is text; a source-code extension then selects
the code path (prose suffixes such as .md stay documents).
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path


class UnsupportedDocument(RuntimeError):
    """The file is not something Documind can read."""


@dataclass(frozen=True)
class Detected:
    kind: str  # pdf | docx | pptx | text | code | image
    mime: str
    ext: str
    note: str = ""


IMAGE_SIGNATURES = (
    (b"\xff\xd8\xff", "image/jpeg", ".jpg"),
    (b"\x89PNG\r\n\x1a\n", "image/png", ".png"),
    (b"GIF87a", "image/gif", ".gif"),
    (b"GIF89a", "image/gif", ".gif"),
    (b"BM", "image/bmp", ".bmp"),
    (b"II*\x00", "image/tiff", ".tif"),
    (b"MM\x00*", "image/tiff", ".tif"),
)

TEXT_SUFFIXES = {
    ".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".log", ".yaml",
    ".yml", ".ini", ".cfg", ".xml", ".html", ".htm", ".css", ".rtf",
}

# Source and configuration files are plain text with a known suffix. The
# language name is carried in Detected.note and shown on the document page.
CODE_SUFFIXES: dict[str, str] = {
    ".py": "Python", ".pyw": "Python", ".pyi": "Python",
    ".js": "JavaScript", ".mjs": "JavaScript", ".cjs": "JavaScript",
    ".jsx": "JavaScript", ".ts": "TypeScript", ".tsx": "TypeScript",
    ".java": "Java", ".kt": "Kotlin", ".kts": "Kotlin",
    ".c": "C", ".h": "C", ".cpp": "C++", ".cc": "C++", ".cxx": "C++",
    ".hpp": "C++", ".cs": "C#", ".go": "Go", ".rs": "Rust",
    ".rb": "Ruby", ".php": "PHP", ".swift": "Swift", ".scala": "Scala",
    ".lua": "Lua", ".r": "R", ".m": "Objective-C", ".mm": "Objective-C",
    ".dart": "Dart", ".jl": "Julia", ".clj": "Clojure", ".hs": "Haskell",
    ".erl": "Erlang", ".ex": "Elixir", ".exs": "Elixir", ".sol": "Solidity",
    ".asm": "Assembly", ".v": "Verilog", ".sv": "SystemVerilog",
    ".sh": "Shell", ".bash": "Shell", ".ps1": "PowerShell",
    ".bat": "Batch", ".cmd": "Batch", ".sql": "SQL",
    ".html": "HTML", ".htm": "HTML", ".css": "CSS", ".scss": "SCSS",
    ".sass": "Sass", ".less": "Less", ".vue": "Vue", ".svelte": "Svelte",
    ".json": "JSON", ".yaml": "YAML", ".yml": "YAML", ".toml": "TOML",
    ".ini": "INI", ".cfg": "Config", ".xml": "XML", ".ipynb": "Jupyter",
    ".tf": "Terraform", ".gradle": "Gradle", ".pl": "Perl", ".rkt": "Racket",
}

# Well-known source files that have no suffix.
CODE_NAMES: dict[str, str] = {
    "dockerfile": "Dockerfile",
    "makefile": "Makefile",
    "cmakelists.txt": "CMake",
    "requirements.txt": "Python",
    "procfile": "Procfile",
}

MAX_SNIFF = 16384


def _looks_like_text(sample: bytes) -> bool:
    if b"\x00" in sample:
        return False
    for encoding in ("utf-8", "utf-16"):
        try:
            sample.decode(encoding)
            return True
        except UnicodeDecodeError:
            continue
    return False


def _zip_kind(path: Path) -> Detected:
    try:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
    except zipfile.BadZipFile as exc:
        raise UnsupportedDocument(f"corrupted zip container: {exc}") from exc

    if any(name.startswith("word/") for name in names):
        return Detected("docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document", ".docx")
    if any(name.startswith("ppt/") for name in names):
        return Detected("pptx", "application/vnd.openxmlformats-officedocument.presentationml.presentation", ".pptx")
    raise UnsupportedDocument("zip archive that is not a DOCX or PPTX file")


def sniff(path: Path) -> Detected:
    path = Path(path)
    if not path.exists():
        raise UnsupportedDocument("file does not exist")
    size = path.stat().st_size
    if size == 0:
        raise UnsupportedDocument("file is empty")

    with open(path, "rb") as handle:
        sample = handle.read(MAX_SNIFF)

    if sample.startswith(b"%PDF"):
        return Detected("pdf", "application/pdf", ".pdf")

    if sample.startswith(b"PK\x03\x04"):
        return _zip_kind(path)

    if sample.startswith(b"\xd0\xcf\x11\xe0"):
        raise UnsupportedDocument(
            "legacy Office format (.doc/.xls). Save it as .docx/.pdf first."
        )

    for signature, mime, ext in IMAGE_SIGNATURES:
        if sample.startswith(signature):
            return Detected("image", mime, ext)

    if sample.startswith(b"{\\rtf"):
        return Detected("text", "text/rtf", ".rtf")

    suffix = path.suffix.lower()
    if _looks_like_text(sample):
        name = path.name.lower()
        if name in CODE_NAMES:
            return Detected("code", "text/plain", "", note=CODE_NAMES[name])
        if suffix in CODE_SUFFIXES:
            return Detected(
                "code", "text/plain", suffix, note=CODE_SUFFIXES[suffix]
            )
        mime = "text/markdown" if suffix in {".md", ".markdown"} else "text/plain"
        return Detected("text", mime, suffix or ".txt")

    if suffix in TEXT_SUFFIXES:
        raise UnsupportedDocument(
            f"file has a {suffix} extension but its contents are not text"
        )

    raise UnsupportedDocument(f"unsupported file type (starts with {sample[:8]!r})")
