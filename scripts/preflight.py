"""Preflight checks: verify the machine before first run.

Usage:  .venv\\Scripts\\python.exe scripts\\preflight.py
"""

from __future__ import annotations

import shutil
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402

OK = "[ ok ]"
WARN = "[warn]"
FAIL = "[fail]"
results: list[tuple[str, str]] = []


def record(status: str, message: str, hint: str = "") -> None:
    results.append((status, message, hint))
    line = f"{status} {message}"
    print(line)
    if hint and status != OK:
        print(f"       -> {hint}")


def check_python() -> None:
    version = sys.version_info
    if version < (3, 11):
        record(FAIL, f"Python {version.major}.{version.minor} is too old", "Install Python 3.11+")
    else:
        record(OK, f"Python {version.major}.{version.minor}.{version.micro}")


def check_sqlite() -> None:
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE VIRTUAL TABLE t USING fts5(a)")
        record(OK, f"SQLite {sqlite3.sqlite_version} with FTS5")
    except sqlite3.OperationalError:
        record(FAIL, "SQLite is missing FTS5", "Use the official python.org build")
    finally:
        conn.close()


def check_packages() -> None:
    missing = []
    for module in ("fastapi", "uvicorn", "pymupdf", "docx", "pptx", "PIL", "httpx", "numpy"):
        try:
            __import__(module)
        except ImportError:
            missing.append(module)
    if missing:
        record(FAIL, f"missing Python packages: {', '.join(missing)}", "pip install -r requirements.txt")
    else:
        record(OK, "Python dependencies installed")


def check_dirs() -> None:
    settings = get_settings()
    try:
        settings.ensure_dirs()
        probe = settings.staging_path / ".write-test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        record(OK, f"data directory writable: {settings.data_dir}")
        record(OK, f"vault: {settings.vault_path}")
    except OSError as exc:
        record(FAIL, f"cannot write to data directory: {exc}", "Check folder permissions")


def check_ollama() -> None:
    import json
    import urllib.error
    import urllib.request

    settings = get_settings()
    try:
        with urllib.request.urlopen(f"{settings.ollama_url}/api/tags", timeout=5) as response:
            models = [m["name"] for m in json.loads(response.read())["models"]]
    except (urllib.error.URLError, OSError, ValueError) as exc:
        record(FAIL, f"Ollama unreachable at {settings.ollama_url}", f"Start Ollama ({exc})")
        return

    record(OK, f"Ollama reachable ({len(models)} models)")

    def present(name: str) -> bool:
        base = name.split(":")[0]
        return any(model.split(":")[0] == base for model in models)

    if present(settings.llm_model):
        record(OK, f"chat model {settings.llm_model}")
    else:
        record(FAIL, f"chat model {settings.llm_model} is missing", f"ollama pull {settings.llm_model}")

    if present(settings.embed_model):
        record(OK, f"embedding model {settings.embed_model}")
    else:
        record(
            WARN,
            f"embedding model {settings.embed_model} is missing",
            f"ollama pull {settings.embed_model} (semantic search is disabled without it)",
        )


def check_tesseract() -> None:
    settings = get_settings()
    candidates = [settings.tesseract_cmd, shutil.which("tesseract")]
    candidates += [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            record(OK, f"Tesseract found: {candidate}")
            return
    record(
        WARN,
        "Tesseract is not installed",
        "Install from github.com/UB-Mannheim/tesseract/wiki (scans will use the vision model)",
    )


def check_gpu() -> None:
    if shutil.which("nvidia-smi") is None:
        record(WARN, "nvidia-smi not found", "GPU acceleration may be unavailable")
        return
    import subprocess

    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        line = output.stdout.strip().splitlines()[0]
        record(OK, f"GPU: {line}")
    except Exception as exc:  # pragma: no cover
        record(WARN, f"could not query GPU: {exc}")


def check_disk() -> None:
    settings = get_settings()
    usage = shutil.disk_usage(settings.data_dir)
    free_gb = usage.free / (1024**3)
    if free_gb < 2:
        record(WARN, f"only {free_gb:.1f} GB free on the data drive", "Free up space before ingesting large files")
    else:
        record(OK, f"{free_gb:.1f} GB free on the data drive")


def main() -> int:
    print("Documind preflight\n" + "-" * 52)
    check_python()
    check_sqlite()
    check_packages()
    check_dirs()
    check_ollama()
    check_tesseract()
    check_gpu()
    check_disk()

    failures = [r for r in results if r[0] == FAIL]
    warnings = [r for r in results if r[0] == WARN]
    print("-" * 52)
    print(f"{len(results) - len(failures) - len(warnings)} ok, {len(warnings)} warnings, {len(failures)} failures")
    if failures:
        print("\nFix the failures above, then run this again.")
        return 1
    print("\nReady. Start the app with:  .venv\\Scripts\\python.exe run.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
