"""Safe filesystem primitives.

Rules enforced here:
  * no path may escape its root
  * a filename is always sanitised for Windows
  * existing files are never overwritten (suffix -2, -3, ...)
  * moves are same-volume atomic when possible, otherwise copy+verify+delete
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import time
import unicodedata
from pathlib import Path

log = logging.getLogger(__name__)

INVALID_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
SPACE_RUN = re.compile(r"\s+")
RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}
MAX_PATH_LENGTH = 240


class UnsafePathError(ValueError):
    """Raised when a path would escape its allowed root."""


def sanitize_component(value: str, *, fallback: str = "document", max_len: int = 100) -> str:
    """Turn arbitrary model output into a safe single path component."""

    value = unicodedata.normalize("NFKC", str(value or ""))
    value = INVALID_CHARS.sub(" ", value)
    value = SPACE_RUN.sub(" ", value)
    value = value.strip(" .-_")
    # Collapse "a - - b" style artefacts from joining.
    value = re.sub(r"(\s*-\s*){2,}", " - ", value)
    value = value.strip(" .-")

    if not value:
        return fallback

    stem = value.split(".")[0].strip().upper()
    if stem in RESERVED_NAMES:
        value = f"_{value}"

    if len(value) > max_len:
        value = value[:max_len].rstrip(" .-")

    return value or fallback


def ensure_within(root: Path, path: Path) -> Path:
    """Resolve *path* and assert it lives inside *root*."""

    root_resolved = root.resolve()
    target = Path(path).resolve()
    if target != root_resolved and root_resolved not in target.parents:
        raise UnsafePathError(f"{target} is outside {root_resolved}")
    return target


def unique_destination(directory: Path, stem: str, ext: str) -> Path:
    """Find a free path in *directory*, appending -2, -3, ... if needed."""

    stem = sanitize_component(stem, fallback="document")
    ext = ext if ext.startswith(".") else f".{ext}" if ext else ""

    # Leave room for the suffix and the extension.
    budget = MAX_PATH_LENGTH - len(str(directory)) - len(ext) - 6
    if budget > 10 and len(stem) > budget:
        stem = stem[:budget].rstrip(" .-")

    candidate = directory / f"{stem}{ext}"
    if not candidate.exists():
        return candidate

    for counter in range(2, 1000):
        candidate = directory / f"{stem} - {counter}{ext}"
        if not candidate.exists():
            return candidate

    raise RuntimeError(f"could not find a free filename for {stem!r} in {directory}")


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _replace_with_retry(src: Path, dst: Path, attempts: int = 4) -> None:
    """os.replace, retried because antivirus/indexers briefly lock files."""

    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.25 * (attempt + 1))


def move_file(src: Path, destination: Path) -> Path:
    """Move *src* to *destination* (which must not exist)."""

    src = Path(src)
    destination = Path(destination)
    if not src.exists():
        raise FileNotFoundError(src)
    if destination.exists():
        raise FileExistsError(destination)

    destination.parent.mkdir(parents=True, exist_ok=True)

    same_volume = False
    try:
        same_volume = os.stat(src).st_dev == os.stat(destination.parent).st_dev
    except OSError:
        same_volume = False

    if same_volume:
        _replace_with_retry(src, destination)
    else:
        expected = sha256_file(src)
        shutil.copy2(src, destination)
        actual = sha256_file(destination)
        if expected != actual:
            destination.unlink(missing_ok=True)
            raise OSError(f"checksum mismatch copying {src} -> {destination}")
        src.unlink()

    return destination


def move_into(directory: Path, src: Path, stem: str, ext: str) -> Path:
    """Move *src* into *directory* under a unique sanitised name."""

    destination = unique_destination(directory, stem, ext)
    return move_file(src, destination)


def safe_unlink(path: Path) -> None:
    try:
        Path(path).unlink(missing_ok=True)
    except OSError as exc:  # pragma: no cover - defensive
        log.warning("could not delete %s: %s", path, exc)


def readable_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GB"
