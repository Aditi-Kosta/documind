"""Small shared helpers."""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from typing import Any

_WHITESPACE = re.compile(r"[ \t\u00a0]+")
_NEWLINES = re.compile(r"\n{3,}")


def new_id() -> str:
    return uuid.uuid4().hex


def now_iso() -> str:
    """UTC timestamp, lexicographically sortable."""

    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def json_loads(value: str | None, default: Any = None) -> Any:
    if not value:
        return default
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


def squash(text: str) -> str:
    """Collapse runs of spaces and excessive blank lines."""

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WHITESPACE.sub(" ", text)
    text = _NEWLINES.sub("\n\n", text)
    return text.strip()


def approx_tokens(text: str) -> int:
    """Cheap token estimate; good enough for budgeting and chunk sizing."""

    return max(1, len(text) // 4)


def truncate_chars(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = int(limit * 0.75)
    tail = limit - head
    return text[:head].rstrip() + "\n...\n" + text[-tail:].lstrip()


def normalize_for_match(text: str) -> str:
    """Normalise text so citation quotes can be matched leniently."""

    text = text.lower()
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2013", "-").replace("\u2014", "-")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default
