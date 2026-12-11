"""Shared application state, created once in the app lifespan."""

from __future__ import annotations

from dataclasses import dataclass

from fastapi.templating import Jinja2Templates

from app.ai.ollama_client import OllamaClient
from app.config import Settings
from app.core.db import Database
from app.ingest.ocr import OcrEngine
from app.jobs.worker import Worker


@dataclass
class AppState:
    settings: Settings
    db: Database
    client: OllamaClient
    ocr: OcrEngine
    worker: Worker
    templates: Jinja2Templates
    started_at: str = ""
