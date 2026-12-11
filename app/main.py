"""Documind web application."""

from __future__ import annotations

import logging
import logging.handlers
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app import __version__
from app.ai.ollama_client import OllamaClient
from app.api import admin, chat, docs, ingest, review, viewer
from app.config import get_settings
from app.core.db import Database
from app.core.repositories import documents
from app.core.util import now_iso
from app.ingest.ocr import OcrEngine
from app.ingest.pipeline import Deps
from app.jobs.worker import Worker
from app.state import AppState

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "web" / "templates"
STATIC_DIR = BASE_DIR / "web" / "static"


def configure_logging(level: str) -> None:
    settings = get_settings()
    settings.logs_path.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    try:
        handlers.append(
            logging.handlers.RotatingFileHandler(
                settings.logs_path / "documind.log",
                maxBytes=2_000_000,
                backupCount=3,
                encoding="utf-8",
            )
        )
    except OSError:
        pass
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level)
    log = logging.getLogger("documind")
    log.info("starting Documind %s", __version__)

    settings.ensure_dirs()
    db = Database(settings.db_path)
    db.connect()
    await _seed_vault(settings)

    client = OllamaClient(
        settings.ollama_url,
        settings.llm_model,
        settings.embed_model,
        num_ctx=settings.llm_num_ctx,
        keep_alive=settings.llm_keep_alive,
        timeout=settings.llm_timeout,
        temperature=settings.llm_temperature,
        embed_batch=settings.embed_batch,
        embed_dim=settings.embed_dim,
    )
    ocr = OcrEngine(settings)
    deps = Deps(db=db, settings=settings, client=client, ocr=ocr)
    worker = Worker(deps)

    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
    templates.env.filters["filesize"] = _filesize
    templates.env.filters["shortdate"] = _shortdate
    templates.env.globals["settings"] = settings
    templates.env.globals["review_count"] = lambda: documents.review_count(db)
    templates.env.globals["citation_href"] = viewer.citation_href

    state = AppState(
        settings=settings,
        db=db,
        client=client,
        ocr=ocr,
        worker=worker,
        templates=templates,
        started_at=now_iso(),
    )
    app.state.documind = state

    await worker.start()

    health = await client.health()
    if health["reachable"]:
        log.info("ollama ok, models: %s", ", ".join(health["models"]) or "none")
        if not health["llm_ready"]:
            log.warning("model %s is not installed", settings.llm_model)
        if not health["embed_ready"]:
            log.warning(
                "embedding model %s is not installed; semantic search disabled",
                settings.embed_model,
            )
    else:
        log.warning("ollama is not reachable at %s", settings.ollama_url)

    if not ocr.available:
        log.warning("tesseract is not installed; scans rely on the vision model")

    try:
        yield
    finally:
        await worker.stop()
        await client.close()
        db.close()
        log.info("documind stopped")


def _filesize(value: int | None) -> str:
    from app.vault.fsops import readable_size

    return readable_size(int(value or 0))


def _shortdate(value: str | None) -> str:
    if not value:
        return "—"
    return str(value)[:16].replace("T", " ")


async def _seed_vault(settings) -> None:
    """Create the top-level category folders on first run."""

    from app.taxonomy import CATEGORIES
    from app.vault import fsops

    for root in CATEGORIES:
        (settings.vault_path / fsops.sanitize_component(root)).mkdir(
            parents=True, exist_ok=True
        )


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title="Documind", version=__version__, lifespan=lifespan)

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    app.include_router(docs.router)
    app.include_router(viewer.router)
    app.include_router(ingest.router)
    app.include_router(chat.router)
    app.include_router(review.router)
    app.include_router(admin.router)

    @app.exception_handler(404)
    async def not_found(request: Request, exc):  # pragma: no cover
        state: AppState | None = getattr(request.app.state, "documind", None)
        if state is None:
            return HTMLResponse("<h1>Not found</h1>", status_code=404)
        return state.templates.TemplateResponse(
            request,
            "not_found.html",
            {"request": request, "title": "Not found"},
            status_code=404,
        )

    return app


app = create_app()
