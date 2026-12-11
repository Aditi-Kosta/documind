"""Chat endpoint: retrieve, answer, verify citations, persist history."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from app.ai.answer import answer_question
from app.ai.lookup import build_lookup_result, is_lookup_question
from app.ai.ollama_client import OllamaError
from app.api.viewer import citation_href
from app.core.repositories import messages
from app.index.hybrid import detect_type_hint, retrieve
from app.state import AppState

log = logging.getLogger(__name__)

router = APIRouter()


def _state(request: Request) -> AppState:
    return request.app.state.documind


def _decorate(result: dict) -> dict:
    for citation in result.get("citations") or []:
        citation["href"] = citation_href(citation)
    return result


@router.get("/chat", response_class=HTMLResponse)
async def chat_page(request: Request) -> HTMLResponse:
    state = _state(request)
    history = messages.recent(state.db, 40)
    for message in history:
        _decorate({"citations": message.get("citations") or []})
    health = await state.client.health()
    return state.templates.TemplateResponse(
        request,
        "chat.html",
        {
            "request": request,
            "title": "Ask",
            "history": history,
            "health": health,
        },
    )


@router.post("/chat", response_class=HTMLResponse)
async def ask(request: Request, question: str = Form(...)) -> HTMLResponse:
    state = _state(request)
    question = (question or "").strip()
    if not question:
        return HTMLResponse("", status_code=400)

    messages.add(state.db, "user", question)

    try:
        contexts = await retrieve(state.db, state.client, question, state.settings)
        result = await answer_question(question, contexts, state.client, state.settings)
        if not result.get("grounded") and is_lookup_question(question) and contexts:
            # "Find my X" questions are better served by a document list than a
            # forced factual answer.
            result = build_lookup_result(contexts, doc_type=detect_type_hint(question))
    except OllamaError as exc:
        if is_lookup_question(question):
            try:
                contexts = await retrieve(state.db, state.client, question, state.settings)
            except Exception:
                contexts = []
            result = build_lookup_result(contexts, doc_type=detect_type_hint(question)) if contexts else {
                "answer": f"The local model is unavailable: {exc}",
                "citations": [],
                "confidence": 0.0,
                "missing_info": "",
                "grounded": False,
            }
        else:
            result = {
                "answer": f"The local model is unavailable: {exc}",
                "citations": [],
                "confidence": 0.0,
                "missing_info": "",
                "grounded": False,
            }
    except Exception as exc:  # pragma: no cover - defensive
        log.exception("chat failed")
        result = {
            "answer": f"Something went wrong while answering: {exc}",
            "citations": [],
            "confidence": 0.0,
            "missing_info": "",
            "grounded": False,
        }

    _decorate(result)
    messages.add(state.db, "assistant", result["answer"], result.get("citations"))

    return state.templates.TemplateResponse(
        request,
        "partials/answer.html",
        {"request": request, "result": result, "question": question},
    )


@router.post("/chat/clear")
async def clear_chat(request: Request) -> Response:
    state = _state(request)
    messages.clear(state.db)
    if request.headers.get("hx-request"):
        return Response(headers={"HX-Redirect": "/chat"})
    return RedirectResponse("/chat", status_code=303)
