"""Thin async client for a local Ollama server.

Responsibilities:
  * serialise GPU work (a 6 GB card cannot serve parallel requests)
  * send schema-constrained requests and parse the JSON that comes back
  * run embeddings with the LLM pinned out of the way
  * fail with a message a human can act on
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any, Iterable

import httpx
import numpy as np

log = logging.getLogger(__name__)

DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "


class OllamaError(RuntimeError):
    """Ollama is unreachable or returned something unusable."""


def extract_json(text: str) -> dict[str, Any]:
    """Pull a JSON object out of a model response, tolerating fences."""

    text = (text or "").strip()
    if not text:
        raise ValueError("model returned an empty response")

    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            raise ValueError(f"model response was not JSON: {text[:200]!r}") from None
        value = json.loads(text[start : end + 1])

    if not isinstance(value, dict):
        raise ValueError("model response was JSON but not an object")
    return value


class OllamaClient:
    def __init__(
        self,
        base_url: str,
        llm_model: str,
        embed_model: str,
        *,
        num_ctx: int = 8192,
        keep_alive: str = "30m",
        timeout: float = 240.0,
        temperature: float = 0.0,
        embed_batch: int = 16,
        embed_dim: int = 768,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.llm_model = llm_model
        self.embed_model = embed_model
        self.num_ctx = num_ctx
        self.keep_alive = keep_alive
        self.temperature = temperature
        self.embed_batch = embed_batch
        self.embed_dim = embed_dim
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout, connect=5.0),
        )
        self._gpu_lock = asyncio.Lock()
        self._embed_lock = asyncio.Lock()
        self._embed_disabled = False
        self.last_error: str | None = None

    async def close(self) -> None:
        await self._client.aclose()

    # -- discovery ---------------------------------------------------------
    async def health(self) -> dict[str, Any]:
        try:
            response = await self._client.get("/api/tags")
            response.raise_for_status()
            models = [m["name"] for m in response.json().get("models", [])]
            return {
                "reachable": True,
                "models": models,
                "llm_ready": any(m.split(":")[0] == self.llm_model.split(":")[0] for m in models),
                "embed_ready": any(
                    m.split(":")[0] == self.embed_model.split(":")[0] for m in models
                ),
            }
        except Exception as exc:
            return {
                "reachable": False,
                "error": str(exc),
                "models": [],
                "llm_ready": False,
                "embed_ready": False,
            }

    async def warmup(self) -> bool:
        try:
            await self._chat(
                messages=[{"role": "user", "content": "Reply with the single word: ready"}],
                schema=None,
                num_predict=8,
                temperature=0.0,
                timeout=180.0,
            )
            return True
        except Exception as exc:  # pragma: no cover - environment dependent
            self.last_error = str(exc)
            log.warning("model warmup failed: %s", exc)
            return False

    # -- low level ---------------------------------------------------------
    async def _request(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                response = await self._client.post(path, json=payload)
                if response.status_code == 400 and payload.get("think") is not None:
                    # Older Ollama builds reject the field outright.
                    payload = {k: v for k, v in payload.items() if k != "think"}
                    response = await self._client.post(path, json=payload)
                if response.status_code >= 400:
                    raise OllamaError(
                        f"Ollama returned {response.status_code}: {response.text[:300]}"
                    )
                return response.json()
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                last_exc = exc
                if attempt == 2:
                    break
                await asyncio.sleep(0.4 * (attempt + 1))
            except httpx.ReadTimeout as exc:
                last_exc = exc
                break
        raise OllamaError(
            f"cannot reach Ollama at {self.base_url}. Start Ollama and try again. "
            f"({last_exc})"
        )

    async def _chat(
        self,
        *,
        messages: list[dict[str, Any]],
        schema: dict[str, Any] | None,
        num_predict: int = 700,
        temperature: float | None = None,
        timeout: float | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.llm_model,
            "messages": messages,
            "stream": False,
            "think": False,
            "keep_alive": self.keep_alive,
            "options": {
                "num_ctx": self.num_ctx,
                "temperature": self.temperature if temperature is None else temperature,
                "num_predict": num_predict,
                "top_p": 0.9,
            },
        }
        if schema is not None:
            payload["format"] = schema

        async with self._gpu_lock:
            data = await self._request("/api/chat", payload)

        message = data.get("message") or {}
        content = message.get("content") or ""
        if not content.strip():
            raise OllamaError("Ollama returned an empty message")
        return content

    # -- public API --------------------------------------------------------
    async def chat_json(
        self,
        *,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        num_predict: int = 700,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        content = await self._chat(
            messages=messages,
            schema=schema,
            num_predict=num_predict,
            temperature=temperature,
        )
        return extract_json(content)

    async def chat_text(
        self,
        *,
        messages: list[dict[str, Any]],
        num_predict: int = 500,
        temperature: float | None = None,
    ) -> str:
        return await self._chat(
            messages=messages,
            schema=None,
            num_predict=num_predict,
            temperature=temperature,
        )

    async def describe_image(
        self,
        image_b64: str,
        prompt: str,
        *,
        num_predict: int = 1600,
    ) -> str:
        """Transcribe/describe an image with the local vision-capable model."""

        payload: dict[str, Any] = {
            "model": self.llm_model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": [image_b64],
                }
            ],
            "stream": False,
            "think": False,
            "keep_alive": self.keep_alive,
            "options": {
                "num_ctx": self.num_ctx,
                "temperature": 0.0,
                "num_predict": num_predict,
            },
        }
        async with self._gpu_lock:
            data = await self._request("/api/chat", payload)
        return (data.get("message") or {}).get("content") or ""

    # -- embeddings --------------------------------------------------------
    async def embed(self, texts: Iterable[str], *, kind: str = "doc") -> list[np.ndarray] | None:
        """Return normalised vectors, or None when embeddings are unavailable."""

        items = [str(t).strip() for t in texts]
        if not items:
            return []

        if self._embed_disabled:
            return None

        prefix = QUERY_PREFIX if kind == "query" else DOC_PREFIX
        prepared = [prefix + item for item in items]

        vectors: list[list[float]] = []
        async with self._embed_lock:
            try:
                for start in range(0, len(prepared), self.embed_batch):
                    batch = prepared[start : start + self.embed_batch]
                    data = await self._request(
                        "/api/embed",
                        {
                            "model": self.embed_model,
                            "input": batch,
                            "keep_alive": "10m",
                            # Keep the embedder off the GPU so the LLM stays resident.
                            "options": {"num_gpu": 0},
                        },
                    )
                    embeddings = data.get("embeddings") or []
                    if len(embeddings) != len(batch):
                        raise OllamaError("embedding count mismatch")
                    vectors.extend(embeddings)
            except OllamaError as exc:
                log.warning("embeddings unavailable: %s", exc)
                self._embed_disabled = True
                self.last_error = str(exc)
                return None

        result: list[np.ndarray] = []
        for vector in vectors:
            array = np.asarray(vector, dtype=np.float32)
            norm = float(np.linalg.norm(array))
            if norm > 0:
                array = array / norm
            result.append(array)
        return result
