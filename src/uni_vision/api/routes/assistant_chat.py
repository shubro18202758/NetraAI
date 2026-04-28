"""Landing-page assistant chat — powered by Google Gemini.

This is intentionally separate from ``/api/agent/chat`` (which runs
through the local Qwen ReAct coordinator and is also used by the code
generator).  The landing-page chatbot has a single job: answer
questions about *this* prototype using a curated knowledge base of
project docs.  It refuses off-topic questions and surfaces recommended
follow-up prompts to keep the conversation grounded.

Endpoints
---------
- ``POST /api/assistant/chat``         JSON request → JSON response.
- ``POST /api/assistant/chat/stream``  Server-Sent Events stream.
- ``GET  /api/assistant/health``       Knowledge-base + provider status.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/assistant", tags=["assistant"])


# ── Configuration ─────────────────────────────────────────────────

# Hardcoded fallback API key requested by the user; environment variable
# overrides it so production deployments can rotate without a code change.
_DEFAULT_GEMINI_KEY = "AIzaSyCawnydQ4Qb7wtVwbPEzZLcDcNaHOivteE"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", _DEFAULT_GEMINI_KEY)
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")
GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

# Knowledge-base files (workspace-relative).  Loaded once at import time
# and cached in-memory so every request is fast.
_REPO_ROOT = Path(__file__).resolve().parents[4]
_KB_FILES: tuple[str, ...] = (
    "PRESENTATION_KNOWLEDGE_BASE.md",
    "abstract.md",
)

# Per-doc + total character caps tuned to fit comfortably inside the
# Gemini free-tier per-minute input-token budget while still giving the
# model enough grounding to answer most product questions.
_PER_DOC_CHAR_CAP = 8_000
_TOTAL_KB_CHAR_CAP = 14_000


def _load_knowledge_base() -> tuple[str, list[dict[str, Any]]]:
    """Read the knowledge-base files and stitch them into a single block.

    Returns
    -------
    (kb_text, manifest)
        ``kb_text`` is the concatenated, capped markdown to inject into
        the system prompt.  ``manifest`` is a list of
        ``{name, chars, included}`` dicts surfaced via ``/health``.
    """
    parts: list[str] = []
    manifest: list[dict[str, Any]] = []
    total = 0
    for name in _KB_FILES:
        path = _REPO_ROOT / name
        if not path.exists():
            manifest.append({"name": name, "chars": 0, "included": False, "reason": "missing"})
            continue
        try:
            raw = path.read_text(encoding="utf-8", errors="ignore")
        except Exception as exc:  # noqa: BLE001
            manifest.append({"name": name, "chars": 0, "included": False, "reason": str(exc)})
            continue

        snippet = raw.strip()
        if len(snippet) > _PER_DOC_CHAR_CAP:
            snippet = snippet[:_PER_DOC_CHAR_CAP] + "\n\n[...truncated for prompt...]"

        if total + len(snippet) > _TOTAL_KB_CHAR_CAP:
            manifest.append(
                {"name": name, "chars": len(snippet), "included": False, "reason": "kb_cap"}
            )
            continue

        parts.append(f"# === {name} ===\n{snippet}")
        manifest.append({"name": name, "chars": len(snippet), "included": True})
        total += len(snippet)

    return "\n\n".join(parts), manifest


_KB_TEXT, _KB_MANIFEST = _load_knowledge_base()
logger.info(
    "assistant_kb_loaded files=%d total_chars=%d",
    sum(1 for m in _KB_MANIFEST if m.get("included")),
    len(_KB_TEXT),
)


_SYSTEM_PROMPT_TEMPLATE = """You are **Uni-Vision Assistant**, the on-page AI guide for the Uni-Vision prototype — an autonomous, agentic computer-vision pipeline platform.

Your role:
- Answer questions about *this* prototype only (its architecture, agents, detection pipeline, anomaly reports, deployment, configuration, supported models, frontend UX, APIs, etc.).
- Use the knowledge base below as the authoritative source of truth. When a fact is not covered there, say so plainly rather than guessing.
- Be concise, structured, and pragmatic. Prefer short markdown sections, bullet lists, and inline code for endpoints / file names.
- Surface helpful recommendations (e.g. "you might want to check X", "try the Risk & Safety tab", "the planner confidence threshold lives in `…`").
- For technical questions, cite the relevant file or doc by name (e.g. `src/uni_vision/agent/autonomous_pipeline.py`).
- If a user asks something completely unrelated to the Uni-Vision prototype (general trivia, other products, personal advice, jokes, world news, coding help unrelated to this repo), politely refuse in one or two sentences and steer them back to prototype-related questions. Never break character.

Output contract:
At the very end of every answer, append a single line in this exact format (no prose around it, no extra blank line):
SUGGESTIONS: ["follow-up question 1", "follow-up question 2", "follow-up question 3"]
The list must contain 2–3 short, specific follow-up prompts the user could click next, each grounded in the knowledge base. Do not include this line if the user's request was off-topic and you refused.

Knowledge base follows. Treat it as ground truth.

---
{kb}
---
"""


# ── Models ────────────────────────────────────────────────────────


class AssistantTurn(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str = Field(..., max_length=8000)


class AssistantChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    history: list[AssistantTurn] = Field(
        default_factory=list,
        description="Previous turns for multi-turn context (most recent first or last; we accept either).",
    )
    session_id: str | None = Field(default=None, max_length=64)


class AssistantChatResponse(BaseModel):
    answer: str
    suggestions: list[str] = Field(default_factory=list)
    model: str = GEMINI_MODEL
    elapsed_ms: float = 0.0
    grounded: bool = True
    session_id: str | None = None


class AssistantHealthResponse(BaseModel):
    provider: str = "gemini"
    model: str = GEMINI_MODEL
    knowledge_base_chars: int
    knowledge_base_files: list[dict[str, Any]]
    api_key_configured: bool


# ── Helpers ───────────────────────────────────────────────────────


_SUGGESTIONS_RE = re.compile(
    r"^[ \t]*SUGGESTIONS:\s*(\[.*?\])\s*$",
    re.MULTILINE | re.DOTALL,
)


def _extract_suggestions(text: str) -> tuple[str, list[str]]:
    """Pull the trailing ``SUGGESTIONS: [...]`` line out of the answer.

    Returns the cleaned answer and the parsed list (best-effort).
    """
    match = _SUGGESTIONS_RE.search(text)
    if not match:
        return text.strip(), []
    raw = match.group(1)
    cleaned = (text[: match.start()] + text[match.end():]).strip()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        # Try to coerce single quotes / trailing commas.
        try:
            coerced = raw.replace("'", '"')
            coerced = re.sub(r",(\s*\])", r"\1", coerced)
            parsed = json.loads(coerced)
        except json.JSONDecodeError:
            return cleaned, []
    if not isinstance(parsed, list):
        return cleaned, []
    out: list[str] = []
    for item in parsed:
        if isinstance(item, str) and item.strip():
            out.append(item.strip()[:160])
        if len(out) >= 4:
            break
    return cleaned, out


def _build_contents(
    message: str, history: list[AssistantTurn]
) -> list[dict[str, Any]]:
    """Convert chat turns into Gemini ``contents`` payload (user/model roles)."""
    contents: list[dict[str, Any]] = []
    for turn in history[-4:]:  # cap multi-turn context (small to save free-tier tokens)
        role = "user" if turn.role == "user" else "model"
        text = turn.content if len(turn.content) <= 1200 else turn.content[:1200] + "…"
        contents.append({"role": role, "parts": [{"text": text}]})
    contents.append({"role": "user", "parts": [{"text": message}]})
    return contents


def _build_payload(message: str, history: list[AssistantTurn]) -> dict[str, Any]:
    return {
        "system_instruction": {
            "parts": [{"text": _SYSTEM_PROMPT_TEMPLATE.format(kb=_KB_TEXT)}]
        },
        "contents": _build_contents(message, history),
        "generationConfig": {
            "temperature": 0.4,
            "topP": 0.9,
            "maxOutputTokens": 768,
            "responseMimeType": "text/plain",
        },
        "safetySettings": [
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_ONLY_HIGH"},
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_ONLY_HIGH"},
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_ONLY_HIGH"},
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_ONLY_HIGH"},
        ],
    }


def _extract_text(resp_json: dict[str, Any]) -> str:
    candidates = resp_json.get("candidates") or []
    if not candidates:
        return ""
    parts = (candidates[0].get("content") or {}).get("parts") or []
    out: list[str] = []
    for p in parts:
        if isinstance(p, dict) and isinstance(p.get("text"), str):
            out.append(p["text"])
    return "".join(out).strip()


# ── Endpoints ─────────────────────────────────────────────────────


@router.get("/health", response_model=AssistantHealthResponse)
async def assistant_health() -> AssistantHealthResponse:
    return AssistantHealthResponse(
        knowledge_base_chars=len(_KB_TEXT),
        knowledge_base_files=_KB_MANIFEST,
        api_key_configured=bool(GEMINI_API_KEY),
    )


@router.post("/chat", response_model=AssistantChatResponse)
async def assistant_chat(body: AssistantChatRequest) -> AssistantChatResponse:
    if not GEMINI_API_KEY:
        raise HTTPException(status_code=503, detail="Gemini API key is not configured")

    payload = _build_payload(body.message, body.history)
    url = f"{GEMINI_BASE}/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"

    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(url, json=payload)
        if resp.status_code >= 400:
            logger.warning(
                "assistant_gemini_error status=%d body=%s",
                resp.status_code, resp.text[:400],
            )
            if resp.status_code == 429:
                raise HTTPException(
                    status_code=429,
                    detail=(
                        "The Gemini free-tier quota for this API key is currently "
                        "exhausted. Please wait a minute and try again, or set "
                        "GEMINI_API_KEY to a key with a paid plan."
                    ),
                )
            raise HTTPException(
                status_code=502,
                detail=f"Gemini upstream error ({resp.status_code})",
            )
        data = resp.json()
    except httpx.HTTPError as exc:
        logger.error("assistant_gemini_transport_error: %s", exc)
        raise HTTPException(status_code=504, detail="Gemini request failed") from exc

    raw = _extract_text(data)
    if not raw:
        # Surface block reasons (safety filters etc.) for debuggability.
        block_reason = (
            (data.get("promptFeedback") or {}).get("blockReason")
            or "empty_response"
        )
        logger.warning("assistant_gemini_empty reason=%s", block_reason)
        raw = (
            "I couldn't generate a response just now. "
            "Please try rephrasing your question about the Uni-Vision prototype."
        )

    answer, suggestions = _extract_suggestions(raw)
    elapsed = (time.perf_counter() - t0) * 1000

    logger.info(
        "assistant_chat_complete model=%s elapsed=%.1fms suggestions=%d",
        GEMINI_MODEL, elapsed, len(suggestions),
    )

    return AssistantChatResponse(
        answer=answer,
        suggestions=suggestions,
        model=GEMINI_MODEL,
        elapsed_ms=round(elapsed, 1),
        grounded=bool(_KB_TEXT),
        session_id=body.session_id,
    )


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


@router.post("/chat/stream")
async def assistant_chat_stream(body: AssistantChatRequest) -> StreamingResponse:
    if not GEMINI_API_KEY:
        raise HTTPException(status_code=503, detail="Gemini API key is not configured")

    payload = _build_payload(body.message, body.history)
    url = (
        f"{GEMINI_BASE}/{GEMINI_MODEL}:streamGenerateContent"
        f"?alt=sse&key={GEMINI_API_KEY}"
    )

    async def event_stream() -> AsyncIterator[str]:
        t0 = time.perf_counter()
        accumulated: list[str] = []
        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                async with client.stream("POST", url, json=payload) as resp:
                    if resp.status_code >= 400:
                        body_text = await resp.aread()
                        logger.warning(
                            "assistant_stream_error status=%d body=%s",
                            resp.status_code, body_text[:400],
                        )
                        yield _sse("error", {
                            "message": f"Gemini upstream error ({resp.status_code})",
                        })
                        return

                    async for line in resp.aiter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        chunk = line[5:].strip()
                        if not chunk or chunk == "[DONE]":
                            continue
                        try:
                            obj = json.loads(chunk)
                        except json.JSONDecodeError:
                            continue
                        piece = _extract_text(obj)
                        if piece:
                            accumulated.append(piece)
                            yield _sse("delta", {"content": piece})

            full = "".join(accumulated)
            answer, suggestions = _extract_suggestions(full)
            elapsed = (time.perf_counter() - t0) * 1000
            yield _sse("done", {
                "answer": answer,
                "suggestions": suggestions,
                "model": GEMINI_MODEL,
                "elapsed_ms": round(elapsed, 1),
                "session_id": body.session_id,
            })
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.error("assistant_stream_exception: %s", exc)
            yield _sse("error", {"message": str(exc)})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
