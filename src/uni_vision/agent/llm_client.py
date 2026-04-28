"""Local-Ollama LLM client for the UniMind pipeline.

Replaces the previous Ollama-backed shim. All call sites that imported
``OllamaClient``, ``ChatResponse``, ``build_ollama_client``,
``frame_to_base64``, ``encode_image_base64`` or ``encode_image_file``
keep working unchanged; the public signatures are preserved.

Backend: a local Ollama server (default ``http://localhost:11434``)
serving ``qwen3.5:9b-q4_K_M``. With no remote rate limits, the HTTP
pool and per-request token budget are tuned aggressively for
high-concurrency workflow composition and autonomous planning.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger(__name__)

# ── Defaults (overridable via OllamaConfig) ────────────────────────

_DEFAULT_BASE_URL = "http://localhost:11434"
_DEFAULT_MODEL = "qwen3.5:9b-q4_K_M"
_DEFAULT_TIMEOUT_S = 180.0
_DEFAULT_NUM_CTX = 16384
# Bumped from 2048 -> 6144 because the analyse phase emits a deeply
# nested JSON report (~9k chars / ~2.5k tokens) that was being truncated
# mid-string, causing JSON parse failures and empty risk reports.
_DEFAULT_NUM_PREDICT = 6144
_DEFAULT_TEMPERATURE = 0.2
_DEFAULT_TOP_P = 0.9
_DEFAULT_TOP_K = 40
_DEFAULT_KEEP_ALIVE = "30m"

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_OPEN_THINK_RE = re.compile(r"<think>.*", re.DOTALL)


# ── Vision helpers (public API; unchanged) ────────────────────────


def encode_image_base64(image_data: bytes) -> str:
    """Encode raw image bytes to a base64 string."""
    return base64.b64encode(image_data).decode("utf-8")


def encode_image_file(path: str | Path) -> str:
    """Read an image file and return its base64 encoding."""
    return encode_image_base64(Path(path).read_bytes())


def frame_to_base64(frame: Any) -> str:
    """Encode a numpy/OpenCV BGR frame to base64 PNG."""
    try:
        import cv2
        import numpy as np

        if isinstance(frame, np.ndarray):
            ok, buf = cv2.imencode(".png", frame)
            if not ok:
                raise RuntimeError("cv2.imencode failed")
            return base64.b64encode(buf.tobytes()).decode("utf-8")
    except ImportError:  # pragma: no cover
        pass
    raise TypeError(f"Cannot encode frame of type {type(frame)}")


# ── Response wrapper ──────────────────────────────────────────────


@dataclass
class ChatResponse:
    """Drop-in replacement for the legacy ``ChatResponse``."""

    content: str
    model: str = ""
    total_duration_ns: int = 0
    prompt_eval_count: int = 0
    eval_count: int = 0
    key_label: str = ""  # kept for back-compat with Ollama logs

    @property
    def elapsed_ms(self) -> float:
        return self.total_duration_ns / 1_000_000


# ── Core client ───────────────────────────────────────────────────


def _strip_thinking(text: str) -> str:
    """Remove ``<think>...</think>`` blocks (also unclosed ones) from output.

    If stripping empties the message entirely (model spent its whole token
    budget on hidden reasoning), return the raw text so callers still see
    something rather than silently failing with a 0-char response.
    """
    if not text:
        return ""
    if "<think>" not in text:
        return text
    cleaned = _THINK_RE.sub("", text)
    cleaned = _OPEN_THINK_RE.sub("", cleaned).strip()
    return cleaned if cleaned else text


def _normalise_messages(
    messages: list[dict[str, Any]],
    images: list[str] | None,
) -> list[dict[str, Any]]:
    """Ensure messages match Ollama's native shape (text + ``images``)."""
    out: list[dict[str, Any]] = []
    for m in messages:
        msg = dict(m)
        content = msg.get("content", "")
        # Some callers may have constructed OpenAI-style multimodal blocks
        # (list of {type:"text"|"image_url",...}). Convert them back.
        if isinstance(content, list):
            text_parts: list[str] = []
            block_imgs: list[str] = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "text":
                    text_parts.append(str(block.get("text", "")))
                elif btype == "image_url":
                    url = (block.get("image_url") or {}).get("url", "")
                    if url.startswith("data:"):
                        # data:image/png;base64,XXXX
                        comma = url.find(",")
                        if comma >= 0:
                            block_imgs.append(url[comma + 1 :])
                    elif url:
                        block_imgs.append(url)
            msg["content"] = "\n".join(text_parts)
            if block_imgs:
                msg["images"] = (msg.get("images") or []) + block_imgs
        out.append(msg)

    # Top-level images attach to the last user message
    if images:
        for msg in reversed(out):
            if msg.get("role") == "user":
                msg["images"] = (msg.get("images") or []) + list(images)
                break
        else:
            out.append({"role": "user", "content": "", "images": list(images)})
    return out


class OllamaClient:
    """Async Ollama chat client.

    Public surface kept identical to the previous Ollama shim
    ``OllamaClient`` so every existing import keeps working:
    ``chat()``, ``generate()``, ``is_available()``, ``close()``,
    ``model`` property.
    """

    def __init__(
        self,
        *,
        model: str = _DEFAULT_MODEL,
        base_url: str = _DEFAULT_BASE_URL,
        timeout_s: float = _DEFAULT_TIMEOUT_S,
        num_ctx: int = _DEFAULT_NUM_CTX,
        num_predict: int = _DEFAULT_NUM_PREDICT,
        default_temperature: float = _DEFAULT_TEMPERATURE,
        top_p: float = _DEFAULT_TOP_P,
        top_k: int = _DEFAULT_TOP_K,
        keep_alive: str = _DEFAULT_KEEP_ALIVE,
        max_connections: int = 64,
        max_keepalive_connections: int = 32,
        # Legacy / forward-compat kwargs that older call sites may pass:
        max_tokens: int | None = None,
        **_unused: Any,
    ) -> None:
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._timeout_s = timeout_s
        self._num_ctx = num_ctx
        self._num_predict = max_tokens or num_predict
        self._default_temperature = default_temperature
        self._top_p = top_p
        self._top_k = top_k
        self._keep_alive = keep_alive
        self._limits = httpx.Limits(
            max_connections=max_connections,
            max_keepalive_connections=max_keepalive_connections,
        )
        self._client: httpx.AsyncClient | None = None
        self._lock = asyncio.Lock()

    # ── Lifecycle ─────────────────────────────────────────────────

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            async with self._lock:
                if self._client is None or self._client.is_closed:
                    self._client = httpx.AsyncClient(
                        base_url=self._base_url,
                        timeout=httpx.Timeout(self._timeout_s, connect=10.0),
                        limits=self._limits,
                    )
        return self._client

    async def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    @property
    def model(self) -> str:
        return self._model

    # ── Chat / generate ───────────────────────────────────────────

    async def chat(
        self,
        messages: list[dict[str, Any]],
        temperature: float | None = None,
        *,
        images: list[str] | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
        **_unused: Any,
    ) -> ChatResponse:
        norm_msgs = _normalise_messages(messages, images)
        # Inject Qwen3 /no_think directive into the first system message (or
        # prepend one) so the model skips its hidden reasoning phase and
        # returns the requested JSON directly within the token budget.
        has_system = any(m.get("role") == "system" for m in norm_msgs)
        if has_system:
            for m in norm_msgs:
                if m.get("role") == "system":
                    if "/no_think" not in (m.get("content") or ""):
                        m["content"] = (m.get("content") or "") + "\n/no_think"
                    break
        else:
            norm_msgs.insert(0, {"role": "system", "content": "/no_think"})
        payload: dict[str, Any] = {
            "model": model or self._model,
            "messages": norm_msgs,
            "stream": False,
            "think": False,  # disable Qwen3 reasoning at the API level
            "keep_alive": self._keep_alive,
            "options": {
                "num_ctx": self._num_ctx,
                "num_predict": max_tokens or self._num_predict,
                "temperature": (
                    temperature if temperature is not None else self._default_temperature
                ),
                "top_p": self._top_p,
                "top_k": self._top_k,
            },
        }
        client = await self._get_client()
        t0 = time.perf_counter()
        try:
            resp = await client.post("/api/chat", json=payload)
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            body = exc.response.text[:500] if exc.response is not None else ""
            logger.warning(
                "ollama_http_error status=%s model=%s body=%s",
                exc.response.status_code if exc.response is not None else "?",
                payload["model"],
                body,
            )
            raise
        except httpx.HTTPError as exc:
            logger.warning(
                "ollama_transport_error model=%s exc_type=%s err=%s",
                payload["model"], type(exc).__name__, exc or repr(exc),
            )
            raise

        data = resp.json()
        message_obj = data.get("message") or {}
        raw_content = message_obj.get("content", "") or ""
        thinking_field = message_obj.get("thinking") or ""
        # If Ollama parked everything in the separate `thinking` field and
        # left content empty, recover by using the thinking text directly.
        if not raw_content.strip() and thinking_field.strip():
            raw_content = thinking_field
            logger.warning(
                "ollama_using_thinking_field model=%s thinking_len=%d done_reason=%s",
                payload["model"], len(thinking_field), data.get("done_reason"),
            )
        msg = _strip_thinking(raw_content)
        if not msg.strip():
            logger.warning(
                "ollama_empty_after_strip model=%s raw_len=%d thinking_len=%d done_reason=%s eval=%s",
                payload["model"], len(raw_content), len(thinking_field),
                data.get("done_reason"), data.get("eval_count"),
            )
        elapsed_ns = int((time.perf_counter() - t0) * 1_000_000_000)
        return ChatResponse(
            content=msg,
            model=data.get("model", payload["model"]),
            total_duration_ns=int(data.get("total_duration", elapsed_ns) or elapsed_ns),
            prompt_eval_count=int(data.get("prompt_eval_count", 0) or 0),
            eval_count=int(data.get("eval_count", 0) or 0),
            key_label="ollama",
        )

    async def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        images: list[str] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
        **_unused: Any,
    ) -> ChatResponse:
        msgs: list[dict[str, Any]] = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        return await self.chat(
            msgs,
            temperature=temperature,
            images=images,
            max_tokens=max_tokens,
            model=model,
        )

    async def is_available(self) -> bool:
        """Cheap health probe — GET /api/tags."""
        try:
            client = await self._get_client()
            resp = await client.get("/api/tags", timeout=5.0)
            return resp.status_code == 200
        except Exception:
            return False


# ── Factory used everywhere in the codebase ───────────────────────


def _ollama_section(config: Any) -> Any:
    """Pull the OllamaConfig section if present, else None."""
    return getattr(config, "ollama", None) if config is not None else None


def build_ollama_client(
    config: Any,
    *,
    role: str = "Utility",  # legacy kwarg (ignored — kept for API compat)
    consensus: bool = False,
    fanout: int | None = None,
    mode: str = "adjudicate",
    swarm: Any = None,
    event_cb: Any = None,
    **_unused: Any,
) -> OllamaClient:
    """Construct an :class:`OllamaClient` from ``AppConfig``.

    The ``role``/``consensus``/``fanout``/``mode``/``swarm``/``event_cb``
    keyword arguments are accepted for backward compatibility with the
    previous Ollama factory and are intentionally ignored — local
    Ollama serves a single optimised model with no fanout needed.
    """
    cfg = _ollama_section(config)
    kwargs: dict[str, Any] = {}
    if cfg is not None:
        for src, dst in (
            ("model", "model"),
            ("base_url", "base_url"),
            ("timeout_s", "timeout_s"),
            ("num_ctx", "num_ctx"),
            ("num_predict", "num_predict"),
            ("temperature", "default_temperature"),
            ("top_p", "top_p"),
            ("top_k", "top_k"),
            ("keep_alive", "keep_alive"),
            ("max_connections", "max_connections"),
            ("max_keepalive_connections", "max_keepalive_connections"),
        ):
            val = getattr(cfg, src, None)
            if val is not None:
                kwargs[dst] = val
    return OllamaClient(**kwargs)


__all__ = [
    "ChatResponse",
    "OllamaClient",
    "build_ollama_client",
    "encode_image_base64",
    "encode_image_file",
    "frame_to_base64",
]
