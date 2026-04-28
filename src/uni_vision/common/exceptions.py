"""Custom exception hierarchy — spec §13 failure taxonomy (F01–F13).

Each exception class maps to a specific failure class from the
architecture specification.  Recovery strategies are documented on
each class as a guideline for the orchestrator and circuit breakers.
"""

from __future__ import annotations


class UniVisionError(Exception):
    """Root exception for every recoverable error in the pipeline."""


# ── F01  Camera stream disconnection ──────────────────────────────


class StreamError(UniVisionError):
    """F01 — Camera stream unreachable or connection lost.

    Recovery: exponential backoff reconnect (1 s → 16 s).
    Alert after 3 consecutive failures.
    """


class StreamReconnectExhausted(StreamError):
    """All reconnection attempts for a camera source have been exhausted."""


# ── F02  Frame queue overflow ─────────────────────────────────────


class QueueOverflowError(UniVisionError):
    """F02 — Frame evicted from a full ring-buffer queue.

    Recovery: oldest frame evicted; ``frames_dropped`` counter incremented;
    adaptive FPS throttle engaged.
    """


# ── F03 / F04  Detection misses ──────────────────────────────────


class DetectionError(UniVisionError):
    """Base for detection-stage failures (F03, F04)."""


class NoVehicleDetected(DetectionError):
    """F03 — No vehicle found in frame.  Severity: INFO.

    Recovery: frame discarded, logged to audit trail.
    """


class NoPlateDetected(DetectionError):
    """F04 — No plate found within the vehicle ROI.  Severity: INFO.

    Recovery: event discarded, logged.
    """


# ── F05  VRAM overflow ────────────────────────────────────────────


class VRAMError(UniVisionError):
    """F05 — GPU out-of-memory or VRAM budget exceeded.

    Recovery: immediate CPU fallback for the current event,
    ``torch.cuda.empty_cache()``, alert raised.
    Persistent → degrade to Mode 3 (full CPU).
    """


class VRAMBudgetExceeded(VRAMError):
    """A VRAM region has exceeded its allocated budget."""

    def __init__(self, region: str, budget_mb: float, used_mb: float) -> None:
        self.region = region
        self.budget_mb = budget_mb
        self.used_mb = used_mb
        super().__init__(f"VRAM region '{region}' exceeded budget: {used_mb:.1f} MB used / {budget_mb:.1f} MB budget")


# ── F06  Ollama / LLM errors ─────────────────────────────────────


class OllamaError(UniVisionError):
    """F06 — Base Ollama / LLM communication error.

    Recovery: retry with exponential backoff.
    Persistent → degrade to deterministic-only analysis.
    """


class OllamaTimeoutError(OllamaError):
    """Ollama request exceeded the configured timeout.

    Recovery: retry with longer timeout.  If persistent, check model
    size and GPU memory availability.
    """


class OllamaConnectionError(OllamaError):
    """Cannot reach the Ollama server.

    Recovery: check Ollama service status.  Auto-retry on startup.
    """


class OllamaModelNotFoundError(OllamaError):
    """Requested model is not available in Ollama.

    Recovery: trigger ``ollama pull <model>`` or check model name.
    """


# ── F06b  Qwen 3.5 (local Ollama) errors ─────────────────────────────
# The local Ollama/Swarm runtime has been replaced by the Qwen 3.5,
# a 50-key Ollama-backed multi-role ensemble.  These classes share the
# F06 failure-class lineage so existing circuit breakers keep working.


class SwarmError(OllamaError):
    """F06 — Qwen 3.5 (local Ollama) communication failure.

    Recovery: try next key in the pool, then retry with exponential backoff.
    Persistent → degrade to deterministic-only analysis.
    """


class SwarmTimeoutError(SwarmError, OllamaTimeoutError):
    """A Ollama request exceeded the per-member timeout."""


class SwarmConnectionError(SwarmError, OllamaConnectionError):
    """Cannot reach the Ollama endpoint."""


class SwarmModelNotFoundError(SwarmError, OllamaModelNotFoundError):
    """Requested Ollama model id is not available / has been deprecated."""


class SwarmRateLimitedError(SwarmError):
    """All keys in the pool are rate-limited (HTTP 429).

    Recovery: caller should back off ``retry_after_s`` seconds before retrying.
    """

    def __init__(self, retry_after_s: float = 30.0, message: str | None = None) -> None:
        self.retry_after_s = retry_after_s
        super().__init__(message or f"Ollama client rate-limited; retry after {retry_after_s:.1f}s")


class SwarmAuthError(SwarmError):
    """All keys in the pool failed authentication (HTTP 401/403).

    Recovery: ensure local Ollama is running and the configured model is pulled.
    """


class SwarmPoolExhaustedError(SwarmError):
    """No usable keys remain in the pool (banned + cooling)."""


# ── F09  Database write failure ───────────────────────────────────


class StorageError(UniVisionError):
    """Base for persistence-layer failures (F09, F10)."""


class DatabaseWriteError(StorageError):
    """F09 — PostgreSQL write failed after retries.

    Recovery: retry with exponential backoff (3 attempts).
    Buffer in-memory (max 100 records).
    Alert on persistent failure.
    """


class DatabaseConnectionError(StorageError):
    """Unable to establish a database connection."""


# ── F10  Object store upload failure ──────────────────────────────


class ObjectStoreError(StorageError):
    """F10 — S3 / MinIO image upload failed.

    Recovery: retry 2×.  On failure → store path as ``upload_pending``,
    background job retries later.
    """


# ── Configuration errors ──────────────────────────────────────────


class ConfigurationError(UniVisionError):
    """YAML or environment configuration is invalid or missing."""


# ── Pipeline lifecycle ────────────────────────────────────────────


class PipelineShutdownError(UniVisionError):
    """Error during graceful pipeline shutdown (resource release)."""


# ── F11  Agent errors ─────────────────────────────────────────────


class AgentError(UniVisionError):
    """F11 — Base exception for the agentic reasoning sub-system.

    Recovery: return partial result or fallback to simpler heuristic.
    """


class ToolExecutionError(AgentError):
    """F12 — A tool invoked by the agent failed during execution.

    Recovery: the agent receives the error in its observation and
    can retry with different parameters or choose another tool.
    """

    def __init__(self, tool_name: str, reason: str) -> None:
        self.tool_name = tool_name
        self.reason = reason
        super().__init__(f"Tool '{tool_name}' failed: {reason}")


class AgentTimeoutError(AgentError):
    """F13 — Agent reasoning loop exceeded the iteration limit.

    Recovery: return the best partial answer collected so far.
    """
