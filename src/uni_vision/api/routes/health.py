"""GET /health — system-wide liveness and readiness probe."""

from __future__ import annotations

import time
from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

router = APIRouter(tags=["health"])

# Process start time — used to expose real server uptime to the UI.
_PROCESS_START_TS = time.time()


def _gpu_snapshot() -> dict[str, Any]:
    """Return a best-effort GPU/VRAM telemetry snapshot via pynvml.

    Returns an empty dict when pynvml is unavailable (CPU-only host).
    Never raises — the UI must always get a usable response.
    """
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            name_raw = pynvml.nvmlDeviceGetName(handle)
            name = name_raw.decode() if isinstance(name_raw, bytes) else str(name_raw)
            return {
                "gpu_available": True,
                "gpu_name": name,
                "gpu_total_mb": int(mem.total / (1024 * 1024)),
                "gpu_used_mb": int(mem.used / (1024 * 1024)),
                "gpu_free_mb": int(mem.free / (1024 * 1024)),
                "gpu_util_pct": int(util.gpu),
                "gpu_mem_util_pct": int(util.memory),
            }
        finally:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
    except Exception:
        return {"gpu_available": False}


async def _ollama_snapshot(app_state: Any) -> dict[str, Any]:
    """Probe the local Ollama backend and return its status."""
    try:
        from uni_vision.agent.llm_client import build_ollama_client

        config = getattr(app_state, "config", None)
        client = build_ollama_client(config)
        try:
            ok = await client.is_available()
        finally:
            await client.close()
        # Read configured model/base_url even when config is None
        model = getattr(getattr(config, "ollama", None), "model", None) or "qwen3.5:9b-q4_K_M"
        base_url = (
            getattr(getattr(config, "ollama", None), "base_url", None)
            or "http://localhost:11434"
        )
        return {
            "ollama_reachable": bool(ok),
            "ollama_model": model,
            "ollama_base_url": base_url,
        }
    except Exception:
        return {"ollama_reachable": False}


@router.get("/health")
async def health_check(request: Request) -> JSONResponse:
    """Return aggregated health status.

    Always includes Ollama reachability, GPU/VRAM telemetry, and server
    uptime so the UI status bar shows live data even before the full
    pipeline is started.  When the ``HealthService`` is available in
    app state (full pipeline running), the deep check fields are
    merged on top.
    """
    base_payload: dict[str, Any] = {
        "healthy": True,
        "mode": "standalone",
        "uptime_seconds": int(time.time() - _PROCESS_START_TS),
    }
    base_payload.update(_gpu_snapshot())
    base_payload.update(await _ollama_snapshot(request.app.state))

    health_svc = getattr(request.app.state, "health_service", None)
    if health_svc is None:
        # Healthy iff Ollama is reachable (the only mandatory dep in standalone).
        base_payload["healthy"] = bool(base_payload.get("ollama_reachable"))
        code = 200 if base_payload["healthy"] else 503
        return JSONResponse(base_payload, status_code=code)

    status = await health_svc.check()
    deep = asdict(status)
    base_payload.update(deep)
    base_payload["mode"] = "full"
    code = 200 if status.healthy else 503
    return JSONResponse(base_payload, status_code=code)
