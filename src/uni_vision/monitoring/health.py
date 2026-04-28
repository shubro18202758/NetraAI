"""System-wide health check logic.

Aggregates GPU telemetry, Qwen 3.5 reachability, database connectivity,
and camera stream status into a single ``HealthStatus`` DTO.  Used by
the ``GET /health`` API endpoint.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import structlog

from uni_vision.contracts.dtos import HealthStatus

if TYPE_CHECKING:
    from uni_vision.monitoring.vram_monitor import VRAMMonitor

log = structlog.get_logger()


class HealthService:
    """Evaluates liveness and readiness of the Uni_Vision pipeline.

    Parameters
    ----------
    vram_monitor:
        Reference to the running VRAM monitor.
    swarm:
        Deprecated; retained for backward-compatible wiring. Health now
        probes the local Ollama backend directly.
    db_dsn:
        PostgreSQL DSN for a lightweight connectivity check.
    """

    def __init__(
        self,
        *,
        vram_monitor: "VRAMMonitor",
        swarm: Any | None = None,
        db_dsn: str = "",
        stream_count: int = 0,
    ) -> None:
        self._vram_monitor = vram_monitor
        self._swarm = swarm
        self._db_dsn = db_dsn
        self._stream_count = stream_count
        self._connected_streams: int = 0

    def update_stream_status(self, connected: int, total: int) -> None:
        self._connected_streams = connected
        self._stream_count = total

    async def check(self) -> HealthStatus:
        """Run all sub-checks concurrently and return aggregated status."""
        gpu_ok, swarm_ok, db_ok = await asyncio.gather(
            self._check_gpu(),
            self._check_swarm(),
            self._check_database(),
        )

        details: dict[str, str] = {}
        if not gpu_ok:
            details["gpu"] = "unavailable or pynvml not installed"
        if not swarm_ok:
            details["swarm"] = "local Ollama backend unreachable"
        if not db_ok:
            details["database"] = "connection failed"

        healthy = gpu_ok and swarm_ok and db_ok

        # Ollama-backed deployments have no key pool; expose a static
        # snapshot for backward-compatible UI consumers.
        pool_snapshot: dict[str, int] = {
            "ready": 1 if swarm_ok else 0,
            "cooling": 0,
            "banned": 0,
        }

        return HealthStatus(
            healthy=healthy,
            gpu_available=gpu_ok,
            swarm_healthy=swarm_ok,
            database_connected=db_ok,
            streams_connected=self._connected_streams,
            streams_total=self._stream_count,
            offload_mode=self._vram_monitor.offload_mode,
            details=details,
            swarm_pool=pool_snapshot,
        )

    # Sub-checks -------------------------------------------------------------

    async def _check_gpu(self) -> bool:
        telemetry = self._vram_monitor.latest_telemetry()
        return telemetry is not None

    async def _check_swarm(self) -> bool:
        """Probe the local Ollama backend (``GET /api/tags``)."""
        try:
            from uni_vision.agent.llm_client import build_ollama_client

            client = build_ollama_client(None)
            try:
                return await client.is_available()
            finally:
                await client.close()
        except Exception:
            return False

    async def _check_database(self) -> bool:
        if not self._db_dsn:
            return False
        try:
            import asyncpg

            conn = await asyncio.wait_for(
                asyncpg.connect(self._db_dsn),
                timeout=3.0,
            )
            await conn.execute("SELECT 1")
            await conn.close()
            return True
        except Exception:
            return False
