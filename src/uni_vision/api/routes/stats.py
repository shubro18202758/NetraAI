"""GET /stats — pipeline telemetry summary."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

router = APIRouter(tags=["stats"])


@router.get("/stats")
async def pipeline_stats(request: Request) -> JSONResponse:
    """Return aggregated pipeline statistics from Prometheus metrics.

    Reads the in-process metric values and returns a flat JSON summary.
    """
    from prometheus_client import REGISTRY

    stats: dict[str, Any] = {}

    # Iterate through all metrics in the default registry
    for metric in REGISTRY.collect():
        for sample in metric.samples:
            name = sample.name
            # Skip internal metrics
            if name.startswith("python_") or name.startswith("process_"):
                continue
            if not name.startswith("uv_"):
                continue

            labels = sample.labels
            value = sample.value

            if labels:
                key = f"{name}|{'|'.join(f'{k}={v}' for k, v in sorted(labels.items()))}"
            else:
                key = name

            # For histograms pick _count and _sum, skip individual buckets
            if name.endswith("_bucket"):
                continue

            stats[key] = value

    # Compute friendly summary keys from legacy stream pipeline (Prometheus)
    legacy_streams = sum(1 for k in stats if k.startswith("uv_frames_ingested_total|"))
    legacy_detections = sum(
        v for k, v in stats.items()
        if k.startswith("uv_detections_total|") and isinstance(v, (int, float))
    )
    legacy_frames = sum(
        v for k, v in stats.items()
        if k.startswith("uv_frames_ingested_total|") and isinstance(v, (int, float))
    )

    # ── Bridge: include autonomous-pipeline jobs (uploaded videos) ──
    # The autonomous pipeline doesn't emit Prometheus counters, so /stats
    # would otherwise be blind to uploaded-video runs. Aggregate from the
    # in-memory job registry maintained by routes/pipeline_process.py.
    auto_streams = 0
    auto_frames = 0
    auto_detections = 0
    try:
        from uni_vision.api.routes.pipeline_process import _active_jobs

        for job in _active_jobs.values():
            status = job.get("status")
            if status in ("autonomous_running", "completed", "error"):
                auto_streams += 1
            result = job.get("result") or {}
            tf = result.get("total_frames")
            if isinstance(tf, (int, float)):
                auto_frames += int(tf)
            af = result.get("anomaly_frames")
            if isinstance(af, (int, float)):
                auto_detections += int(af)
    except Exception:  # noqa: BLE001 — never fail /stats
        pass

    stats["active_streams"] = legacy_streams + auto_streams
    stats["total_detections"] = legacy_detections + auto_detections
    stats["total_frames"] = legacy_frames + auto_frames

    return JSONResponse(stats)
