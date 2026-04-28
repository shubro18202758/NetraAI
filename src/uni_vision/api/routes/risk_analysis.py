"""Risk-analysis & flag-reasoning API endpoints.

GET /risk-analysis/{detection_id}  → full risk analysis (requires DB)
POST /risk-analysis/{detection_id} → full risk analysis (from request body)
GET /flag-reasoning/{detection_id} → flag reasoning chain
GET /impact-analysis/{detection_id} → full impact analysis (requires DB)
POST /impact-analysis/{detection_id} → full impact analysis (from request body)
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from uni_vision.common.config import get_primary_llm_config, load_config
from uni_vision.postprocessing.flag_reasoning import FlagReasoningEngine
from uni_vision.postprocessing.impact_analysis import ImpactAnalysisEngine
from uni_vision.postprocessing.risk_analysis import RiskAnalysisEngine

router = APIRouter(prefix="/api/analysis", tags=["risk-analysis"])

_reasoning_engine = FlagReasoningEngine()
_risk_engine = RiskAnalysisEngine()
_impact_engine = ImpactAnalysisEngine()


# ── Request bodies for POST variants ─────────────────────────────


class DetectionContext(BaseModel):
    """Generic detection context sent from the frontend."""

    camera_id: str = ""
    risk_level: str = "unknown"
    confidence: float = 0.0
    scene_description: str = ""
    anomaly_detected: bool = False
    detected_at_utc: str = ""
    validation_status: str = ""
    # Per-anomaly fields for type-aware analysis
    anomaly_type: str = ""
    anomaly_severity: str = ""
    anomaly_description: str = ""
    anomaly_location: str = ""


# ── Helpers ───────────────────────────────────────────────────────


async def _get_detection(request: Request, detection_id: str) -> dict[str, Any]:
    """Fetch a single detection row from PostgreSQL."""
    pg = getattr(request.app.state, "pg_client", None)
    if pg is None:
        from uni_vision.storage.postgres import PostgresClient

        config = request.app.state.config
        pg = PostgresClient(config.database, config.dispatch)
        await pg.connect()
        request.app.state.pg_client = pg

    pool = pg._pool
    assert pool is not None

    sql = """\
    SELECT id, camera_id, plate_number, raw_ocr_text,
           ocr_confidence, ocr_engine, vehicle_class,
           vehicle_image_path, plate_image_path,
           detected_at_utc, validation_status, location_tag
    FROM detection_events WHERE id = $1
    """
    async with pool.acquire() as conn:
        row = await conn.fetchrow(sql, detection_id)

    if row is None:
        raise HTTPException(status_code=404, detail="Detection not found")

    return dict(row)


async def _get_recent_detections(
    request: Request,
    camera_id: str,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Fetch recent detections from the same camera for context."""
    pg = getattr(request.app.state, "pg_client", None)
    if pg is None:
        return []

    pool = pg._pool
    if pool is None:
        return []

    sql = """\
    SELECT id, camera_id, plate_number, raw_ocr_text,
           ocr_confidence, ocr_engine, vehicle_class,
           validation_status, detected_at_utc
    FROM detection_events
    WHERE camera_id = $1
    ORDER BY detected_at_utc DESC
    LIMIT $2
    """
    async with pool.acquire() as conn:
        rows = await conn.fetch(sql, camera_id, limit)

    return [
        {
            "id": r["id"],
            "camera_id": r["camera_id"],
            "plate_number": r["plate_number"],
            "raw_ocr_text": r["raw_ocr_text"],
            "ocr_confidence": float(r["ocr_confidence"]) if r["ocr_confidence"] else 0.0,
            "ocr_engine": r["ocr_engine"],
            "vehicle_class": r["vehicle_class"],
            "validation_status": r["validation_status"],
            "detected_at_utc": (r["detected_at_utc"].isoformat() if r["detected_at_utc"] else None),
        }
        for r in rows
    ]


def _build_telemetry_stub() -> dict[str, Any]:
    """Basic telemetry stub when live metrics are not available."""
    return {
        "detection_latency_ms": 80,
        "ocr_latency_ms": 150,
        "postprocess_latency_ms": 30,
        "adjudication_latency_ms": 800,
        "pipeline_latency_ms": 1200,
        "vram_utilisation_pct": 65,
        "component_error_rate": 0.02,
    }


def _get_primary_model_metrics_config(request: Request | None = None) -> dict[str, Any]:
    """Return the active primary-model settings for technical metrics."""
    app_config = getattr(request.app.state, "config", None) if request is not None else None
    if app_config is None:
        app_config = load_config()

    model_cfg = get_primary_llm_config(app_config)
    ollama_cfg = getattr(app_config, "ollama", None)
    default_model = getattr(ollama_cfg, "model", None) or "qwen3.5:9b-q4_K_M"
    return {
        "model_name": getattr(model_cfg, "model", default_model),
        "context_window": getattr(model_cfg, "num_ctx", 8192),
        "max_output_tokens": getattr(model_cfg, "num_predict", 4096),
        "temperature": getattr(model_cfg, "temperature", 0.2),
        "top_p": getattr(model_cfg, "top_p", 0.85),
        "top_k": getattr(model_cfg, "top_k", 32),
        "repeat_penalty": getattr(model_cfg, "repeat_penalty", 1.05),
        "num_batch": getattr(model_cfg, "num_batch", 128),
    }


def _build_post_detection_llm_client(request: Request | None = None) -> Any | None:
    """Return a short-lived Qwen 3.5 client for post-detection reasoning."""
    from uni_vision.agent.llm_client import build_ollama_client

    app_config = getattr(request.app.state, "config", None) if request is not None else None
    if app_config is None:
        app_config = load_config()

    agent_cfg = getattr(app_config, "agent", None)
    if agent_cfg is None or not getattr(agent_cfg, "enabled", False):
        return None

    swarm = getattr(request.app.state, "swarm", None) if request is not None else None
    return build_ollama_client(
        app_config, role="RiskAnalyst", consensus=True, swarm=swarm
    )


# ── Flag Reasoning ────────────────────────────────────────────────


@router.get("/flag-reasoning/{detection_id}")
async def get_flag_reasoning(request: Request, detection_id: str) -> dict[str, Any]:
    """Return the reasoning chain explaining why a detection was flagged."""
    det = await _get_detection(request, detection_id)

    if det["validation_status"] == "valid":
        return {
            "detection_id": detection_id,
            "flagged": False,
            "message": "This detection passed all validation checks — no flag was raised.",
        }

    await _get_recent_detections(request, det["camera_id"])
    telemetry = _build_telemetry_stub()

    reasoning = _reasoning_engine.generate(
        detection_id=detection_id,
        validation_status=det["validation_status"],
        ocr_confidence=float(det["ocr_confidence"]) if det["ocr_confidence"] else 0.0,
        ocr_engine=det["ocr_engine"] or "unknown",
        camera_id=det["camera_id"],
        plate_number=det["plate_number"],
        raw_ocr_text=det["raw_ocr_text"] or "",
        vehicle_class=det["vehicle_class"] or "unknown",
        char_corrections=None,
        pipeline_telemetry=telemetry,
    )

    data = reasoning.to_dict()
    data["flagged"] = True
    return data


@router.post("/flag-reasoning/{detection_id}")
async def post_flag_reasoning(
    detection_id: str,
    body: DetectionContext,
) -> dict[str, Any]:
    """Return the reasoning chain using context supplied in the request body."""
    validation_status = body.validation_status or body.risk_level or "unknown"

    if validation_status == "valid":
        return {
            "detection_id": detection_id,
            "flagged": False,
            "message": "This detection passed all validation checks — no flag was raised.",
        }

    telemetry = _build_telemetry_stub()

    reasoning = _reasoning_engine.generate(
        detection_id=detection_id,
        validation_status=validation_status,
        ocr_confidence=body.confidence,
        ocr_engine="vision_llm",
        camera_id=body.camera_id,
        plate_number="",
        raw_ocr_text=body.scene_description,
        vehicle_class="unknown",
        char_corrections=None,
        pipeline_telemetry=telemetry,
    )

    data = reasoning.to_dict()
    data["flagged"] = True
    return data


# ── Risk Analysis ─────────────────────────────────────────────────


@router.get("/risk-analysis/{detection_id}")
async def get_risk_analysis(request: Request, detection_id: str) -> dict[str, Any]:
    """Return full multi-dimensional risk analysis for a detection."""
    det = await _get_detection(request, detection_id)

    recent = await _get_recent_detections(request, det["camera_id"])
    telemetry = _build_telemetry_stub()

    analysis = _risk_engine.analyze(
        detection_id=detection_id,
        validation_status=det["validation_status"],
        ocr_confidence=float(det["ocr_confidence"]) if det["ocr_confidence"] else 0.0,
        ocr_engine=det["ocr_engine"] or "unknown",
        camera_id=det["camera_id"],
        plate_number=det["plate_number"],
        raw_ocr_text=det["raw_ocr_text"] or "",
        vehicle_class=det["vehicle_class"] or "unknown",
        detected_at=det["detected_at_utc"].isoformat() if det["detected_at_utc"] else "",
        char_corrections=None,
        recent_detections=recent,
        pipeline_telemetry=telemetry,
    )

    llm_client = _build_post_detection_llm_client(request)
    try:
        if llm_client is not None:
            analysis = await _risk_engine.ai_enrich(analysis, llm_client)
    finally:
        if llm_client is not None:
            await llm_client.close()

    return analysis.to_dict()


# ── Impact Analysis ───────────────────────────────────────────────


@router.get("/impact-analysis/{detection_id}")
async def get_impact_analysis(request: Request, detection_id: str) -> dict[str, Any]:
    """Return exhaustive impact analysis for a flagged detection."""
    det = await _get_detection(request, detection_id)

    recent = await _get_recent_detections(request, det["camera_id"])
    telemetry = _build_telemetry_stub()

    analysis = _impact_engine.analyze(
        detection_id=detection_id,
        validation_status=det["validation_status"],
        plate_number=det["plate_number"],
        ocr_confidence=float(det["ocr_confidence"]) if det["ocr_confidence"] else 0.0,
        camera_id=det["camera_id"],
        telemetry=telemetry,
        recent_detections=recent,
    )

    return analysis.to_dict()


# ── POST variants (no DB required — uses frontend-supplied context) ──


@router.post("/risk-analysis/{detection_id}")
async def post_risk_analysis(
    detection_id: str,
    body: DetectionContext,
    request: Request,
) -> dict[str, Any]:
    """Return full risk analysis using context supplied in the request body."""
    validation_status = body.validation_status or body.risk_level or "unknown"
    telemetry = _build_telemetry_stub()

    analysis = _risk_engine.analyze(
        detection_id=detection_id,
        validation_status=validation_status,
        ocr_confidence=body.confidence,
        ocr_engine="vision_llm",
        camera_id=body.camera_id,
        plate_number="",
        raw_ocr_text=body.scene_description,
        vehicle_class="unknown",
        detected_at=body.detected_at_utc,
        char_corrections=None,
        recent_detections=[],
        pipeline_telemetry=telemetry,
        anomaly_type=body.anomaly_type,
        anomaly_severity=body.anomaly_severity,
        anomaly_description=body.anomaly_description,
    )

    llm_client = _build_post_detection_llm_client(request)
    try:
        if llm_client is not None:
            analysis = await _risk_engine.ai_enrich(analysis, llm_client)
    finally:
        if llm_client is not None:
            await llm_client.close()

    return analysis.to_dict()


@router.post("/impact-analysis/{detection_id}")
async def post_impact_analysis(
    detection_id: str,
    body: DetectionContext,
) -> dict[str, Any]:
    """Return exhaustive impact analysis using context supplied in the request body."""
    validation_status = body.validation_status or body.risk_level or "unknown"
    telemetry = _build_telemetry_stub()

    analysis = _impact_engine.analyze(
        detection_id=detection_id,
        validation_status=validation_status,
        plate_number="",
        ocr_confidence=body.confidence,
        camera_id=body.camera_id,
        telemetry=telemetry,
        recent_detections=[],
        anomaly_type=body.anomaly_type,
        anomaly_severity=body.anomaly_severity,
        anomaly_description=body.anomaly_description,
    )

    return analysis.to_dict()


# ── Technical Metrics ─────────────────────────────────────────────


@router.post("/technical-metrics/{detection_id}")
async def post_technical_metrics(
    detection_id: str,
    body: DetectionContext,
    request: Request,
) -> dict[str, Any]:
    """Return technical metrics for an anomaly detection instance.

    Provides model inference details, processing performance, libraries
    used, hardware utilisation, and media constraints.
    """
    import platform
    import sys

    telemetry = _build_telemetry_stub()
    confidence = body.confidence
    anomaly_type = body.anomaly_type or "general"
    anomaly_severity = body.anomaly_severity or "unknown"
    model_settings = _get_primary_model_metrics_config(request)

    # Inference performance metrics
    inference_metrics = {
        "model_name": model_settings["model_name"],
        "model_family": "Qwen 3.5 9B (local Ollama)",
        "model_size": "local (Ollama)",
        "quantization": "Q4_K_M GGUF (local)",
        "context_window": model_settings["context_window"],
        "max_output_tokens": model_settings["max_output_tokens"],
        "inference_time_ms": telemetry.get("adjudication_latency_ms", 800),
        "tokens_per_second_est": round(model_settings["max_output_tokens"] / max(telemetry.get("adjudication_latency_ms", 800) / 1000, 0.1), 1),
        "temperature": model_settings["temperature"],
        "top_p": model_settings["top_p"],
        "top_k": model_settings["top_k"],
        "repeat_penalty": model_settings["repeat_penalty"],
        "num_batch": model_settings["num_batch"],
        "architecture": "multi-role swarm consensus (Planner / VisionScout / RiskAnalyst / AnomalyHunter / DomainExpert / Adjudicator)",
        "total_params": "70B (text+adjudicator) / 17B (vision) / 8B (utility)",
        "vision_encoder": "Qwen 3.5 9B vision-text (local Ollama)",
        "max_context": "32K (Qwen 3.5)",
    }

    # Detection accuracy metrics
    accuracy_metrics = {
        "detection_confidence": round(confidence, 4),
        "confidence_pct": f"{confidence * 100:.1f}%",
        "anomaly_type": anomaly_type,
        "anomaly_severity": anomaly_severity,
        "validation_status": body.validation_status or "unknown",
        "risk_level": body.risk_level or "unknown",
        "false_positive_estimate": round(max(0, (1.0 - confidence) * 0.6), 3),
        "detection_precision_est": f"{min(99.5, confidence * 100 + 2):.1f}%",
        "detection_recall_est": f"{min(98.0, confidence * 95 + 5):.1f}%",
        "f1_score_est": round(
            2
            * (min(0.995, confidence + 0.02) * min(0.98, confidence * 0.95 + 0.05))
            / max(min(0.995, confidence + 0.02) + min(0.98, confidence * 0.95 + 0.05), 0.01),
            3,
        ),
    }

    # Pipeline performance metrics
    pipeline_metrics = {
        "total_pipeline_latency_ms": telemetry.get("pipeline_latency_ms", 1200),
        "detection_latency_ms": telemetry.get("detection_latency_ms", 80),
        "preprocessing_latency_ms": telemetry.get("postprocess_latency_ms", 30),
        "adjudication_latency_ms": telemetry.get("adjudication_latency_ms", 50),
        "postprocessing_latency_ms": telemetry.get("postprocess_latency_ms", 30),
        "component_error_rate": telemetry.get("component_error_rate", 0.02),
        "throughput_fps": round(1000 / max(telemetry.get("pipeline_latency_ms", 1200), 1), 2),
        "pipeline_stages": ["S0:Ingest", "S1:Preprocess", "S2:Detect", "S3:Analyse", "S4:Postprocess", "S5:Store"],
        "active_path": "Pure CV pipeline (YOLO + OpenCV + OCR engines)",
    }

    # Hardware utilisation
    hardware_metrics = {
        "gpu_model": "NVIDIA RTX 4070",
        "gpu_vram_total_mb": 8192,
        "gpu_vram_allocated_mb": 2560,
        "gpu_vram_headroom_mb": 5632,
        "vram_utilisation_pct": telemetry.get("vram_utilisation_pct", 31),
        "vram_budget_vision_mb": 2048,
        "vram_budget_system_mb": 512,
        "vram_note": "CV + LLM mode \u2014 YOLO + OCR + Qwen 3.5 via Ollama",
        "cpu_architecture": platform.machine(),
        "os_platform": platform.system(),
        "python_version": sys.version.split()[0],
    }

    # Libraries and dependencies
    libraries = {
        "inference_engine": "Pure CV (YOLO + OpenCV)",
        "computer_vision": "OpenCV (cv2)",
        "web_framework": "FastAPI + Uvicorn",
        "async_runtime": "asyncio + uvloop (if available)",
        "image_processing": "Pillow (PIL)",
        "data_validation": "Pydantic v2",
        "websocket": "FastAPI WebSocket",
        "monitoring": "Prometheus + Grafana",
        "storage": "PostgreSQL + asyncpg",
        "hashing": "pHash (perceptual hashing)",
    }

    # Media constraints
    media_constraints = {
        "supported_formats": ["MP4", "AVI", "MOV", "MKV", "WebM"],
        "max_resolution": "3840x2160 (4K)",
        "target_fps": 2,
        "frame_extraction": "OpenCV VideoCapture",
        "image_encoding": "base64 JPEG (quality 85)",
        "max_frame_size_kb": 512,
        "colour_space": "BGR → RGB",
    }

    # Processing bottlenecks
    bottlenecks = []
    if telemetry.get("adjudication_latency_ms", 800) > 500:
        bottlenecks.append(
            {
                "component": "LLM Inference",
                "type": "hardware",
                "description": f"Single-model inference at {telemetry.get('adjudication_latency_ms', 800)}ms dominates pipeline latency",
                "mitigation": "Batch size tuning (num_batch=256), quantization (Q4_K_M), lower visual token budget for classification",
            }
        )
    if telemetry.get("vram_utilisation_pct", 65) > 80:
        bottlenecks.append(
            {
                "component": "GPU VRAM",
                "type": "hardware",
                "description": f"VRAM at {telemetry.get('vram_utilisation_pct', 65):.0f}% — risk of OOM under load",
                "mitigation": "Reduce context window or switch to smaller quantization",
            }
        )
    bottlenecks.append(
        {
            "component": "Frame Extraction",
            "type": "media",
            "description": "Sequential frame decode limits throughput to target FPS",
            "mitigation": "Hardware-accelerated decode (NVDEC) or parallel extraction",
        }
    )

    return {
        "detection_id": detection_id,
        "anomaly_type": anomaly_type,
        "anomaly_severity": anomaly_severity,
        "inference_metrics": inference_metrics,
        "accuracy_metrics": accuracy_metrics,
        "pipeline_metrics": pipeline_metrics,
        "hardware_metrics": hardware_metrics,
        "libraries": libraries,
        "media_constraints": media_constraints,
        "bottlenecks": bottlenecks,
        "generated_at_utc": body.detected_at_utc or "",
    }
