"""Main asynchronous pipeline loop — spec §3, §6, §7.

Implements the S0→S5 sequential processing chain with:
  * Two-layer bounded queue architecture (stream queues + inference queue)
  * Single-consumer GPU inference (sequential exclusivity — P3)
  * Pure CV detection, OCR, and validation (no LLM)
  * Adaptive FPS throttling on queue backpressure (§6.4)
  * Graceful degradation via OffloadMode awareness (§7.2)
  * Structured observability for every stage

This module is the application entry-point (``main``).
"""

from __future__ import annotations

import asyncio
import contextlib
import signal
import time

# Type-only import to avoid circular dependency at runtime
from typing import TYPE_CHECKING

import structlog

from uni_vision.common.config import AppConfig, load_config
from uni_vision.common.exceptions import (
    UniVisionError,
)
from uni_vision.common.logging import configure_logging
from uni_vision.contracts.dtos import (
    DetectionRecord,
    FramePacket,
)
from uni_vision.monitoring.metrics import (
    DETECTIONS_TOTAL,
    FRAMES_DROPPED,
    INFERENCE_QUEUE_DEPTH,
    PIPELINE_LATENCY,
    STAGE_LATENCY,
)
from uni_vision.monitoring.profiler import (
    PipelineTelemetryHook,
    set_profiling_enabled,
)
from uni_vision.monitoring.vram_budget import validate_budget
from uni_vision.orchestrator.pipeline_events import pipeline_broadcaster

if TYPE_CHECKING:
    from uni_vision.manager.agent import ManagerAgent
    from uni_vision.monitoring.vram_monitor import VRAMMonitor
    from uni_vision.orchestrator.graph_engine import GraphEngine

log = structlog.get_logger()


async def _emit_per_anomaly_flags(
    frame_id: str,
    camera_id: str,
    analysis_dict: dict,
    validation_status: str,
) -> int:
    """Emit one ``flag_raised`` per anomaly for real-time streaming.

    Each anomaly in the analysis gets its own WebSocket event with a
    unique ``anomaly_id`` and anomaly-specific metadata so the
    frontend can render them individually as they arrive.

    Returns the number of flags emitted.
    """
    anomalies = analysis_dict.get("anomalies", [])
    if not anomalies:
        # anomaly_detected was True but no structured anomalies list —
        # emit a single generic flag
        DETECTIONS_TOTAL.labels(camera_id=camera_id).inc()
        await pipeline_broadcaster.emit_flag_raised(
            frame_id=frame_id,
            camera_id=camera_id,
            detection=analysis_dict,
            validation_status=validation_status,
        )
        return 1

    count = 0
    for idx, anomaly in enumerate(anomalies):
        if not isinstance(anomaly, dict):
            anomaly = {"description": str(anomaly)}

        anomaly_id = f"{frame_id}_anomaly_{idx}"

        per_anomaly_detection = {
            **analysis_dict,
            "anomaly_id": anomaly_id,
            "anomaly_index": idx,
            "anomaly_type": anomaly.get("type", "unknown"),
            "anomaly_severity": anomaly.get("severity", "medium"),
            "anomaly_description": anomaly.get("description", ""),
            "anomaly_location": anomaly.get("location", ""),
            "current_anomaly": anomaly,
            "total_anomalies": len(anomalies),
        }

        DETECTIONS_TOTAL.labels(camera_id=camera_id).inc()
        await pipeline_broadcaster.emit_flag_raised(
            frame_id=frame_id,
            camera_id=camera_id,
            detection=per_anomaly_detection,
            validation_status=validation_status,
        )
        count += 1

    return count


# ── Post-Detection Swarm Reasoning Chain ─────────────────────────

_post_detection_lock = asyncio.Lock()


async def _run_post_detection_reasoning(
    analysis_dict: dict,
    app_config: "AppConfig | None" = None,
) -> dict:
    """Run the 3-engine post-detection reasoning chain on structured outputs.

    1. **FlagReasoningEngine** — deterministic chain-of-thought for each flag.
    2. **RiskAnalysisEngine.analyze** — rule-based multi-dimensional risk.
    3. **RiskAnalysisEngine.ai_enrich** — Qwen 3.5 deeper reasoning (async).
    4. **ImpactAnalysisEngine.analyze** — cascading impact assessment.

    All engines operate on *structured detection data only* — no raw frames
    are sent to the LLM.  This preserves the runtime AI boundary.

    Returns the mutated *analysis_dict* with populated ``chain_of_thought``,
    ``risk_analysis``, and ``impact_analysis`` fields.
    """
    from uni_vision.postprocessing.flag_reasoning import FlagReasoningEngine
    from uni_vision.postprocessing.impact_analysis import ImpactAnalysisEngine
    from uni_vision.postprocessing.risk_analysis import RiskAnalysisEngine

    t0 = time.perf_counter()

    camera_id = str(analysis_dict.get("camera_id", ""))
    frame_id = str(analysis_dict.get("frame_id", ""))
    risk_level = str(analysis_dict.get("risk_level", "medium"))
    confidence = float(analysis_dict.get("confidence", 0.5))
    anomalies = analysis_dict.get("anomalies", [])

    # ── 1) Flag reasoning (deterministic, instant) ───────────────
    reasoning_engine = FlagReasoningEngine()
    cot_parts: list[str] = []
    for idx, anomaly in enumerate(anomalies):
        if not isinstance(anomaly, dict):
            anomaly = {"description": str(anomaly)}
        try:
            reasoning = reasoning_engine.generate(
                detection_id=f"{frame_id}_anomaly_{idx}",
                validation_status=anomaly.get("severity", risk_level),
                plate_number="",
                raw_ocr_text="",
                ocr_confidence=confidence,
                ocr_engine="pipeline",
                vehicle_class="unknown",
                camera_id=camera_id,
            )
            cot_parts.append(
                f"[Anomaly {idx}] {anomaly.get('description', 'unknown')}: "
                + " → ".join(reasoning.reasoning_chain[:5])
            )
        except Exception as exc:
            log.warning("post_detection_flag_reasoning_error", anomaly_idx=idx, err=str(exc))
            cot_parts.append(f"[Anomaly {idx}] reasoning unavailable: {exc}")

    analysis_dict["chain_of_thought"] = "\n".join(cot_parts) if cot_parts else ""

    # ── 2) Risk analysis (deterministic + optional AI enrich) ────
    risk_engine = RiskAnalysisEngine()
    primary_anomaly = anomalies[0] if anomalies and isinstance(anomalies[0], dict) else {}
    try:
        risk_result = risk_engine.analyze(
            detection_id=frame_id,
            validation_status=risk_level,
            ocr_confidence=confidence,
            ocr_engine="pipeline",
            camera_id=camera_id,
            plate_number="",
            raw_ocr_text="",
            vehicle_class="unknown",
            detected_at=str(analysis_dict.get("timestamp_utc", "")),
            anomaly_type=primary_anomaly.get("type", ""),
            anomaly_severity=primary_anomaly.get("severity", ""),
            anomaly_description=primary_anomaly.get("description", ""),
        )
        analysis_dict["risk_analysis"] = risk_result.summary
        analysis_dict["risk_level"] = risk_result.overall_risk_level

        # Optionally enrich with Qwen 3.5 (async, non-blocking)
        try:
            from uni_vision.agent.llm_client import build_ollama_client

            if app_config is None:
                from uni_vision.common.config import load_config as _lc
                app_config = _lc()
            agent_cfg = getattr(app_config, "agent", None)
            if agent_cfg and getattr(agent_cfg, "enabled", False):
                async with _post_detection_lock:
                    llm = build_ollama_client(app_config)
                    if llm:
                        risk_result = await risk_engine.ai_enrich(risk_result, llm)
                        analysis_dict["risk_analysis"] = risk_result.summary
        except Exception as exc:
            log.warning("post_detection_ai_enrich_error", err=str(exc))
    except Exception as exc:
        log.warning("post_detection_risk_analysis_error", err=str(exc))
        analysis_dict["risk_analysis"] = f"Risk analysis error: {exc}"

    # ── 3) Impact analysis (deterministic) ───────────────────────
    impact_engine = ImpactAnalysisEngine()
    try:
        impact_result = impact_engine.analyze(
            detection_id=frame_id,
            validation_status=risk_level,
            plate_number="",
            ocr_confidence=confidence,
            camera_id=camera_id,
            telemetry={},
            recent_detections=[],
            anomaly_type=primary_anomaly.get("type", ""),
            anomaly_severity=primary_anomaly.get("severity", ""),
            anomaly_description=primary_anomaly.get("description", ""),
        )
        analysis_dict["impact_analysis"] = impact_result.summary
    except Exception as exc:
        log.warning("post_detection_impact_analysis_error", err=str(exc))
        analysis_dict["impact_analysis"] = f"Impact analysis error: {exc}"

    elapsed = (time.perf_counter() - t0) * 1000
    log.info(
        "post_detection_reasoning_complete",
        frame_id=frame_id,
        camera_id=camera_id,
        cot_lines=len(cot_parts),
        risk_level=analysis_dict.get("risk_level"),
        elapsed_ms=round(elapsed, 1),
    )

    return analysis_dict


class Pipeline:
    """Asynchronous pipeline controller.

    All stage dependencies are injected via protocol-typed references
    (see ``contracts/``).  Concrete implementations are wired in
    ``orchestrator/container.py`` — this class knows nothing about
    YOLOv8, Ollama, or PostgreSQL directly.

    Parameters follow the contract interfaces; type hints are omitted
    here to avoid circular imports at module level.  The container
    enforces type safety through ``runtime_checkable`` Protocol checks.
    """

    def __init__(
        self,
        *,
        config: AppConfig,
        vram_monitor: VRAMMonitor,
        # Protocol-typed stage references (injected by container)
        vehicle_detector: object,
        plate_detector: object,
        straightener: object,
        enhancer: object,
        ocr_strategy: object,
        validator: object,
        dispatcher: object,
        # Manager Agent for dynamic pipeline composition (optional)
        manager_agent: ManagerAgent | None = None,
        # Graph engine for executing user-composed graphs (optional)
        graph_engine: GraphEngine | None = None,
    ) -> None:
        self._config = config
        self._vram_monitor = vram_monitor

        self._vehicle_detector = vehicle_detector
        self._plate_detector = plate_detector
        self._straightener = straightener
        self._enhancer = enhancer
        self._ocr_strategy = ocr_strategy
        self._validator = validator
        self._dispatcher = dispatcher
        self._manager_agent = manager_agent
        self._graph_engine = graph_engine

        # Expose the job lifecycle manager for API routes
        self._job_lifecycle = None
        if manager_agent is not None:
            self._job_lifecycle = getattr(manager_agent, "_exposed_job_lifecycle", None)
            # Also expose through the standard attribute
            if self._job_lifecycle is None:
                self._job_lifecycle = getattr(manager_agent, "_job_lifecycle", None)

        # Layer 2 — single-consumer inference queue (spec §6.3)
        self._inference_queue: asyncio.Queue[FramePacket] = asyncio.Queue(
            maxsize=config.pipeline.inference_queue_maxsize,
        )
        self._high_water = config.pipeline.inference_queue_high_water
        self._low_water = config.pipeline.inference_queue_low_water

        self._shutting_down = False
        self._throttled = False

        # Profiling & telemetry (§7.3, §12)
        self._telemetry = PipelineTelemetryHook(
            device_index=config.hardware.cuda_device_index,
        )

    # ── Public lifecycle ──────────────────────────────────────────

    async def start(self) -> None:
        """Warm up models, start the VRAM monitor, and begin processing."""
        log.info("pipeline_starting")

        # Initialise profiling subsystem from config
        set_profiling_enabled(self._config.profiling.enabled)

        # Validate VRAM budget before allocating any GPU memory
        if self._config.profiling.validate_vram_budget_on_start:
            budget = validate_budget()
            log.info(
                "vram_budget_validated",
                total_mb=budget.total_allocated_mb,
                headroom_mb=budget.headroom_mb,
            )

        # Warm up vision models (loads weights onto GPU Region C)
        await self._warmup_models()

        # Start VRAM telemetry as a background task
        asyncio.create_task(self._vram_monitor.run())

        # Start the single inference consumer
        asyncio.create_task(self._inference_consumer())

        log.info("pipeline_ready")

    async def enqueue_frame(self, frame: FramePacket) -> bool:
        """Submit a frame to the inference queue (called by stream dispatchers).

        Returns ``True`` if the frame was accepted, ``False`` if dropped
        due to backpressure.
        """
        # Adaptive throttle check — spec §6.4
        depth = self._inference_queue.qsize()
        INFERENCE_QUEUE_DEPTH.set(depth)

        if depth >= self._high_water and not self._throttled:
            self._throttled = True
            log.warning("throttle_engaged", queue_depth=depth)

        if self._inference_queue.full():
            FRAMES_DROPPED.labels(camera_id=frame.camera_id).inc()
            log.debug("frame_dropped", camera_id=frame.camera_id, queue_depth=depth)
            return False

        await self._inference_queue.put(frame)
        return True

    async def shutdown(self) -> None:
        """Initiate graceful shutdown — drain queue, release resources."""
        self._shutting_down = True
        log.info("pipeline_shutdown_initiated")

        await self._vram_monitor.shutdown()

        # Drain remaining items with a timeout
        try:
            await asyncio.wait_for(self._inference_queue.join(), timeout=30.0)
        except asyncio.TimeoutError:
            log.warning("pipeline_drain_timeout", remaining=self._inference_queue.qsize())

        await self._release_models()
        log.info("pipeline_shutdown_complete")

    # ── Inference consumer ────────────────────────────────────────

    async def _inference_consumer(self) -> None:
        """Single-consumer loop — processes one detection event at a time.

        Sequential execution ensures GPU single-tenancy (P3).
        """
        log.info("inference_consumer_started")
        while not self._shutting_down:
            try:
                frame = await asyncio.wait_for(self._inference_queue.get(), timeout=1.0)
            except asyncio.TimeoutError:
                continue

            # Un-throttle when queue drains below low-water mark
            depth = self._inference_queue.qsize()
            INFERENCE_QUEUE_DEPTH.set(depth)
            if depth <= self._low_water and self._throttled:
                self._throttled = False
                log.info("throttle_released", queue_depth=depth)

            t0 = time.perf_counter()
            try:
                # Assign a unique frame ID for pipeline visibility tracking
                _frame_id = pipeline_broadcaster.generate_frame_id()
                log.info(
                    "consumer_processing_frame",
                    frame_id=_frame_id,
                    camera_id=frame.camera_id,
                    queue_depth=depth,
                )
                await pipeline_broadcaster.emit_frame_accepted(
                    frame_id=_frame_id,
                    camera_id=frame.camera_id,
                    frame_index=getattr(frame, "frame_index", 0),
                    queue_depth=depth,
                    image=frame.image,
                )

                # Route frame: deployed graph > dynamic (Manager Agent) > static
                if self._graph_engine is not None and self._graph_engine.has_graph():
                    await self._process_event_graph(frame, _frame_id)
                elif self._manager_agent is not None:
                    await self._process_event_dynamic(frame, _frame_id)
                else:
                    await self._process_event(frame, _frame_id)
            except UniVisionError as exc:
                log.error(
                    "pipeline_event_error",
                    error=str(exc),
                    camera_id=frame.camera_id,
                    exc_info=True,
                )
            except Exception as exc:
                log.error(
                    "pipeline_event_unexpected_error",
                    error=str(exc),
                    error_type=type(exc).__name__,
                    camera_id=frame.camera_id,
                    exc_info=True,
                )
            finally:
                elapsed = time.perf_counter() - t0
                PIPELINE_LATENCY.observe(elapsed)
                self._telemetry.end_event(elapsed_ms=elapsed * 1000.0)
                self._inference_queue.task_done()
        log.info("inference_consumer_stopped")

    # ── Per-event processing — Pure CV Detection ────────────────────

    async def _process_event(self, frame: FramePacket, frame_id: str = "unknown") -> None:
        """Execute the CV detection pipeline for a single frame.

        Uses vehicle detection, plate detection, OCR, and validation
        — no LLM involved at any stage.
        """
        from dataclasses import asdict

        from uni_vision.orchestrator.pipeline_events import _draw_bounding_boxes

        camera_id = frame.camera_id
        self._telemetry.begin_event(camera_id=camera_id)
        pipeline_start = time.perf_counter()

        # S1 — Preprocessing
        await pipeline_broadcaster.emit_stage_started(frame_id, camera_id, "S1_preprocess")
        t = time.perf_counter()
        processed_image = frame.image
        try:
            processed_image = self._enhancer.process(frame.image)  # type: ignore[union-attr]
        except Exception:
            processed_image = frame.image  # use original on failure
        s1_ms = (time.perf_counter() - t) * 1000
        STAGE_LATENCY.labels(stage="S1_preprocess").observe(s1_ms / 1000)
        await pipeline_broadcaster.emit_model_activity(
            frame_id, camera_id, "ImageEnhancer", "preprocess_complete",
            {"enhanced": processed_image is not frame.image, "latency_ms": round(s1_ms, 1)},
            stage_id="S1_preprocess",
        )
        await pipeline_broadcaster.emit_stage_completed(
            frame_id,
            camera_id,
            "S1_preprocess",
            s1_ms,
            details={"enhanced": processed_image is not frame.image},
            image=processed_image,
        )

        # S2 — Vehicle & Object Detection
        await pipeline_broadcaster.emit_stage_started(frame_id, camera_id, "S2_scene_analysis")
        t = time.perf_counter()
        vehicle_boxes: list = []
        plate_boxes: list = []
        try:
            vehicle_boxes = self._vehicle_detector.detect(processed_image)  # type: ignore[union-attr]
        except Exception as exc:
            log.warning("vehicle_detection_failed camera=%s error=%s", camera_id, exc)
        vdet_ms = (time.perf_counter() - t) * 1000
        # Emit model activity for vehicle detection
        vehicle_box_dicts = [
            {"x1": b.x1, "y1": b.y1, "x2": b.x2, "y2": b.y2,
             "confidence": round(b.confidence, 3), "class_name": b.class_name}
            for b in vehicle_boxes
        ]
        await pipeline_broadcaster.emit_model_activity(
            frame_id, camera_id, "YOLOv8-Vehicle", "detection_complete",
            {"count": len(vehicle_boxes), "latency_ms": round(vdet_ms, 1),
             "detections": vehicle_box_dicts},
            stage_id="S2_scene_analysis",
        )
        try:
            plate_boxes = self._plate_detector.detect(processed_image, vehicle_boxes)  # type: ignore[union-attr]
        except Exception as exc:
            log.warning("plate_detection_failed camera=%s error=%s", camera_id, exc)
        s2_ms = (time.perf_counter() - t) * 1000
        plate_box_dicts = [
            {"x1": b.x1, "y1": b.y1, "x2": b.x2, "y2": b.y2,
             "confidence": round(b.confidence, 3), "class_name": b.class_name}
            for b in plate_boxes
        ]
        await pipeline_broadcaster.emit_model_activity(
            frame_id, camera_id, "YOLOv8-Plate", "detection_complete",
            {"count": len(plate_boxes), "latency_ms": round(s2_ms - vdet_ms, 1),
             "detections": plate_box_dicts},
            stage_id="S2_scene_analysis",
        )
        STAGE_LATENCY.labels(stage="S2_scene_analysis").observe(s2_ms / 1000)
        # Draw bounding boxes on frame for annotated thumbnail
        annotated_s2 = _draw_bounding_boxes(
            processed_image, vehicle_box_dicts + plate_box_dicts,
        )
        await pipeline_broadcaster.emit_stage_completed(
            frame_id,
            camera_id,
            "S2_scene_analysis",
            s2_ms,
            details={
                "vehicles_count": len(vehicle_boxes),
                "plates_count": len(plate_boxes),
                "vehicles": vehicle_box_dicts,
                "plates": plate_box_dicts,
            },
            image=annotated_s2,
        )

        # S3 — OCR / Text Extraction
        await pipeline_broadcaster.emit_stage_started(frame_id, camera_id, "S3_anomaly_detection")
        t = time.perf_counter()
        ocr_results: list = []
        for i, pbox in enumerate(plate_boxes):
            try:
                crop = self._straightener.deskew(processed_image, pbox)  # type: ignore[union-attr]
                crop = self._enhancer.process(crop)  # type: ignore[union-attr]
                ocr_text = await self._ocr_strategy.extract(crop, pbox)  # type: ignore[union-attr]
                ocr_results.append(ocr_text)
                await pipeline_broadcaster.emit_model_activity(
                    frame_id, camera_id, "OCR-Engine", "text_extracted",
                    {"plate_index": i, "text": ocr_text.plate_text,
                     "raw_text": ocr_text.raw_text,
                     "confidence": round(ocr_text.confidence, 3),
                     "engine": ocr_text.engine,
                     "status": ocr_text.status.value if hasattr(ocr_text.status, 'value') else str(ocr_text.status)},
                    stage_id="S3_anomaly_detection",
                )
            except Exception as exc:
                log.warning("ocr_extraction_failed camera=%s error=%s", camera_id, exc)
        s3_ms = (time.perf_counter() - t) * 1000
        STAGE_LATENCY.labels(stage="S3_anomaly_detection").observe(s3_ms / 1000)
        ocr_result_dicts = [
            {"plate_text": r.plate_text, "raw_text": r.raw_text,
             "confidence": round(r.confidence, 3), "engine": r.engine,
             "status": r.status.value if hasattr(r.status, 'value') else str(r.status)}
            for r in ocr_results
        ]
        await pipeline_broadcaster.emit_stage_completed(
            frame_id,
            camera_id,
            "S3_anomaly_detection",
            s3_ms,
            details={
                "ocr_results_count": len(ocr_results),
                "ocr_results": ocr_result_dicts,
            },
            image=annotated_s2,
        )

        # S4 — Validation & Adjudication
        await pipeline_broadcaster.emit_stage_started(frame_id, camera_id, "S4_deep_analysis")
        t = time.perf_counter()
        validated_records: list = []
        for i, ocr_result in enumerate(ocr_results):
            try:
                validated = await self._validator.validate(ocr_result)  # type: ignore[union-attr]
                validated_records.append(validated)
                await pipeline_broadcaster.emit_model_activity(
                    frame_id, camera_id, "Validator", "validation_complete",
                    {"plate_index": i,
                     "plate_text": validated.plate_text,
                     "raw_ocr_text": validated.raw_ocr_text,
                     "confidence": round(validated.confidence, 3),
                     "status": validated.validation_status.value if hasattr(validated.validation_status, 'value') else str(validated.validation_status),
                     "corrections": validated.char_corrections if hasattr(validated, 'char_corrections') else {}},
                    stage_id="S4_deep_analysis",
                )
            except Exception as exc:
                log.warning("validation_failed camera=%s error=%s", camera_id, exc)
        s4_ms = (time.perf_counter() - t) * 1000
        STAGE_LATENCY.labels(stage="S4_deep_analysis").observe(s4_ms / 1000)
        validation_dicts = [
            {"plate_text": r.plate_text, "raw_ocr_text": r.raw_ocr_text,
             "confidence": round(r.confidence, 3),
             "status": r.validation_status.value if hasattr(r.validation_status, 'value') else str(r.validation_status),
             "corrections": r.char_corrections if hasattr(r, 'char_corrections') else {}}
            for r in validated_records
        ]
        await pipeline_broadcaster.emit_stage_completed(
            frame_id,
            camera_id,
            "S4_deep_analysis",
            s4_ms,
            details={
                "validated_count": len(validated_records),
                "validations": validation_dicts,
            },
        )

        # S5 — Results & Dispatch
        await pipeline_broadcaster.emit_stage_started(frame_id, camera_id, "S5_results")
        t = time.perf_counter()

        flag_count = 0
        dispatched_records: list[dict] = []
        for record in validated_records:
            try:
                await self._dispatcher.dispatch(record)  # type: ignore[union-attr]
                DETECTIONS_TOTAL.labels(camera_id=camera_id).inc()
                flag_count += 1
                dispatched_records.append({
                    "plate_text": record.plate_text,
                    "status": record.validation_status.value if hasattr(record.validation_status, 'value') else str(record.validation_status),
                })
                await pipeline_broadcaster.emit_model_activity(
                    frame_id, camera_id, "Dispatcher", "record_dispatched",
                    {"plate_text": record.plate_text,
                     "status": record.validation_status.value if hasattr(record.validation_status, 'value') else str(record.validation_status)},
                    stage_id="S5_results",
                )
            except Exception as exc:
                log.warning("dispatch_failed camera=%s error=%s", camera_id, exc)

        s5_ms = (time.perf_counter() - t) * 1000
        STAGE_LATENCY.labels(stage="S5_results").observe(s5_ms / 1000)
        await pipeline_broadcaster.emit_stage_completed(
            frame_id,
            camera_id,
            "S5_results",
            s5_ms,
            details={
                "dispatched_count": flag_count,
                "dispatched": dispatched_records,
            },
            image=frame.image,
        )

        total_ms = (time.perf_counter() - pipeline_start) * 1000
        await pipeline_broadcaster.emit_pipeline_complete(
            frame_id,
            camera_id,
            total_ms,
            flag_count,
        )

        log.info(
            "detection_complete",
            camera_id=camera_id,
            frame_id=frame_id,
            vehicles=len(vehicle_boxes),
            plates=len(plate_boxes),
            ocr_results=len(ocr_results),
            dispatched=flag_count,
            total_ms=round(total_ms, 1),
        )

    # ── OCR invocation with circuit-breaker fallback ──────────────

    async def _invoke_ocr(self, plate_image: object, context: object) -> object:
        """Delegate to the OCR strategy (handles primary/fallback routing)."""
        return await self._ocr_strategy.extract(plate_image, context)  # type: ignore[union-attr]

    # ── Heuristic anomaly detection (fallback for no CV models) ──

    @staticmethod
    def _heuristic_anomaly_detection(image: "np.ndarray") -> dict:
        """Lightweight fire/smoke/hazard detection via color statistics.

        This runs when no CV components are loaded — uses pure numpy
        analysis of colour channels, brightness, and contrast to
        detect obvious visual anomalies like fire and smoke.
        Returns a dict compatible with ``_dispatch_dynamic_results``.
        """
        import numpy as np

        anomalies: list[dict] = []
        detections: list[dict] = []
        h, w = image.shape[:2]
        image_f = image.astype(np.float32)
        mean_bgr = np.mean(image_f, axis=(0, 1))
        brightness = float(np.mean(image_f))
        fire_pct = 0.0
        hot_pct = 0.0
        smoke_conf = 0.0
        p95_red = 0.0
        p90_intensity = 0.0

        telemetry: dict[str, float | str] = {
            "mean_b": round(float(mean_bgr[0]), 1) if len(mean_bgr) > 0 else 0.0,
            "mean_g": round(float(mean_bgr[1]), 1) if len(mean_bgr) > 1 else 0.0,
            "mean_r": round(float(mean_bgr[2]), 1) if len(mean_bgr) > 2 else 0.0,
            "brightness": round(brightness, 1),
        }

        if len(mean_bgr) >= 3:
            b = image_f[:, :, 0]
            g = image_f[:, :, 1]
            r = image_f[:, :, 2]
            intensity = (r + g + b) / 3.0
            red_spread = r - np.maximum(g, b)

            hot_mask = (
                (r > 150)
                & (g > 70)
                & (r > g * 1.03)
                & (g > b * 1.08)
                & (red_spread > 30)
            )
            warm_mask = (
                (r > 105)
                & (g > 40)
                & (r > b * 1.25)
                & (red_spread > 35)
                & (intensity > 55)
            )
            ember_mask = (
                (r > 170)
                & (intensity > 80)
                & (r > intensity * 1.18)
            )
            fire_like_mask = hot_mask | warm_mask | ember_mask

            fire_pct = float(np.count_nonzero(fire_like_mask)) / (h * w) * 100
            hot_pct = float(np.count_nonzero(hot_mask)) / (h * w) * 100
            p95_red = float(np.percentile(r, 95))
            p90_intensity = float(np.percentile(intensity, 90))

            telemetry.update(
                {
                    "fire_pct": round(fire_pct, 3),
                    "hot_pct": round(hot_pct, 3),
                    "p95_red": round(p95_red, 1),
                    "p90_intensity": round(p90_intensity, 1),
                }
            )

            fire_detected = (
                fire_pct > 0.6
                or hot_pct > 0.15
                or (fire_pct > 0.25 and p95_red > 175 and p90_intensity > 70)
            )

            if fire_detected:
                confidence = min(
                    0.98,
                    0.52 + (fire_pct / 35.0) + (hot_pct / 12.0) + max(0.0, (p95_red - 170.0) / 220.0),
                )
                severity = "critical" if hot_pct > 1.5 or fire_pct > 12.0 else "high" if fire_pct > 1.5 else "medium"
                anomalies.append({
                    "type": "fire",
                    "severity": severity,
                    "confidence": round(confidence, 3),
                    "description": (
                        "Fire detected — localised hot orange/red regions were found "
                        f"(fire-like pixels {fire_pct:.2f}%, hot pixels {hot_pct:.2f}%, p95 red {p95_red:.0f})."
                    ),
                    "location": "frame-wide",
                    "fire_coverage_pct": round(fire_pct, 2),
                    "hot_coverage_pct": round(hot_pct, 2),
                })
                detections.append({
                    "label": "fire",
                    "confidence": round(confidence, 3),
                    "bbox": [0, 0, w, h],
                })

            # ── Smoke / haze detection ────────────────────────
            grey_distance = np.abs(r - g) + np.abs(g - b) + np.abs(r - b)
            std_dev = float(np.std(image_f))
            if brightness > 45 and float(np.mean(grey_distance)) < 55:
                if 5 < std_dev < 35:
                    smoke_conf = round(min(0.82, 0.38 + (35 - std_dev) / 45), 3)
                    anomalies.append({
                        "type": "smoke",
                        "severity": "high",
                        "confidence": smoke_conf,
                        "description": "Smoke/haze detected — low contrast grey plume signature present",
                        "location": "frame-wide",
                    })
                    detections.append({
                        "label": "smoke",
                        "confidence": smoke_conf,
                        "bbox": [0, 0, w, h],
                    })
                    telemetry["smoke_std_dev"] = round(std_dev, 2)

        # ── Extremely dark scene ──────────────────────────────
        if brightness < 25 and not any(a.get("type") in {"fire", "smoke"} for a in anomalies):
            anomalies.append({
                "type": "low_visibility",
                "severity": "medium",
                "confidence": 0.7,
                "description": "Extremely low visibility — potential hazard or camera occlusion",
                "location": "frame-wide",
            })

        has_anomaly = len(anomalies) > 0
        best_conf = max((a["confidence"] for a in anomalies), default=0.0)
        risk = (
            "critical" if any(a.get("severity") == "critical" for a in anomalies)
            else "high" if any(a.get("severity") == "high" for a in anomalies)
            else "medium" if anomalies
            else "low"
        )
        scene_label = (
            "fire_detected" if any(a["type"] == "fire" for a in anomalies)
            else "smoke_detected" if any(a["type"] == "smoke" for a in anomalies)
            else "hazard_detected" if anomalies
            else "clear"
        )

        scene_description = (
            "Heuristic fallback identified active fire in the frame"
            if any(a["type"] == "fire" for a in anomalies)
            else "Heuristic fallback identified smoke or haze in the frame"
            if any(a["type"] == "smoke" for a in anomalies)
            else "Heuristic fallback identified a visibility hazard"
            if anomalies
            else (
                "Heuristic fallback scan complete — no fire or smoke signature exceeded threshold "
                f"(fire-like pixels {fire_pct:.2f}%, hot pixels {hot_pct:.2f}%)."
            )
        )

        return {
            "anomalies": anomalies,
            "detections": detections,
            "anomaly_detected": has_anomaly,
            "scene_label": scene_label,
            "scene_description": scene_description,
            "confidence": best_conf,
            "risk_level": risk,
            "analysis_mode": "manual_fallback",
            "telemetry": telemetry,
        }

    # ── Graph-based pipeline processing (user-composed workflow) ──

    async def _process_event_graph(self, frame: FramePacket, frame_id: str = "unknown") -> None:
        """Execute a frame through the user-composed pipeline graph.

        When the user designs a workflow in the canvas and clicks Launch,
        the graph is deployed to the GraphEngine.  This method feeds the
        frame through that graph and emits WebSocket pipeline events so
        the frontend can track progress in real time.

        Falls back to the dynamic pipeline or static pipeline on failure.
        """
        import numpy as np

        assert self._graph_engine is not None and self._graph_engine.has_graph()

        camera_id = frame.camera_id
        t0 = time.perf_counter()

        # S1 — Preprocessing (pass-through for graph pipeline)
        await pipeline_broadcaster.emit_stage_started(frame_id, camera_id, "S1_preprocess")
        _img = frame.image if isinstance(frame.image, np.ndarray) else frame.image
        await pipeline_broadcaster.emit_stage_completed(
            frame_id, camera_id, "S1_preprocess", 0.0,
            details={"enhanced": False, "graph_pipeline": True},
            image=_img,
        )

        # S2 — Execute the deployed graph
        await pipeline_broadcaster.emit_stage_started(frame_id, camera_id, "S2_scene_analysis")
        await pipeline_broadcaster.emit_model_activity(
            frame_id=frame_id,
            camera_id=camera_id,
            model_name="GraphEngine",
            action="graph_execution_started",
            data={"mode": "composed_graph"},
            stage_id="S2_scene_analysis",
        )

        graph_t0 = time.perf_counter()
        try:
            # Find source nodes (no incoming edges) and pre-seed them
            # with the already-captured frame so they don't re-read from disk.
            source_ids = set()
            target_ids = {e.target for e in self._graph_engine._current_graph_edges}
            for n in self._graph_engine._current_graph_nodes:
                if n.id not in target_ids:
                    source_ids.add(n.id)

            preseeded = {
                nid: {"frame-out": _img}
                for nid in source_ids
            }

            graph_result = await self._graph_engine.execute(
                initial_data={"_frame": _img, "_camera_id": camera_id},
                preseeded_nodes=preseeded,
            )
        except Exception as exc:
            graph_ms = (time.perf_counter() - graph_t0) * 1000
            log.warning(
                "graph_execution_failed",
                camera_id=camera_id,
                error=str(exc),
            )
            await pipeline_broadcaster.emit_stage_completed(
                frame_id, camera_id, "S2_scene_analysis", graph_ms,
                details={"graph_pipeline": True, "error": str(exc)},
            )
            # Fall back to dynamic or static pipeline
            if self._manager_agent is not None:
                await self._process_event_dynamic(frame, frame_id)
            else:
                await self._process_event(frame, frame_id)
            return

        graph_ms = (time.perf_counter() - graph_t0) * 1000

        await pipeline_broadcaster.emit_model_activity(
            frame_id=frame_id,
            camera_id=camera_id,
            model_name="GraphEngine",
            action="graph_execution_complete",
            data={
                "mode": "composed_graph",
                "nodes_executed": len(graph_result.executed_nodes),
                "success": graph_result.success,
                "elapsed_ms": round(graph_ms, 1),
            },
            stage_id="S2_scene_analysis",
        )

        await pipeline_broadcaster.emit_stage_completed(
            frame_id, camera_id, "S2_scene_analysis", graph_ms,
            details={
                "graph_pipeline": True,
                "nodes_executed": len(graph_result.executed_nodes),
            },
            image=_img,
        )

        # Distribute per-node timings across S3–S5 for the frontend theater
        node_timings = graph_result.stage_timings or {}
        total_node_ms = sum(node_timings.values()) if node_timings else graph_ms
        s3_ms = total_node_ms * 0.4
        s4_ms = total_node_ms * 0.35
        s5_ms = total_node_ms * 0.25

        for stage_name, stage_ms in [
            ("S3_anomaly_detection", s3_ms),
            ("S4_deep_analysis", s4_ms),
            ("S5_results", s5_ms),
        ]:
            await pipeline_broadcaster.emit_stage_started(frame_id, camera_id, stage_name)
            STAGE_LATENCY.labels(stage=stage_name).observe(stage_ms / 1000)
            await pipeline_broadcaster.emit_stage_completed(
                frame_id, camera_id, stage_name, stage_ms,
                details={
                    "graph_pipeline": True,
                    "sub_nodes": [
                        {"id": nid, "ms": round(node_timings.get(nid, 0), 1)}
                        for nid in graph_result.executed_nodes
                    ],
                },
                image=_img,
            )

        # Emit model activity for each executed node
        for nid in graph_result.executed_nodes:
            ms = node_timings.get(nid, 0)
            await pipeline_broadcaster.emit_model_activity(
                frame_id=frame_id,
                camera_id=camera_id,
                model_name=nid,
                action="inference_complete",
                data={
                    "graph_node": True,
                    "elapsed_ms": round(ms, 1),
                    "success": True,
                },
            )

        # Collect detection outputs from ALL executed graph nodes.
        # Detection handlers (fire-smoke, YOLO, crowd, vehicle, …) return
        # ``{"frame-out": img, "boxes-out": [box_dicts]}``.  We scan
        # every node — not just terminals — because detection blocks
        # are typically mid-graph (feeding annotators, alerts, etc.)
        # and their ``boxes-out`` would otherwise be lost.
        #
        # ── Multi-use-case anomaly flagging ──
        # The workflow is the authority.  We determine whether the
        # user's graph was *designed for anomaly detection* by looking
        # for "anomaly-intent" signals in the graph:
        #   1. Inherently anomaly-semantic detectors
        #      (fire_smoke, zone_intrusion, ppe, crowd_density,
        #       anomaly_scorer)
        #   2. Anomaly-consumer blocks downstream
        #      (alert_trigger, dispatcher, threshold_gate)
        #
        # If the graph has anomaly-intent:
        #   → Detection/Analysis block outputs become anomaly candidates
        #     (works for ANY anomaly type: accidents, theft, fire,
        #     factory mishaps, weapons, falls, intrusions, etc.)
        #   → If detectors find 0 objects → no flag (green pass)
        #   → If detectors find ≥1 → anomalies flagged
        #
        # If no anomaly-intent (e.g. ALPR = vehicle + plate + OCR):
        #   → Detections are informational only, no anomaly flag
        _ANOMALY_INTENT_HANDLERS: set[str] = {
            # Inherently anomaly-semantic detectors
            "detection.fire_smoke",
            "detection.zone_intrusion",
            "detection.anomaly_scorer",
            "detection.ppe",
            "detection.crowd_density",
            # Anomaly consumers / flag emitters
            "output.alert_trigger",
            "output.dispatcher",
            "postprocessing.threshold_gate",
        }
        _DETECTION_CATEGORIES: set[str] = {"Detection", "Analysis"}

        # Build a lookup: node_id → (handler_key, category)
        _node_handler_map: dict[str, str] = {}
        _node_category_map: dict[str, str] = {}
        _all_handler_keys: set[str] = set()
        if self._graph_engine is not None:
            for _gn in self._graph_engine._current_graph_nodes:
                _node_handler_map[_gn.id] = _gn.handler_key or ""
                _node_category_map[_gn.id] = _gn.category or ""
                _all_handler_keys.add(_gn.handler_key or "")

        # Does this workflow express anomaly-detection intent?
        _workflow_is_anomaly_intent = bool(
            _all_handler_keys & _ANOMALY_INTENT_HANDLERS,
        )

        _all_outputs = graph_result.node_outputs or {}
        _anomaly_detected = False
        _anomalies: list = []
        _detections: list = []

        for _nid, out_dict in _all_outputs.items():
            if not isinstance(out_dict, dict):
                continue

            _handler_key = _node_handler_map.get(_nid, "")
            _category = _node_category_map.get(_nid, "")

            # A node contributes to anomalies if:
            #  (a) it's inherently anomaly-semantic, OR
            #  (b) the workflow has anomaly-intent AND this node is
            #      a Detection/Analysis block
            _is_anomaly_semantic = _handler_key in _ANOMALY_INTENT_HANDLERS
            _is_anomaly_node = (
                _is_anomaly_semantic
                or (
                    _workflow_is_anomaly_intent
                    and _category in _DETECTION_CATEGORIES
                )
            )

            # Legacy / explicit keys (future-proofing)
            if out_dict.get("anomaly_detected"):
                _anomaly_detected = True
            if "anomalies" in out_dict:
                _anomalies.extend(out_dict["anomalies"])
                _anomaly_detected = True
            if "detections" in out_dict:
                _detections.extend(out_dict["detections"])

            # Standard handler output port: boxes-out
            boxes = out_dict.get("boxes-out")
            if boxes and isinstance(boxes, list):
                for box in boxes:
                    if not isinstance(box, dict):
                        continue
                    det = {
                        "type": box.get("label", "detection"),
                        "label": box.get("label", "detection"),
                        "confidence": box.get("confidence", 0.0),
                        "bbox": {
                            "x1": box.get("x1", 0),
                            "y1": box.get("y1", 0),
                            "x2": box.get("x2", 0),
                            "y2": box.get("y2", 0),
                        },
                        "source_node": _nid,
                    }
                    _detections.append(det)
                    if _is_anomaly_node:
                        _anomalies.append(det)
                if _is_anomaly_node and boxes:
                    _anomaly_detected = True

            # Anomaly scorer output port: score-out (threshold check)
            score = out_dict.get("score-out")
            if (
                _handler_key == "detection.anomaly_scorer"
                and isinstance(score, (int, float))
            ):
                # Look up the configured threshold for this node
                _threshold = 0.7
                if self._graph_engine is not None:
                    for _gn in self._graph_engine._current_graph_nodes:
                        if _gn.id == _nid:
                            _threshold = float(
                                _gn.config.get("threshold", 0.7),
                            )
                            break
                if float(score) >= _threshold:
                    _anomaly_detected = True
                    _anomalies.append({
                        "type": "anomaly_score",
                        "label": "anomaly_score",
                        "confidence": float(score),
                        "source_node": _nid,
                    })

            # Text-based outputs (OCR / plate readers) — informational,
            # NOT anomalies unless the workflow has anomaly-intent AND
            # the producing node is in Detection/Analysis.
            texts = out_dict.get("texts-out") or out_dict.get("plates-out")
            if texts and isinstance(texts, list):
                for t in texts:
                    _detections.append({
                        "type": "text_detection",
                        "label": str(t) if not isinstance(t, dict) else t.get("text", ""),
                        "confidence": t.get("confidence", 0.0) if isinstance(t, dict) else 0.0,
                        "source_node": _nid,
                    })

        total_ms = (time.perf_counter() - t0) * 1000
        n_anomalies = len(_anomalies)
        await pipeline_broadcaster.emit_pipeline_complete(
            frame_id, camera_id, total_ms, n_anomalies if _anomaly_detected else 0,
        )

        log.info(
            "graph_pipeline_complete",
            camera_id=camera_id,
            nodes_run=len(graph_result.executed_nodes),
            total_ms=round(total_ms, 1),
            anomaly_detected=_anomaly_detected,
            detections=len(_detections),
            anomalies=len(_anomalies),
            workflow_anomaly_intent=_workflow_is_anomaly_intent,
            success=graph_result.success,
        )

        # Always dispatch results so the frontend receives detections,
        # but only flag anomaly_detected when genuinely warranted by
        # the workflow design.  No detections + no anomalies = green
        # pass (no dispatch, no flag, no report).
        if _detections or _anomalies:
            analysis = {
                "camera_id": camera_id,
                "frame_id": frame_id,
                "anomaly_detected": _anomaly_detected,
                "anomalies": _anomalies,
                "detections": _detections,
                "pipeline_mode": "graph",
            }
            await self._dispatch_dynamic_results(analysis, frame)

    # ── Dynamic pipeline processing (Manager Agent) ───────────────

    async def _process_event_dynamic(self, frame: FramePacket, frame_id: str = "unknown") -> None:
        """Execute a frame through the Manager Agent's dynamic pipeline.

        Instead of the hardcoded S2→S8 stage sequence, the Manager
        Agent analyses the frame context, discovers and composes the
        optimal set of CV components, and executes them dynamically.

        Falls back to the legacy ``_process_event`` when the Manager
        Agent is unavailable or the dynamic pipeline fails.
        """
        assert self._manager_agent is not None
        camera_id = frame.camera_id

        try:
            import numpy as np

            # Emit synthetic stage events so the frontend can track progress
            await pipeline_broadcaster.emit_stage_started(frame_id, camera_id, "S1_preprocess")
            await pipeline_broadcaster.emit_stage_completed(
                frame_id,
                camera_id,
                "S1_preprocess",
                0.0,
                details={"enhanced": False, "dynamic": True},
                image=frame.image if isinstance(frame.image, np.ndarray) else None,
            )

            await pipeline_broadcaster.emit_stage_started(frame_id, camera_id, "S2_scene_analysis")
            await pipeline_broadcaster.emit_model_activity(
                frame_id=frame_id,
                camera_id=camera_id,
                model_name="ManagerAgent",
                action="frame_analysis_started",
                data={"mode": "manual", "llm_enabled": False},
                stage_id="S2_scene_analysis",
            )
            t0 = time.perf_counter()

            _AGENT_TIMEOUT_S = 45.0  # generous timeout for LLM + CV pipeline
            try:
                result = await asyncio.wait_for(
                    self._manager_agent.process_frame(
                        frame.image if isinstance(frame.image, np.ndarray) else frame.image,
                        camera_id=camera_id,
                        metadata={"timestamp_utc": str(frame.timestamp_utc)},
                    ),
                    timeout=_AGENT_TIMEOUT_S,
                )
            except asyncio.TimeoutError:
                agent_ms = (time.perf_counter() - t0) * 1000
                log.error(
                    "manager_agent_timeout",
                    camera_id=camera_id,
                    timeout_s=_AGENT_TIMEOUT_S,
                    elapsed_ms=round(agent_ms, 1),
                )
                # Notify user via WebSocket
                await pipeline_broadcaster.emit_custom(
                    event_type="pipeline_stall",
                    data={
                        "camera_id": camera_id,
                        "frame_id": frame_id,
                        "reason": f"Agent processing timed out after {_AGENT_TIMEOUT_S}s",
                        "elapsed_ms": round(agent_ms, 1),
                    },
                )
                # Emit degraded stage completions so frontend shows the frame as done
                await pipeline_broadcaster.emit_stage_completed(
                    frame_id, camera_id, "S2_scene_analysis", agent_ms,
                    details={"dynamic": True, "timeout": True},
                )
                for sn in ("S3_anomaly_detection", "S4_deep_analysis", "S5_results"):
                    await pipeline_broadcaster.emit_stage_started(frame_id, camera_id, sn)
                    await pipeline_broadcaster.emit_stage_completed(
                        frame_id, camera_id, sn, 0.0,
                        details={"dynamic": True, "timeout": True},
                    )
                await pipeline_broadcaster.emit_pipeline_complete(frame_id, camera_id, agent_ms, 0)
                return  # Skip this frame, continue with next

            agent_ms = (time.perf_counter() - t0) * 1000

            # Determine if the dynamic pipeline produced any real output.
            # An empty/trivial final_output (0 stages or only None values)
            # is treated like a failure so we fall through to the legacy path.
            _fout = result.final_output if isinstance(result.final_output, dict) else {}
            _has_real_output = (
                result.success
                and len(result.stage_results or []) > 0
                and any(v is not None and v != [] and v != {} for v in _fout.values())
            )

            await pipeline_broadcaster.emit_model_activity(
                frame_id=frame_id,
                camera_id=camera_id,
                model_name="ManagerAgent",
                action="frame_analysis_complete",
                data={
                    "mode": "manual",
                    "llm_enabled": False,
                    "blueprint_id": result.blueprint_id,
                    "stages_run": len(result.stage_results or []),
                    "produced_output": _has_real_output,
                    "success": result.success,
                },
                stage_id="S2_scene_analysis",
            )

            if _has_real_output:
                await pipeline_broadcaster.emit_stage_completed(
                    frame_id,
                    camera_id,
                    "S2_scene_analysis",
                    agent_ms,
                    details={"dynamic": True, "stages_run": len(result.stage_results)},
                    image=frame.image if isinstance(frame.image, np.ndarray) else None,
                )

                # Map real per-stage timings from the dynamic blueprint
                sr = result.stage_results or []
                # Distribute stage timings across S3-S5 buckets
                # S3 = detection stages, S4 = analysis/OCR stages, S5 = tracking/post
                _s3_kw = ("detect", "segment", "classif", "yolo", "object")
                _s4_kw = ("anomal", "ocr", "analys", "depth", "fire", "smoke", "text")
                _s5_kw = ("track", "post", "result", "output", "final")

                s3_ms = sum(
                    s.elapsed_ms for s in sr
                    if any(k in (s.stage_name or "").lower() for k in _s3_kw)
                )
                s4_ms = sum(
                    s.elapsed_ms for s in sr
                    if any(k in (s.stage_name or "").lower() for k in _s4_kw)
                )
                s5_ms = sum(
                    s.elapsed_ms for s in sr
                    if any(k in (s.stage_name or "").lower() for k in _s5_kw)
                )

                # If keyword matching missed everything, distribute total evenly
                if s3_ms == 0.0 and s4_ms == 0.0 and s5_ms == 0.0 and sr:
                    total_sr = sum(s.elapsed_ms for s in sr)
                    s3_ms = total_sr * 0.4
                    s4_ms = total_sr * 0.35
                    s5_ms = total_sr * 0.25

                # Get frame image for thumbnails
                _frame_img = frame.image if isinstance(frame.image, np.ndarray) else None

                for stage_name, stage_ms in [
                    ("S3_anomaly_detection", s3_ms),
                    ("S4_deep_analysis", s4_ms),
                    ("S5_results", s5_ms),
                ]:
                    await pipeline_broadcaster.emit_stage_started(frame_id, camera_id, stage_name)
                    STAGE_LATENCY.labels(stage=stage_name).observe(stage_ms / 1000)
                    await pipeline_broadcaster.emit_stage_completed(
                        frame_id,
                        camera_id,
                        stage_name,
                        stage_ms,
                        details={
                            "dynamic": True,
                            "sub_stages": [
                                {"name": s.stage_name, "ms": round(s.elapsed_ms, 1)} for s in sr if s.success
                            ],
                        },
                        image=_frame_img,
                    )

                # Emit model activity events for AI visibility in the theater
                for s in sr:
                    if s.success:
                        await pipeline_broadcaster.emit_model_activity(
                            frame_id=frame_id,
                            camera_id=camera_id,
                            model_name=s.component_id or s.stage_name or "dynamic",
                            action="inference_complete",
                            data={
                                "stage": s.stage_name,
                                "elapsed_ms": round(s.elapsed_ms, 1),
                                "success": True,
                            },
                        )

                # Bridge dynamic pipeline results → DetectionRecord dispatch
                await self._dispatch_dynamic_results(result.final_output, frame, result.stage_results)

                total_ms = (time.perf_counter() - t0) * 1000
                # Determine anomaly count from actual outputs.
                # Only genuine anomalies count — regular detections and
                # plate texts are informational, not anomaly flags.
                _out = result.final_output if isinstance(result.final_output, dict) else {}
                _anomaly_list = _out.get("anomalies") or []
                _has_anomaly = (
                    bool(_anomaly_list)
                    or bool(_out.get("anomaly_detected", False))
                )
                _flag_count = len(_anomaly_list) if _has_anomaly else 0
                await pipeline_broadcaster.emit_pipeline_complete(
                    frame_id,
                    camera_id,
                    total_ms,
                    _flag_count,
                )

                log.info(
                    "dynamic_detection_complete",
                    camera_id=camera_id,
                    stages_run=len(result.stage_results),
                    total_ms=result.total_elapsed_ms,
                    success=True,
                )

                # ── Anomaly-driven job completion tracking ──
                if self._job_lifecycle is not None:
                    output = result.final_output or {}
                    anomaly = output.get("anomaly_detected", False) if isinstance(output, dict) else False
                    anomaly_data = output if (anomaly and isinstance(output, dict)) else None
                    job = self._job_lifecycle.get_job_for_camera(camera_id)
                    if job:
                        should_complete = await self._job_lifecycle.record_frame_result(
                            job.job_id,
                            anomaly_detected=anomaly,
                            anomaly_data=anomaly_data,
                        )
                        if should_complete:
                            log.info(
                                "job_anomaly_series_complete",
                                job_id=job.job_id,
                                camera_id=camera_id,
                            )
                            # Flush dynamic packages in background
                            asyncio.create_task(self._flush_job_and_broadcast(job.job_id, camera_id))
            else:
                # Dynamic pipeline produced no meaningful output (missing
                # components, empty graph, etc.) — run heuristic fallback
                # for fire/smoke/hazard detection, then emit stages.
                log.warning(
                    "dynamic_pipeline_degraded_no_output",
                    camera_id=camera_id,
                    stages_run=len(result.stage_results),
                    error=str(result.error) if result.error else None,
                )
                await pipeline_broadcaster.emit_stage_completed(
                    frame_id,
                    camera_id,
                    "S2_scene_analysis",
                    agent_ms,
                    details={"dynamic": True, "degraded": True},
                )

                # ── Heuristic anomaly detection fallback ──────────
                await pipeline_broadcaster.emit_model_activity(
                    frame_id=frame_id,
                    camera_id=camera_id,
                    model_name="HeuristicDetector",
                    action="scan_started",
                    data={
                        "mode": "manual_fallback",
                        "reason": "dynamic_pipeline_no_real_output",
                        "stages_run": len(result.stage_results),
                    },
                    stage_id="S3_anomaly_detection",
                )
                heur_t = time.perf_counter()
                heur = self._heuristic_anomaly_detection(frame.image)
                heur_ms = (time.perf_counter() - heur_t) * 1000
                heur_anomalies = heur.get("anomalies", [])
                heur_flag_count = len(heur_anomalies)
                heur_detected = heur.get("anomaly_detected", False)
                heur_telemetry = heur.get("telemetry", {}) if isinstance(heur.get("telemetry"), dict) else {}

                if heur_detected:
                    log.info(
                        "heuristic_anomaly_detected",
                        camera_id=camera_id,
                        anomaly_count=heur_flag_count,
                        scene_label=heur.get("scene_label"),
                        risk_level=heur.get("risk_level"),
                    )

                    # S3 — Anomaly Detection (heuristic)
                    await pipeline_broadcaster.emit_stage_started(frame_id, camera_id, "S3_anomaly_detection")
                    STAGE_LATENCY.labels(stage="S3_anomaly_detection").observe(heur_ms / 1000)
                    await pipeline_broadcaster.emit_model_activity(
                        frame_id, camera_id, "HeuristicDetector", "anomaly_scan",
                        {
                            "method": "colour_statistics",
                            "anomalies_found": heur_flag_count,
                            "scene_label": heur.get("scene_label", ""),
                            **heur_telemetry,
                        },
                        stage_id="S3_anomaly_detection",
                    )
                    await pipeline_broadcaster.emit_stage_completed(
                        frame_id, camera_id, "S3_anomaly_detection", heur_ms,
                        details={"dynamic": True, "heuristic": True, "anomalies": heur_anomalies},
                        image=frame.image,
                    )

                    # S4 — Deep Analysis (risk assessment)
                    await pipeline_broadcaster.emit_stage_started(frame_id, camera_id, "S4_deep_analysis")
                    s4_t = time.perf_counter()
                    risk_detail = {
                        "risk_level": heur.get("risk_level", "low"),
                        "confidence": heur.get("confidence", 0.0),
                        "anomaly_types": [a.get("type", "unknown") for a in heur_anomalies],
                    }
                    await pipeline_broadcaster.emit_model_activity(
                        frame_id=frame_id,
                        camera_id=camera_id,
                        model_name="RiskSynthesizer",
                        action="assessment_complete",
                        data={"mode": "manual_fallback", **risk_detail},
                        stage_id="S4_deep_analysis",
                    )
                    s4_ms = (time.perf_counter() - s4_t) * 1000
                    STAGE_LATENCY.labels(stage="S4_deep_analysis").observe(s4_ms / 1000)
                    await pipeline_broadcaster.emit_stage_completed(
                        frame_id, camera_id, "S4_deep_analysis", s4_ms,
                        details={"dynamic": True, "heuristic": True, **risk_detail},
                    )

                    # S5 — Results & Dispatch (emit analysis_result + flags)
                    await pipeline_broadcaster.emit_stage_started(frame_id, camera_id, "S5_results")
                    s5_t = time.perf_counter()
                    await self._dispatch_dynamic_results(heur, frame)
                    await pipeline_broadcaster.emit_model_activity(
                        frame_id=frame_id,
                        camera_id=camera_id,
                        model_name="ResultsDispatcher",
                        action="dispatch_complete",
                        data={
                            "mode": "manual_fallback",
                            "dispatched_count": heur_flag_count,
                            "result": "anomaly_detected",
                        },
                        stage_id="S5_results",
                    )
                    s5_ms = (time.perf_counter() - s5_t) * 1000
                    STAGE_LATENCY.labels(stage="S5_results").observe(s5_ms / 1000)
                    await pipeline_broadcaster.emit_stage_completed(
                        frame_id, camera_id, "S5_results", s5_ms,
                        details={
                            "dynamic": True, "heuristic": True,
                            "analysis_mode": "manual_fallback",
                            "dispatched_count": heur_flag_count,
                        },
                        image=frame.image,
                    )

                    total_ms = (time.perf_counter() - t0) * 1000
                    await pipeline_broadcaster.emit_pipeline_complete(
                        frame_id, camera_id, total_ms, heur_flag_count,
                    )

                    # Update job lifecycle with heuristic anomaly
                    if self._job_lifecycle is not None:
                        job = self._job_lifecycle.get_job_for_camera(camera_id)
                        if job:
                            should_complete = await self._job_lifecycle.record_frame_result(
                                job.job_id,
                                anomaly_detected=True,
                                anomaly_data=heur,
                            )
                            if should_complete:
                                asyncio.create_task(self._flush_job_and_broadcast(job.job_id, camera_id))
                else:
                    # No heuristic anomalies — still emit real activity and a
                    # final analysis summary so the UI has a terminal result.
                    await pipeline_broadcaster.emit_stage_started(frame_id, camera_id, "S3_anomaly_detection")
                    STAGE_LATENCY.labels(stage="S3_anomaly_detection").observe(heur_ms / 1000)
                    await pipeline_broadcaster.emit_model_activity(
                        frame_id=frame_id,
                        camera_id=camera_id,
                        model_name="HeuristicDetector",
                        action="scan_complete",
                        data={
                            "mode": "manual_fallback",
                            "anomalies_found": 0,
                            "result": "clear",
                            **heur_telemetry,
                        },
                        stage_id="S3_anomaly_detection",
                    )
                    await pipeline_broadcaster.emit_stage_completed(
                        frame_id,
                        camera_id,
                        "S3_anomaly_detection",
                        heur_ms,
                        details={
                            "dynamic": True,
                            "degraded": True,
                            "heuristic": True,
                            "scene_label": heur.get("scene_label", "clear"),
                            **heur_telemetry,
                        },
                        image=frame.image,
                    )

                    await pipeline_broadcaster.emit_stage_started(frame_id, camera_id, "S4_deep_analysis")
                    s4_t = time.perf_counter()
                    risk_detail = {
                        "risk_level": heur.get("risk_level", "low"),
                        "confidence": heur.get("confidence", 0.0),
                        "anomaly_types": [],
                    }
                    await pipeline_broadcaster.emit_model_activity(
                        frame_id=frame_id,
                        camera_id=camera_id,
                        model_name="RiskSynthesizer",
                        action="assessment_complete",
                        data={"mode": "manual_fallback", "result": "clear", **risk_detail},
                        stage_id="S4_deep_analysis",
                    )
                    s4_ms = (time.perf_counter() - s4_t) * 1000
                    STAGE_LATENCY.labels(stage="S4_deep_analysis").observe(s4_ms / 1000)
                    await pipeline_broadcaster.emit_stage_completed(
                        frame_id,
                        camera_id,
                        "S4_deep_analysis",
                        s4_ms,
                        details={"dynamic": True, "heuristic": True, **risk_detail},
                    )

                    await pipeline_broadcaster.emit_stage_started(frame_id, camera_id, "S5_results")
                    s5_t = time.perf_counter()
                    # GREEN PASS: No anomaly → no anomaly report.
                    # Skip _dispatch_dynamic_results entirely; only emit
                    # the stage lifecycle so the UI knows S5 ran clean.
                    await pipeline_broadcaster.emit_model_activity(
                        frame_id=frame_id,
                        camera_id=camera_id,
                        model_name="ResultsDispatcher",
                        action="dispatch_complete",
                        data={
                            "mode": "manual_fallback",
                            "dispatched_count": 0,
                            "result": "clear",
                        },
                        stage_id="S5_results",
                    )
                    s5_ms = (time.perf_counter() - s5_t) * 1000
                    STAGE_LATENCY.labels(stage="S5_results").observe(s5_ms / 1000)
                    await pipeline_broadcaster.emit_stage_completed(
                        frame_id,
                        camera_id,
                        "S5_results",
                        s5_ms,
                        details={
                            "dynamic": True,
                            "degraded": True,
                            "heuristic": True,
                            "analysis_mode": "manual_fallback",
                            "dispatched_count": 0,
                            "scene_label": heur.get("scene_label", "clear"),
                        },
                        image=frame.image,
                    )

                    total_ms = (time.perf_counter() - t0) * 1000
                    await pipeline_broadcaster.emit_pipeline_complete(
                        frame_id, camera_id, total_ms, 0,
                    )

                log.info(
                    "dynamic_degraded_complete",
                    camera_id=camera_id,
                    total_ms=round((time.perf_counter() - t0) * 1000, 1),
                    heuristic_anomalies=heur_flag_count,
                )

        except Exception as exc:
            log.error(
                "dynamic_pipeline_error",
                camera_id=camera_id,
                error=str(exc),
                exc_info=True,
            )
            # Emit empty stages so the frontend pipeline tracker completes.
            await pipeline_broadcaster.emit_stage_completed(
                frame_id,
                camera_id,
                "S2_scene_analysis",
                0.0,
                details={"dynamic": True, "error": str(exc)},
            )

            for stage_name in ("S3_anomaly_detection", "S4_deep_analysis", "S5_results"):
                await pipeline_broadcaster.emit_stage_started(frame_id, camera_id, stage_name)
                STAGE_LATENCY.labels(stage=stage_name).observe(0.0)
                await pipeline_broadcaster.emit_stage_completed(
                    frame_id,
                    camera_id,
                    stage_name,
                    0.0,
                    details={"dynamic": True, "error": True},
                )

            total_ms = (time.perf_counter() - t0) * 1000
            await pipeline_broadcaster.emit_pipeline_complete(
                frame_id, camera_id, total_ms, 0,
            )

    async def _dispatch_dynamic_results(
        self,
        final_output: object,
        frame: FramePacket,
        stage_results: list | None = None,
    ) -> None:
        """Extract analysis results from dynamic pipeline output and dispatch.

        ``final_output`` is the data dict accumulated by
        ``ManagerAgent._execute_blueprint``.  Synthesises an
        AnalysisResult-compatible dict from whatever output keys the
        dynamic stages produced (detections, anomalies, scene_label,
        plate_texts, etc.) so the frontend and stats layer receive
        events identical to the legacy ``_process_event`` path.
        """
        if not isinstance(final_output, dict):
            return

        frame_id = str(id(frame))
        camera_id = frame.camera_id

        # ── Collect all meaningful outputs ────────────────────────
        detections: list = final_output.get("detections", [])
        anomalies: list = final_output.get("anomalies", [])
        scene_label: str = final_output.get("scene_label", "")
        scene_description: str = final_output.get("scene_description", scene_label)
        tracks: list = final_output.get("tracks", [])
        plate_texts: list = final_output.get("plate_texts", [])
        plate_crops: list = final_output.get("plate_crops", [])
        face_detections: list = final_output.get("face_detections", [])
        final_output.get("masks", [])
        text_results: list = final_output.get("text_results", [])

        # Determine if something noteworthy was found
        has_detections = bool(detections) or bool(face_detections) or bool(tracks)
        has_anomalies = bool(anomalies)
        has_plates = bool(plate_texts)
        # Only actual anomalies trigger anomaly flagging — regular
        # detections (objects, faces, plates) are NOT anomalies.
        anomaly_detected = has_anomalies

        # Infer risk level from anomalies list
        risk_level = "low"
        if has_anomalies:
            risk_level = "high"
        elif has_detections:
            risk_level = "medium"

        confidence = 0.0
        if anomalies:
            confs = [float(a.get("confidence", 0)) for a in anomalies if isinstance(a, dict)]
            confidence = max(confs) if confs else 0.8
        elif detections:
            confs = [float(d.get("confidence", 0)) for d in detections if isinstance(d, dict)]
            confidence = max(confs) if confs else 0.5

        # Build objects list (merge detections + faces)
        objects_detected: list = []
        for d in detections:
            if isinstance(d, dict):
                objects_detected.append(
                    {
                        "label": d.get("label", d.get("class", "object")),
                        "confidence": str(round(float(d.get("confidence", 0)), 3)),
                    }
                )
        for f in face_detections:
            if isinstance(f, dict):
                objects_detected.append({"label": "face", "confidence": str(round(float(f.get("confidence", 0)), 3))})

        # Synthesise AnalysisResult-compatible dict
        analysis_dict: dict = {
            "frame_id": frame_id,
            "camera_id": camera_id,
            "timestamp_utc": str(frame.timestamp_utc),
            "scene_description": scene_description or scene_label or "dynamic pipeline analysis",
            "objects_detected": objects_detected,
            "anomaly_detected": anomaly_detected,
            "anomalies": [a if isinstance(a, dict) else {"description": str(a)} for a in anomalies],
            "chain_of_thought": "",
            "risk_level": risk_level,
            "risk_analysis": "",
            "impact_analysis": "",
            "confidence": round(confidence, 3),
            "recommendations": [],
            "analysis_mode": final_output.get("analysis_mode", "dynamic"),
            # Keep raw dynamic outputs for advanced consumers
            "dynamic_detections": detections,
            "dynamic_tracks": tracks,
            "dynamic_plates": plate_texts,
            "dynamic_text_results": text_results,
        }

        # ── Post-Detection Reasoning Chain (Qwen 3.5) ────────────
        # When anomalies are detected, run the 3-engine chain to fill
        # chain_of_thought, risk_analysis, and impact_analysis BEFORE
        # emitting the result.  This runs on structured data only — no
        # raw frames are sent to the LLM.
        if anomaly_detected:
            try:
                app_config = getattr(self, "_config", None)
                analysis_dict = await _run_post_detection_reasoning(
                    analysis_dict, app_config=app_config,
                )
            except Exception as exc:
                log.warning("post_detection_reasoning_failed", err=str(exc))

        # ── Emit analysis result (same event as legacy path) ─────
        # GREEN PASS: When no anomaly was detected AND no plates were
        # found (informational ALPR path), skip the analysis_result
        # broadcast entirely.  No anomaly → no anomaly report.  The
        # frontend already gets stage_completed + pipeline_complete
        # events which signal a clean frame.
        _should_emit_analysis = anomaly_detected or has_plates
        if _should_emit_analysis:
            await pipeline_broadcaster.emit_analysis_result(
                frame_id=frame_id,
                camera_id=camera_id,
                analysis=analysis_dict,
                image=frame.image,
            )

        if anomaly_detected:
            await _emit_per_anomaly_flags(
                frame_id,
                camera_id,
                analysis_dict,
                risk_level,
            )

        # ── Plate dispatch (legacy DetectionRecord path) ─────────
        for idx, pt in enumerate(plate_texts):
            if not isinstance(pt, dict):
                continue
            plate_text = pt.get("plate_text", "")
            if not plate_text:
                continue

            plate_image = None
            if idx < len(plate_crops) and isinstance(plate_crops[idx], dict):
                plate_image = plate_crops[idx].get("crop")

            record = DetectionRecord(
                camera_id=camera_id,
                plate_number=plate_text,
                raw_ocr_text=pt.get("raw_ocr_text", plate_text),
                ocr_confidence=float(pt.get("confidence", 0.0)),
                ocr_engine=pt.get("engine", "unknown"),
                vehicle_class=pt.get("vehicle_class", "unknown"),
                detected_at_utc=str(frame.timestamp_utc),
                validation_status="dynamic",
            )
            await self._dispatcher.dispatch(record, plate_image=plate_image)  # type: ignore[union-attr]

        log.info(
            "dynamic_analysis_dispatched",
            camera_id=camera_id,
            anomaly=anomaly_detected,
            risk=risk_level,
            objects=len(objects_detected),
            anomalies_count=len(anomalies),
            detections_count=len(detections),
            plates_count=len(plate_texts),
        )

    # ── Model lifecycle helpers ───────────────────────────────────

    async def _flush_job_and_broadcast(self, job_id: str, camera_id: str) -> None:
        """Flush dynamic packages for a completed job and broadcast events."""
        if self._job_lifecycle is None:
            return
        try:
            await pipeline_broadcaster.emit_custom(
                event_type="job_flushing",
                data={"job_id": job_id, "camera_id": camera_id},
            )
            summary = await self._job_lifecycle.flush_job(job_id)
            await pipeline_broadcaster.emit_custom(
                event_type="job_flush_complete",
                data=summary,
            )
            log.info("job_flushed", job_id=job_id, **summary)
        except Exception as exc:
            log.error("job_flush_error", job_id=job_id, error=str(exc))

    async def _warmup_models(self) -> None:
        """Load and warm up detector models (allocates GPU Region C).

        If model files are missing the pipeline starts in **degraded** mode
        (no CV inference) but the API remains functional.
        """
        log.info("model_warmup_start")
        try:
            self._vehicle_detector.warmup()  # type: ignore[union-attr]
            self._plate_detector.warmup()  # type: ignore[union-attr]
        except Exception as exc:
            log.warning(
                "model_warmup_failed_degraded_mode",
                error=str(exc),
            )
            return  # continue in degraded mode
        log.info("model_warmup_complete")

    async def _release_models(self) -> None:
        """Release all model resources (free GPU VRAM)."""
        for model in (self._vehicle_detector, self._plate_detector):
            try:
                model.release()  # type: ignore[union-attr]
            except Exception as exc:
                log.error("model_release_error", error=str(exc))


# ── Application entry-point ───────────────────────────────────────


async def _async_main() -> None:
    """Bootstrap configuration, logging, monitoring, and the pipeline."""
    from uni_vision.orchestrator.container import build_pipeline

    config = load_config()
    configure_logging(level=config.logging.log_level, fmt=config.logging.log_format)

    # Initialise profiling subsystem early
    set_profiling_enabled(config.profiling.enabled)

    # Validate VRAM budget before any GPU allocation
    if config.profiling.validate_vram_budget_on_start:
        budget = validate_budget()
        log.info(
            "vram_budget_preflight",
            total_mb=budget.total_allocated_mb,
            headroom_mb=budget.headroom_mb,
            fits=budget.fits,
        )

    # Assemble and start the full pipeline via DI container
    pipeline = build_pipeline(config)
    await pipeline.start()

    # Graceful shutdown on SIGINT / SIGTERM
    loop = asyncio.get_running_loop()
    shutdown_event = asyncio.Event()

    def _signal_handler() -> None:
        log.info("shutdown_signal_received")
        shutdown_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _signal_handler)
        except NotImplementedError:
            # Windows does not support add_signal_handler for SIGTERM
            signal.signal(sig, lambda s, f: _signal_handler())

    log.info("pipeline_running")
    await shutdown_event.wait()

    log.info("shutting_down")
    await pipeline.shutdown()
    log.info("application_exited")


def main() -> None:
    """Synchronous wrapper for the async entry-point."""
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(_async_main())


if __name__ == "__main__":
    main()
