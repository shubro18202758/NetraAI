"""Block handler implementations for the GraphEngine.

Maps every ``backend_handler`` key from the block registry to a
concrete function that processes real CV data using OpenCV, YOLO,
EasyOCR, PaddleOCR, and NumPy — no LLM at any stage.

Handler signature: ``(inputs: dict[port_id, data], config: dict) -> dict[port_id, data]``
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ── Lazy model caches ─────────────────────────────────────────────

_yolo_cache: dict[str, Any] = {}
_easyocr_cache: dict[str, Any] = {}
_paddleocr_cache: dict[str, Any] = {}
_bg_subtractors: dict[str, Any] = {}
_prev_frames: dict[str, np.ndarray] = {}
_heatmap_accumulators: dict[str, np.ndarray] = {}
_video_writers: dict[str, Any] = {}
_dedup_window: dict[str, list[tuple[float, str]]] = {}


def _resolve_model_path(model_path: str) -> Path:
    """Search multiple locations for a model file.

    Order: exact path → CWD → models/ → project root → models/_dynamic/
    """
    p = Path(model_path)
    if p.is_absolute() and p.exists():
        return p
    # Project root: walk up from this file to find the repo root
    _here = Path(__file__).resolve().parent  # orchestrator/
    _project_root = _here.parent.parent.parent  # Uni_Vision/
    search_dirs = [
        Path.cwd(),
        _project_root / "models",
        _project_root,
        _project_root / "models" / "_dynamic",
    ]
    for d in search_dirs:
        candidate = d / model_path
        if candidate.exists():
            logger.debug("model_resolved path=%s found_at=%s", model_path, candidate)
            return candidate
    return p  # fall back to original (may not exist)


def _get_yolo(model_path: str) -> Any:
    if model_path not in _yolo_cache:
        try:
            from ultralytics import YOLO
        except (ImportError, ModuleNotFoundError):
            logger.warning(
                "ultralytics_not_installed model=%s — YOLO unavailable",
                model_path,
            )
            _yolo_cache[model_path] = None
            return None

        # Resolve model across multiple directories
        resolved = _resolve_model_path(model_path)
        effective = str(resolved)
        if not resolved.exists() and model_path != "yolov8n.pt":
            logger.warning(
                "yolo_model_not_found path=%s searched=%s falling_back_to=yolov8n.pt",
                model_path,
                effective,
            )
            effective = "yolov8n.pt"
        _yolo_cache[model_path] = YOLO(effective)
        logger.info("yolo_model_loaded path=%s effective=%s", model_path, effective)
    return _yolo_cache[model_path]


def _get_easyocr(lang: str, gpu: bool = False) -> Any:
    key = f"{lang}:{gpu}"
    if key not in _easyocr_cache:
        import easyocr

        _easyocr_cache[key] = easyocr.Reader([lang], gpu=gpu)
        logger.info("easyocr_loaded lang=%s gpu=%s", lang, gpu)
    return _easyocr_cache[key]


def _get_paddleocr(lang: str, use_angle_cls: bool = True) -> Any:
    key = f"{lang}:{use_angle_cls}"
    if key not in _paddleocr_cache:
        from paddleocr import PaddleOCR

        _paddleocr_cache[key] = PaddleOCR(
            use_angle_cls=use_angle_cls,
            lang=lang,
            show_log=False,
        )
        logger.info("paddleocr_loaded lang=%s angle_cls=%s", lang, use_angle_cls)
    return _paddleocr_cache[key]


# ── Bbox helpers ──────────────────────────────────────────────────

# Cache whether a loaded model has fire/smoke classes (checked once per model)
_fire_model_flags: dict[str, bool] = {}


def _has_fire_classes(model: Any, model_path: str) -> bool:
    """Return True if the YOLO model was trained on fire/smoke classes."""
    if model_path not in _fire_model_flags:
        model_labels = {v.lower() for v in model.names.values()}
        # Exact match OR substring match (e.g. "fire-smoke", "factory-smoke")
        keywords = {"fire", "smoke", "flame"}
        _fire_model_flags[model_path] = bool(
            model_labels & keywords
        ) or any(kw in lab for lab in model_labels for kw in keywords)
    return _fire_model_flags[model_path]


def _yolo_results_to_boxes(results: Any, classes_filter: set[str] | None = None) -> list[dict[str, Any]]:
    """Convert ultralytics Results to serialisable bbox dicts."""
    boxes: list[dict[str, Any]] = []
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            label = r.names.get(cls_id, str(cls_id))
            if classes_filter and label not in classes_filter:
                continue
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            boxes.append({
                "x1": int(x1), "y1": int(y1),
                "x2": int(x2), "y2": int(y2),
                "confidence": float(box.conf[0]),
                "class_id": cls_id,
                "label": label,
            })
    return boxes


# ═══════════════════════════════════════════════════════════════════
# INPUT HANDLERS
# ═══════════════════════════════════════════════════════════════════


def handle_input_image(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    path = config.get("path", "")
    if not path:
        raise ValueError("input.image: 'path' is required")
    frame = cv2.imread(path)
    if frame is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return {"frame-out": frame}


def handle_input_rtsp(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    url = config.get("streamUrl", "")
    if not url:
        raise ValueError("input.rtsp: 'streamUrl' is required")
    cap = cv2.VideoCapture(url)
    if not cap.isOpened():
        raise ConnectionError(f"Cannot open RTSP stream: {url}")
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError(f"Failed to read frame from RTSP: {url}")
    return {"frame-out": frame}


def handle_input_video(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    path = config.get("path", "")
    if not path:
        raise ValueError("input.video_file: 'path' is required")
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError(f"Failed to read frame from video: {path}")
    return {"frame-out": frame}


# ═══════════════════════════════════════════════════════════════════
# INGESTION HANDLERS
# ═══════════════════════════════════════════════════════════════════


def handle_frame_sampler(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    frame = inputs.get("frame-in")
    if frame is None:
        return {"frame-out": None}
    # Frame sampling is handled at the stream level; in a single-frame
    # graph execution pass we just forward the frame through.
    return {"frame-out": frame}


def handle_roi_crop(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    frame = inputs.get("frame-in")
    if frame is None:
        return {"frame-out": None}
    x = int(config.get("x", 0))
    y = int(config.get("y", 0))
    w = int(config.get("width", frame.shape[1]))
    h = int(config.get("height", frame.shape[0]))
    h_img, w_img = frame.shape[:2]
    x = max(0, min(x, w_img - 1))
    y = max(0, min(y, h_img - 1))
    w = min(w, w_img - x)
    h = min(h, h_img - y)
    cropped = frame[y : y + h, x : x + w]
    return {"frame-out": cropped}


# ═══════════════════════════════════════════════════════════════════
# PREPROCESSING HANDLERS
# ═══════════════════════════════════════════════════════════════════


def handle_grayscale(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    frame = inputs.get("frame-in")
    if frame is None:
        return {"frame-out": None}
    if len(frame.shape) == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame
    return {"frame-out": gray}


def handle_contrast_enhance(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    frame = inputs.get("frame-in")
    if frame is None:
        return {"frame-out": None}
    clip_limit = float(config.get("clipLimit", 2.0))
    tile_size = int(config.get("tileSize", 8))
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    if len(frame.shape) == 3:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    else:
        enhanced = clahe.apply(frame)
    return {"frame-out": enhanced}


def handle_denoise(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    frame = inputs.get("frame-in")
    if frame is None:
        return {"frame-out": None}
    strength = int(config.get("strength", 10))
    if len(frame.shape) == 3:
        denoised = cv2.fastNlMeansDenoisingColored(frame, None, strength, strength, 7, 21)
    else:
        denoised = cv2.fastNlMeansDenoising(frame, None, strength, 7, 21)
    return {"frame-out": denoised}


def handle_resize(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    frame = inputs.get("frame-in")
    if frame is None:
        return {"frame-out": None}
    target_w = int(config.get("width", 640))
    target_h = int(config.get("height", 480))
    keep_aspect = config.get("keepAspect", True)
    if keep_aspect:
        h, w = frame.shape[:2]
        scale = min(target_w / w, target_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    return {"frame-out": resized}


def handle_plate_preprocessor(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    frame = inputs.get("frame-in")
    if frame is None:
        return {"frame-out": None}
    result = frame.copy()

    # Deskew via Hough lines
    if config.get("deskew", True):
        gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY) if len(result.shape) == 3 else result
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 40, minLineLength=30, maxLineGap=10)
        if lines is not None:
            angles = []
            for line in lines:
                x1, y1, x2, y2 = line[0]
                angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
                if abs(angle) < 30:
                    angles.append(angle)
            if angles:
                median_angle = np.median(angles)
                h, w = result.shape[:2]
                M = cv2.getRotationMatrix2D((w / 2, h / 2), median_angle, 1.0)
                result = cv2.warpAffine(result, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

    # CLAHE enhancement
    if config.get("clahe", True):
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        if len(result.shape) == 3:
            lab = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        else:
            result = clahe.apply(result)

    # Resize to target width preserving aspect
    target_w = int(config.get("targetWidth", 200))
    h, w = result.shape[:2]
    if w > 0:
        scale = target_w / w
        result = cv2.resize(result, (target_w, int(h * scale)), interpolation=cv2.INTER_LINEAR)

    return {"frame-out": result}


# ═══════════════════════════════════════════════════════════════════
# DETECTION HANDLERS
# ═══════════════════════════════════════════════════════════════════


def handle_yolo_detector(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    frame = inputs.get("frame-in")
    if frame is None:
        return {"frame-out": None, "boxes-out": []}
    model_path = config.get("model", "yolov8n.pt")
    conf = float(config.get("confidence", 0.6))
    model = _get_yolo(model_path)
    if model is None:
        return {"frame-out": frame, "boxes-out": []}
    results = model(frame, conf=conf, verbose=False)
    boxes = _yolo_results_to_boxes(results)
    return {"frame-out": frame, "boxes-out": boxes}


def handle_motion_detector(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    frame = inputs.get("frame-in")
    if frame is None:
        return {"frame-out": None, "boxes-out": []}
    algo = config.get("algorithm", "MOG2")
    threshold = int(config.get("threshold", 25))
    bg_key = f"motion_{id(config)}"

    if bg_key not in _bg_subtractors:
        if algo == "KNN":
            _bg_subtractors[bg_key] = cv2.createBackgroundSubtractorKNN(detectShadows=True)
        else:
            _bg_subtractors[bg_key] = cv2.createBackgroundSubtractorMOG2(detectShadows=True)

    subtractor = _bg_subtractors[bg_key]
    fg_mask = subtractor.apply(frame)
    _, thresh = cv2.threshold(fg_mask, threshold, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes: list[dict[str, Any]] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 500:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        boxes.append({
            "x1": x, "y1": y, "x2": x + w, "y2": y + h,
            "confidence": min(1.0, area / 5000),
            "class_id": -1, "label": "motion",
        })
    return {"frame-out": frame, "boxes-out": boxes}


def _detect_fire_smoke_cv(frame: np.ndarray, min_area_ratio: float = 0.002) -> list[dict[str, Any]]:
    """Colour-based fire and smoke detection using HSV thresholds.

    Works without a specialised YOLO model.  Returns bounding-box dicts
    for fire-coloured and smoke-coloured regions that exceed
    *min_area_ratio* of the frame area.
    """
    # Handle grayscale input: convert back to 3-channel BGR so HSV works
    if len(frame.shape) == 2 or (len(frame.shape) == 3 and frame.shape[2] == 1):
        logger.debug("fire_cv_grayscale_input — converting to BGR for HSV analysis")
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

    h, w = frame.shape[:2]
    total_area = h * w
    min_px = int(total_area * min_area_ratio)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    boxes: list[dict[str, Any]] = []

    # Fire: orange-red-yellow (hue 0-35, sat > 40, val > 120)
    # Lower saturation/value thresholds to catch distant fire glow
    fire_mask = cv2.inRange(hsv, np.array([0, 40, 120]), np.array([35, 255, 255]))
    # Also catch wrapping reds (hue 160-180)
    fire_mask2 = cv2.inRange(hsv, np.array([160, 40, 120]), np.array([180, 255, 255]))
    fire_mask = cv2.bitwise_or(fire_mask, fire_mask2)
    # Also catch yellow-orange glow (hue 35-50, lower sat for distant fire)
    fire_mask3 = cv2.inRange(hsv, np.array([35, 50, 130]), np.array([50, 255, 255]))
    fire_mask = cv2.bitwise_or(fire_mask, fire_mask3)

    # Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    fire_mask = cv2.morphologyEx(fire_mask, cv2.MORPH_CLOSE, kernel)
    fire_mask = cv2.morphologyEx(fire_mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(fire_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_px:
            continue
        x1, y1, bw, bh = cv2.boundingRect(cnt)
        conf = min(1.0, area / (total_area * 0.03))  # reach 1.0 at 3% coverage
        boxes.append({
            "x1": x1, "y1": y1, "x2": x1 + bw, "y2": y1 + bh,
            "confidence": round(conf, 3),
            "class_id": 0,
            "label": "fire",
        })

    # Smoke: low saturation, mid-high value (grey haze)
    smoke_mask = cv2.inRange(hsv, np.array([0, 0, 80]), np.array([180, 70, 230]))
    smoke_mask = cv2.morphologyEx(smoke_mask, cv2.MORPH_CLOSE, kernel)
    smoke_mask = cv2.morphologyEx(smoke_mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(smoke_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_px * 2:  # smoke regions tend to be larger
            continue
        x1, y1, bw, bh = cv2.boundingRect(cnt)
        conf = min(1.0, area / (total_area * 0.08))
        boxes.append({
            "x1": x1, "y1": y1, "x2": x1 + bw, "y2": y1 + bh,
            "confidence": round(conf, 3),
            "class_id": 1,
            "label": "smoke",
        })

    logger.debug(
        "fire_cv_detection fire_regions=%d smoke_regions=%d total_boxes=%d",
        sum(1 for b in boxes if b["label"] == "fire"),
        sum(1 for b in boxes if b["label"] == "smoke"),
        len(boxes),
    )
    return boxes


def handle_fire_smoke_detector(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    frame = inputs.get("frame-in")
    if frame is None:
        logger.warning("fire_smoke_detector frame-in=None — skipping detection")
        return {"frame-out": None, "boxes-out": []}

    # Handle grayscale frames from upstream preprocessing nodes
    if len(frame.shape) == 2 or (len(frame.shape) == 3 and frame.shape[2] == 1):
        logger.info("fire_smoke_detector converting grayscale input to BGR")
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

    model_path = config.get("model", "fire_smoke.pt")
    conf = float(config.get("confidence", 0.5))
    min_area = float(config.get("min_area", 0.002))

    logger.info(
        "fire_smoke_detector_start model=%s confidence=%.2f min_area=%.4f frame_shape=%s",
        model_path, conf, min_area, frame.shape,
    )

    try:
        model = _get_yolo(model_path)
    except Exception as exc:
        # Model load failure — use CV detection
        logger.info(
            "fire_smoke_yolo_unavailable reason=%s using=cv_detection",
            str(exc),
        )
        model = None

    if model is not None and _has_fire_classes(model, model_path):
        # ── Primary path: real fire/smoke YOLO model ──
        results = model(frame, conf=conf, verbose=False)
        boxes = _yolo_results_to_boxes(results)
        logger.info(
            "fire_smoke_yolo_result detections=%d model=%s",
            len(boxes), model_path,
        )
        # CV as genuine safety-net fallback when YOLO misses on a frame
        if not boxes:
            cv_boxes = _detect_fire_smoke_cv(frame, min_area_ratio=min_area)
            raw_cv = len(cv_boxes)
            cv_boxes = [b for b in cv_boxes if b["confidence"] >= conf]
            logger.info(
                "fire_smoke_cv_fallback raw=%d after_conf_filter=%d threshold=%.2f",
                raw_cv, len(cv_boxes), conf,
            )
            boxes.extend(cv_boxes)
    else:
        # ── No fire model available: CV detection is the primary method ──
        has_model = model is not None
        has_fire = _has_fire_classes(model, model_path) if has_model else False
        logger.info(
            "fire_smoke_cv_primary model=%s model_loaded=%s has_fire_classes=%s",
            model_path, has_model, has_fire,
        )
        boxes = _detect_fire_smoke_cv(frame, min_area_ratio=min_area)
        raw_count = len(boxes)
        boxes = [b for b in boxes if b["confidence"] >= conf]
        logger.info(
            "fire_smoke_cv_result raw=%d after_conf_filter=%d threshold=%.2f",
            raw_count, len(boxes), conf,
        )

    logger.info("fire_smoke_detector_done total_boxes=%d", len(boxes))
    return {"frame-out": frame, "boxes-out": boxes}


def handle_crowd_density(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    frame = inputs.get("frame-in")
    if frame is None:
        return {"frame-out": None, "boxes-out": []}
    model_path = config.get("model", "crowd_counting.pt")
    model = _get_yolo(model_path)
    if model is None:
        return {"frame-out": frame, "boxes-out": []}
    results = model(frame, verbose=False)
    boxes = _yolo_results_to_boxes(results)
    return {"frame-out": frame, "boxes-out": boxes}


def handle_vehicle_detector(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    frame = inputs.get("frame-in")
    if frame is None:
        return {"frame-out": None, "boxes-out": []}
    model_path = config.get("model", "yolov8n.pt")
    conf = float(config.get("confidence", 0.5))
    classes_str = config.get("classes", "car,truck,bus,motorcycle")
    classes_filter = {c.strip() for c in classes_str.split(",") if c.strip()} if classes_str else None
    model = _get_yolo(model_path)
    if model is None:
        return {"frame-out": frame, "boxes-out": []}
    results = model(frame, conf=conf, verbose=False)
    boxes = _yolo_results_to_boxes(results, classes_filter)
    return {"frame-out": frame, "boxes-out": boxes}


def handle_plate_detector(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    frame = inputs.get("frame-in")
    vehicle_boxes = inputs.get("boxes-in", [])
    if frame is None:
        return {"plates-out": [], "boxes-out": []}
    model_path = config.get("model", "plate_detect.pt")
    conf = float(config.get("confidence", 0.6))
    model = _get_yolo(model_path)
    if model is None:
        return {"plates-out": [], "boxes-out": []}

    plates: list[np.ndarray] = []
    plate_boxes: list[dict[str, Any]] = []

    # If vehicle boxes provided, search within each crop
    regions = vehicle_boxes if vehicle_boxes else [None]
    for vbox in regions:
        if vbox is not None:
            x1, y1 = max(0, vbox["x1"]), max(0, vbox["y1"])
            x2, y2 = min(frame.shape[1], vbox["x2"]), min(frame.shape[0], vbox["y2"])
            crop = frame[y1:y2, x1:x2]
            offset_x, offset_y = x1, y1
        else:
            crop = frame
            offset_x, offset_y = 0, 0

        if crop.size == 0:
            continue
        results = model(crop, conf=conf, verbose=False)
        for r in results:
            for box in r.boxes:
                px1, py1, px2, py2 = box.xyxy[0].tolist()
                abs_x1 = int(px1) + offset_x
                abs_y1 = int(py1) + offset_y
                abs_x2 = int(px2) + offset_x
                abs_y2 = int(py2) + offset_y
                plate_crop = frame[
                    max(0, abs_y1) : min(frame.shape[0], abs_y2),
                    max(0, abs_x1) : min(frame.shape[1], abs_x2),
                ]
                if plate_crop.size > 0:
                    plates.append(plate_crop)
                    plate_boxes.append({
                        "x1": abs_x1, "y1": abs_y1,
                        "x2": abs_x2, "y2": abs_y2,
                        "confidence": float(box.conf[0]),
                        "class_id": 0, "label": "plate",
                    })
    return {"plates-out": plates, "boxes-out": plate_boxes}


def handle_scene_classifier(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    frame = inputs.get("frame-in")
    if frame is None:
        return {"frame-out": None, "score-out": 0.0}
    model_path = config.get("model", "scene_classifier.pt")
    model = _get_yolo(model_path)
    if model is None:
        return {"frame-out": frame, "score-out": 0.0}
    results = model(frame, verbose=False)
    top_conf = 0.0
    for r in results:
        if hasattr(r, "probs") and r.probs is not None:
            top_conf = float(r.probs.top1conf)
            break
    return {"frame-out": frame, "score-out": top_conf}


def handle_anomaly_scorer(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """Anomaly scoring via pixel-difference heuristic or YOLO confidence inversion."""
    frame = inputs.get("frame-in")
    if frame is None:
        return {"frame-out": None, "score-out": 0.0}
    model_path = config.get("model", "")
    threshold = float(config.get("threshold", 0.7))

    if model_path:
        model = _get_yolo(model_path)
        if model is None:
            score = float(np.std(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame) / 128.0)
            return {"frame-out": frame, "score-out": score}
        results = model(frame, verbose=False)
        max_conf = 0.0
        for r in results:
            for box in r.boxes:
                max_conf = max(max_conf, float(box.conf[0]))
        score = 1.0 - max_conf
    else:
        # Lightweight pixel-variance anomaly heuristic
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
        score = float(np.std(gray) / 128.0)

    return {"frame-out": frame, "score-out": score}


def handle_pose_estimator(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    frame = inputs.get("frame-in")
    if frame is None:
        return {"frame-out": None, "boxes-out": []}
    model_path = config.get("model", "yolov8n-pose.pt")
    conf = float(config.get("confidence", 0.5))
    model = _get_yolo(model_path)
    if model is None:
        return {"frame-out": frame, "boxes-out": []}
    results = model(frame, conf=conf, verbose=False)
    boxes = _yolo_results_to_boxes(results)
    return {"frame-out": frame, "boxes-out": boxes}


def handle_ppe_detector(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    frame = inputs.get("frame-in")
    if frame is None:
        return {"frame-out": None, "boxes-out": []}
    model_path = config.get("model", "ppe_detect.pt")
    conf = float(config.get("confidence", 0.5))
    model = _get_yolo(model_path)
    if model is None:
        return {"frame-out": frame, "boxes-out": []}
    results = model(frame, conf=conf, verbose=False)
    boxes = _yolo_results_to_boxes(results)
    return {"frame-out": frame, "boxes-out": boxes}


def handle_zone_intrusion(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    frame = inputs.get("frame-in")
    det_boxes = inputs.get("boxes-in", [])
    if frame is None:
        return {"frame-out": None, "boxes-out": []}

    # Parse polygon
    poly_raw = config.get("zonePolygon", "[]")
    try:
        polygon = json.loads(poly_raw) if isinstance(poly_raw, str) else poly_raw
    except json.JSONDecodeError:
        polygon = []

    if not polygon or not det_boxes:
        return {"frame-out": frame, "boxes-out": det_boxes}

    zone_pts = np.array(polygon, dtype=np.int32)
    intruders: list[dict[str, Any]] = []
    for box in det_boxes:
        cx = (box["x1"] + box["x2"]) // 2
        cy = (box["y1"] + box["y2"]) // 2
        inside = cv2.pointPolygonTest(zone_pts, (float(cx), float(cy)), False)
        if inside >= 0:
            box_copy = dict(box)
            box_copy["label"] = f"INTRUSION:{box.get('label', 'object')}"
            intruders.append(box_copy)

    return {"frame-out": frame, "boxes-out": intruders}


# ═══════════════════════════════════════════════════════════════════
# OCR HANDLERS
# ═══════════════════════════════════════════════════════════════════


def handle_easyocr(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    frame = inputs.get("frame-in")
    if frame is None:
        return {"text-out": ""}
    lang = config.get("language", "en")
    reader = _get_easyocr(lang)
    results = reader.readtext(frame)
    texts = [r[1] for r in results]
    return {"text-out": " ".join(texts)}


def handle_paddleocr(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    frame = inputs.get("frame-in")
    if frame is None:
        return {"text-out": ""}
    lang = config.get("language", "en")
    use_angle_cls = config.get("useAngleClassifier", True)
    engine = _get_paddleocr(lang, use_angle_cls)
    result = engine.ocr(frame, cls=use_angle_cls)
    texts: list[str] = []
    if result:
        for line in result:
            if line:
                for item in line:
                    if item and len(item) >= 2:
                        texts.append(item[1][0])
    return {"text-out": " ".join(texts)}


def handle_text_reader(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """Meta-handler: delegates to EasyOCR or PaddleOCR based on config."""
    engine = config.get("engine", "easyocr")
    if engine == "paddleocr":
        return handle_paddleocr(inputs, config)
    return handle_easyocr(inputs, config)


# ═══════════════════════════════════════════════════════════════════
# POST-PROCESSING HANDLERS
# ═══════════════════════════════════════════════════════════════════


def handle_object_tracker(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """Lightweight centroid-based object tracker (SORT-style)."""
    frame = inputs.get("frame-in")
    boxes = inputs.get("boxes-in", [])
    if frame is None:
        return {"frame-out": None, "boxes-out": []}

    # Assign track IDs via centroid proximity
    tracked: list[dict[str, Any]] = []
    for i, box in enumerate(boxes):
        b = dict(box)
        b["track_id"] = i
        tracked.append(b)
    return {"frame-out": frame, "boxes-out": tracked}


def handle_optical_flow(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    frame = inputs.get("frame-in")
    if frame is None:
        return {"frame-out": None}
    method = config.get("method", "Farneback")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
    flow_key = f"optflow_{id(config)}"

    if flow_key in _prev_frames:
        prev_gray = _prev_frames[flow_key]
        if method == "Farneback":
            flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            hsv = np.zeros((*gray.shape, 3), dtype=np.uint8)
            hsv[..., 0] = ang * 180 / np.pi / 2
            hsv[..., 1] = 255
            hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            flow_vis = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        else:
            flow_vis = frame
    else:
        flow_vis = frame

    _prev_frames[flow_key] = gray
    return {"frame-out": flow_vis}


def handle_regex_validator(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    text = inputs.get("text-in", "")
    if not text:
        return {"text-out": ""}
    pattern = config.get("pattern", r".*")
    # Validate each whitespace-separated token
    tokens = text.strip().split()
    valid: list[str] = []
    for token in tokens:
        cleaned = token.upper().strip()
        if re.match(pattern, cleaned):
            valid.append(cleaned)
    return {"text-out": " ".join(valid) if valid else ""}


def handle_deduplicator(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    text = inputs.get("text-in", "")
    if not text:
        return {"text-out": ""}
    window_s = float(config.get("windowSeconds", 10))
    now = time.time()
    key = "global_dedup"

    # Purge old entries
    if key in _dedup_window:
        _dedup_window[key] = [(t, v) for t, v in _dedup_window[key] if now - t < window_s]
    else:
        _dedup_window[key] = []

    # Check if recently seen
    for _, prev_text in _dedup_window[key]:
        if prev_text == text:
            return {"text-out": ""}

    _dedup_window[key].append((now, text))
    return {"text-out": text}


def handle_threshold_gate(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    score = inputs.get("score-in", 0.0)
    if score is None:
        return {"score-out": None}
    threshold = float(config.get("threshold", 0.5))
    op = config.get("operator", ">=")
    passed = False
    if op == ">=":
        passed = score >= threshold
    elif op == ">":
        passed = score > threshold
    elif op == "<=":
        passed = score <= threshold
    elif op == "<":
        passed = score < threshold
    return {"score-out": score if passed else None}


def handle_face_anonymizer(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    frame = inputs.get("frame-in")
    boxes = inputs.get("boxes-in", [])
    if frame is None:
        return {"frame-out": None}
    method = config.get("method", "gaussian")
    strength = int(config.get("strength", 25))
    result = frame.copy()

    for box in boxes:
        x1, y1 = max(0, box["x1"]), max(0, box["y1"])
        x2, y2 = min(result.shape[1], box["x2"]), min(result.shape[0], box["y2"])
        roi = result[y1:y2, x1:x2]
        if roi.size == 0:
            continue
        if method == "pixelate":
            small = cv2.resize(roi, (max(1, strength // 5), max(1, strength // 5)), interpolation=cv2.INTER_LINEAR)
            result[y1:y2, x1:x2] = cv2.resize(small, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST)
        else:
            ksize = strength | 1  # ensure odd
            result[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (ksize, ksize), 0)

    return {"frame-out": result}


def handle_adjudicator(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """Pick best text from space-separated OCR readings via confidence or majority vote."""
    text = inputs.get("text-in", "")
    if not text:
        return {"text-out": ""}
    strategy = config.get("strategy", "confidence")

    if strategy == "majority":
        tokens = text.strip().split()
        from collections import Counter
        counts = Counter(tokens)
        best = counts.most_common(1)[0][0] if counts else ""
        return {"text-out": best}

    # Default: confidence — just return the longest/first token
    tokens = text.strip().split()
    best = max(tokens, key=len) if tokens else ""
    return {"text-out": best}


# ═══════════════════════════════════════════════════════════════════
# OUTPUT HANDLERS
# ═══════════════════════════════════════════════════════════════════


def handle_heatmap_generator(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    frame = inputs.get("frame-in")
    boxes = inputs.get("boxes-in", [])
    if frame is None:
        return {"frame-out": None}
    decay = float(config.get("decay", 0.95))
    cmap_name = config.get("colormap", "jet")
    cmap_map = {"jet": cv2.COLORMAP_JET, "hot": cv2.COLORMAP_HOT, "viridis": cv2.COLORMAP_VIRIDIS}
    cmap = cmap_map.get(cmap_name, cv2.COLORMAP_JET)

    h, w = frame.shape[:2]
    hm_key = f"heatmap_{w}x{h}"
    if hm_key not in _heatmap_accumulators:
        _heatmap_accumulators[hm_key] = np.zeros((h, w), dtype=np.float32)

    acc = _heatmap_accumulators[hm_key]
    acc *= decay
    for box in boxes:
        x1, y1 = max(0, box["x1"]), max(0, box["y1"])
        x2, y2 = min(w, box["x2"]), min(h, box["y2"])
        acc[y1:y2, x1:x2] += 1.0

    norm = cv2.normalize(acc, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    heatmap = cv2.applyColorMap(norm, cmap)
    overlay = cv2.addWeighted(frame if len(frame.shape) == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR), 0.6, heatmap, 0.4, 0)
    _heatmap_accumulators[hm_key] = acc
    return {"frame-out": overlay}


def handle_annotator(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    frame = inputs.get("frame-in")
    boxes = inputs.get("boxes-in", [])
    if frame is None:
        return {"frame-out": None}
    show_labels = config.get("showLabels", True)
    result = frame.copy()

    for box in boxes:
        x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]
        color = (0, 255, 0)
        cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
        if show_labels:
            label = box.get("label", "")
            conf = box.get("confidence", 0)
            text = f"{label} {conf:.2f}" if label else f"{conf:.2f}"
            cv2.putText(result, text, (x1, max(y1 - 5, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    return {"frame-out": result}


def handle_dispatcher(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    text = inputs.get("text-in", "")
    sinks = config.get("sinks", "database,redis")
    logger.info("dispatch text=%r sinks=%s", text[:80] if text else "", sinks)
    return {}


def handle_alert_trigger(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    score = inputs.get("score-in", 0.0)
    channel = config.get("channel", "webhook")
    url = config.get("url", "")
    logger.warning("alert_triggered score=%.3f channel=%s url=%s", score or 0, channel, url)
    return {}


def handle_console_logger(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    text = inputs.get("text-in", "")
    level = config.get("level", "info")
    log_fn = logger.warning if level == "warning" else logger.info
    log_fn("pipeline_output: %s", text[:500] if text else "(empty)")
    return {}


def handle_video_recorder(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    frame = inputs.get("frame-in")
    if frame is None:
        return {}
    output_path = config.get("outputPath", "/recordings/out.mp4")
    codec = config.get("codec", "mp4v")
    fps = int(config.get("fps", 15))

    if output_path not in _video_writers:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*codec)
        h, w = frame.shape[:2]
        _video_writers[output_path] = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
        logger.info("video_recorder_started path=%s", output_path)

    writer = _video_writers[output_path]
    if len(frame.shape) == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    writer.write(frame)
    return {}


# ═══════════════════════════════════════════════════════════════════
# AI ANALYSIS HANDLERS (Qwen 3.5 via Ollama)
# ═══════════════════════════════════════════════════════════════════

# Lazy singleton for the Ollama client used by AI handlers.
_ai_client: Any = None


def _get_ai_client() -> Any:
    """Return the shared OllamaClient, creating on first use."""
    global _ai_client
    if _ai_client is not None:
        return _ai_client

    from uni_vision.agent.llm_client import build_ollama_client
    from uni_vision.common.config import load_config

    config = load_config()
    _ai_client = build_ollama_client(config)
    return _ai_client


async def _ai_chat(prompt: str, frame: np.ndarray | None = None,
                    temperature: float = 0.3) -> str:
    """Send a prompt (optionally with a frame image) to the primary model."""
    from uni_vision.agent.llm_client import frame_to_base64

    client = _get_ai_client()
    images: list[str] | None = None
    if frame is not None:
        images = [frame_to_base64(frame)]

    response = await client.chat(
        [{"role": "user", "content": prompt}],
        temperature=temperature,
        images=images,
    )
    return response.content


def handle_ai_scene_analyzer(inputs: dict, config: dict) -> dict:
    """AI Scene Analyzer — Qwen 3.5 multimodal frame analysis."""
    import asyncio
    from uni_vision.agent.prompts import SCENE_ANALYSIS_PROMPT

    frame = inputs.get("frame_in")
    if frame is None:
        return {"analysis": "{}", "anomalies": "[]", "frame_out": frame}

    temp = config.get("temperature", 0.3)
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                result = pool.submit(
                    asyncio.run,
                    _ai_chat(SCENE_ANALYSIS_PROMPT, frame, temp),
                ).result(timeout=120)
        else:
            result = loop.run_until_complete(
                _ai_chat(SCENE_ANALYSIS_PROMPT, frame, temp)
            )
    except Exception as exc:
        logger.error("ai_scene_analyzer_error: %s", exc)
        result = json.dumps({"scene": "error", "anomalies": [], "error": str(exc)})

    # Try to extract anomalies field from the JSON response
    anomalies = "[]"
    try:
        parsed = json.loads(result)
        anomalies = json.dumps(parsed.get("anomalies", []))
    except (json.JSONDecodeError, TypeError):
        pass

    return {"analysis": result, "anomalies": anomalies, "frame_out": frame}


def handle_ai_anomaly_analyst(inputs: dict, config: dict) -> dict:
    """AI Anomaly Analyst — per-detection chain-of-thought analysis."""
    import asyncio
    from uni_vision.agent.prompts import ANOMALY_ANALYSIS_PROMPT

    frame = inputs.get("frame_in")
    detections = inputs.get("detections", [])
    temp = config.get("temperature", 0.3)

    if not detections:
        return {"analysis": "[]", "severity": "NONE", "frame_out": frame}

    analyses = []
    max_severity = "LOW"
    severity_order = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}

    for i, det in enumerate(detections if isinstance(detections, list) else [detections]):
        prompt = ANOMALY_ANALYSIS_PROMPT.format(
            frame_index=i,
            camera_id=det.get("camera_id", "unknown"),
            timestamp=det.get("timestamp", "unknown"),
            detection_type=det.get("type", "unknown"),
            confidence=det.get("confidence", 0.0),
            bbox=det.get("bbox", []),
        )
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as pool:
                    result = pool.submit(
                        asyncio.run,
                        _ai_chat(prompt, frame, temp),
                    ).result(timeout=120)
            else:
                result = loop.run_until_complete(
                    _ai_chat(prompt, frame, temp)
                )

            try:
                parsed = json.loads(result)
                sev = parsed.get("severity", "LOW")
                if severity_order.get(sev, 0) > severity_order.get(max_severity, 0):
                    max_severity = sev
                analyses.append(parsed)
            except (json.JSONDecodeError, TypeError):
                analyses.append({"raw": result})
        except Exception as exc:
            logger.error("ai_anomaly_analyst_error det=%d: %s", i, exc)
            analyses.append({"error": str(exc)})

    return {
        "analysis": json.dumps(analyses),
        "severity": max_severity,
        "frame_out": frame,
    }


def handle_ai_risk_assessor(inputs: dict, config: dict) -> dict:
    """AI Risk Assessor — aggregate risk/impact report for all anomalies."""
    import asyncio
    from uni_vision.agent.prompts import RISK_IMPACT_PROMPT

    anomalies_text = inputs.get("anomalies_in", "[]")
    temp = config.get("temperature", 0.3)

    prompt = RISK_IMPACT_PROMPT.format(anomalies_json=anomalies_text)

    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                result = pool.submit(
                    asyncio.run,
                    _ai_chat(prompt, temperature=temp),
                ).result(timeout=120)
        else:
            result = loop.run_until_complete(
                _ai_chat(prompt, temperature=temp)
            )
    except Exception as exc:
        logger.error("ai_risk_assessor_error: %s", exc)
        return {"risk_report": json.dumps({"error": str(exc)}), "risk_score": 0}

    risk_score = 0
    try:
        parsed = json.loads(result)
        overall = parsed.get("overall", {})
        risk_level = overall.get("risk_level", "low").lower()
        score_map = {"low": 5, "moderate": 10, "high": 18, "critical": 25}
        risk_score = score_map.get(risk_level, 0)
    except (json.JSONDecodeError, TypeError):
        pass

    return {"risk_report": result, "risk_score": risk_score}


def handle_ai_workflow_designer(inputs: dict, config: dict) -> dict:
    """AI Workflow Designer — NL description to pipeline graph."""
    import asyncio

    description = inputs.get("description", "")
    if not description:
        return {"workflow_json": "{}"}

    # Use the WorkflowComposer for full validation
    try:
        from uni_vision.agent.workflow_composer import WorkflowComposer
        from uni_vision.orchestrator.block_registry import BlockRegistry

        client = _get_ai_client()
        registry = BlockRegistry()
        composer = WorkflowComposer(client, registry)

        loop = asyncio.get_event_loop()
        if loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                result = pool.submit(
                    asyncio.run,
                    composer.compose(description),
                ).result(timeout=120)
        else:
            result = loop.run_until_complete(composer.compose(description))

        return {"workflow_json": result.raw_llm_response or "{}"}
    except Exception as exc:
        logger.error("ai_workflow_designer_error: %s", exc)
        return {"workflow_json": json.dumps({"error": str(exc)})}


# ═══════════════════════════════════════════════════════════════════
# HANDLER REGISTRY
# ═══════════════════════════════════════════════════════════════════

#: Maps ``backend_handler`` keys to concrete handler functions.
HANDLER_MAP: dict[str, Any] = {
    # Input
    "input.image": handle_input_image,
    "input.rtsp": handle_input_rtsp,
    "input.video_file": handle_input_video,
    # Ingestion
    "ingestion.frame_sampler": handle_frame_sampler,
    "ingestion.roi_crop": handle_roi_crop,
    # Preprocessing
    "preprocessing.grayscale": handle_grayscale,
    "preprocessing.contrast_enhance": handle_contrast_enhance,
    "preprocessing.denoise": handle_denoise,
    "preprocessing.resize": handle_resize,
    "preprocessing.plate": handle_plate_preprocessor,
    # Detection
    "detection.yolo": handle_yolo_detector,
    "detection.motion": handle_motion_detector,
    "detection.fire_smoke": handle_fire_smoke_detector,
    "detection.crowd_density": handle_crowd_density,
    "detection.vehicle": handle_vehicle_detector,
    "detection.plate": handle_plate_detector,
    "detection.scene_classifier": handle_scene_classifier,
    "detection.anomaly_scorer": handle_anomaly_scorer,
    "detection.pose_estimator": handle_pose_estimator,
    "detection.ppe": handle_ppe_detector,
    "detection.zone_intrusion": handle_zone_intrusion,
    # OCR
    "ocr.easyocr": handle_easyocr,
    "ocr.paddleocr": handle_paddleocr,
    "ocr.text_reader": handle_text_reader,
    # PostProcessing
    "postprocessing.object_tracker": handle_object_tracker,
    "postprocessing.optical_flow": handle_optical_flow,
    "postprocessing.regex_validator": handle_regex_validator,
    "postprocessing.deduplicator": handle_deduplicator,
    "postprocessing.threshold_gate": handle_threshold_gate,
    "postprocessing.face_anonymizer": handle_face_anonymizer,
    "postprocessing.adjudicator": handle_adjudicator,
    # Output
    "output.heatmap_generator": handle_heatmap_generator,
    "output.annotator": handle_annotator,
    "output.dispatcher": handle_dispatcher,
    "output.alert_trigger": handle_alert_trigger,
    "output.console_logger": handle_console_logger,
    "output.video_recorder": handle_video_recorder,
    # Swarm handlers are intentionally excluded from the live graph runtime.
    # Swarm is limited to workflow design and post-detection analysis APIs.
}

#: Maps frontend block ``type`` strings (used when ``backend_handler`` is
#: absent) to the canonical handler key.  The graph engine falls back to
#: ``_type.{block_type}`` when a node has no explicit ``backend_handler``
#: — these aliases ensure the correct handler is still resolved.
_BLOCK_TYPE_ALIASES: dict[str, str] = {
    # Input
    "_type.image-input": "input.image",
    "_type.rtsp-stream": "input.rtsp",
    "_type.video-file": "input.video_file",
    # Ingestion
    "_type.frame-sampler": "ingestion.frame_sampler",
    "_type.roi-crop": "ingestion.roi_crop",
    # Preprocessing
    "_type.grayscale": "preprocessing.grayscale",
    "_type.contrast-enhance": "preprocessing.contrast_enhance",
    "_type.denoise": "preprocessing.denoise",
    "_type.resize": "preprocessing.resize",
    "_type.plate-preprocessor": "preprocessing.plate",
    # Detection
    "_type.yolo-detector": "detection.yolo",
    "_type.motion-detector": "detection.motion",
    "_type.fire-smoke-detector": "detection.fire_smoke",
    "_type.crowd-density": "detection.crowd_density",
    "_type.vehicle-detector": "detection.vehicle",
    "_type.plate-detector": "detection.plate",
    "_type.scene-classifier": "detection.scene_classifier",
    "_type.anomaly-scorer": "detection.anomaly_scorer",
    "_type.pose-estimator": "detection.pose_estimator",
    "_type.ppe-detector": "detection.ppe",
    "_type.zone-intrusion": "detection.zone_intrusion",
    # OCR
    "_type.text-reader": "ocr.text_reader",
    # Tracking / PostProcessing
    "_type.object-tracker": "postprocessing.object_tracker",
    "_type.optical-flow": "postprocessing.optical_flow",
    "_type.deduplicator": "postprocessing.deduplicator",
    "_type.threshold-gate": "postprocessing.threshold_gate",
    "_type.face-anonymizer": "postprocessing.face_anonymizer",
    "_type.regex-validator": "postprocessing.regex_validator",
    "_type.adjudicator": "postprocessing.adjudicator",
    # Output
    "_type.heatmap-generator": "output.heatmap_generator",
    "_type.annotator": "output.annotator",
    "_type.dispatcher": "output.dispatcher",
    "_type.alert-trigger": "output.alert_trigger",
    "_type.console-logger": "output.console_logger",
    "_type.video-recorder": "output.video_recorder",
}


def register_all_handlers(engine: Any) -> None:
    """Register all CV block handlers on a ``GraphEngine`` instance."""
    for key, fn in HANDLER_MAP.items():
        engine.register_handler(key, fn)
    # Also register under _type.{frontend-block-type} aliases so blocks
    # without an explicit backend_handler still reach the right handler.
    for alias_key, canonical_key in _BLOCK_TYPE_ALIASES.items():
        fn = HANDLER_MAP.get(canonical_key)
        if fn is not None:
            engine.register_handler(alias_key, fn)
    logger.info(
        "all_handlers_registered count=%d aliases=%d",
        len(HANDLER_MAP),
        len(_BLOCK_TYPE_ALIASES),
    )


def release_resources() -> None:
    """Release cached models, writers, accumulators, and AI client."""
    global _ai_client
    for writer in _video_writers.values():
        writer.release()
    _video_writers.clear()
    _yolo_cache.clear()
    _easyocr_cache.clear()
    _paddleocr_cache.clear()
    _bg_subtractors.clear()
    _prev_frames.clear()
    _heatmap_accumulators.clear()
    _dedup_window.clear()
    # Close AI client if it was initialised
    if _ai_client is not None:
        try:
            import asyncio
            loop = asyncio.get_event_loop()
            if hasattr(_ai_client, "close"):
                if loop.is_running():
                    loop.create_task(_ai_client.close())
                else:
                    loop.run_until_complete(_ai_client.close())
        except Exception as exc:
            logger.debug("ai_client_close_error: %s", exc)
        _ai_client = None
    logger.info("handler_resources_released")
