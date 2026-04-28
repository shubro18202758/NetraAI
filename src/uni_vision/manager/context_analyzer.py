"""Context Analyzer — determines what CV capabilities a frame requires.

This module provides heuristic analysis:

Uses basic image stats (resolution, brightness, motion hint) and
camera metadata to infer the scene type and required CV capabilities.
No LLM is used — all scene classification is rule-based.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import structlog

from uni_vision.components.base import ComponentCapability
from uni_vision.manager.schemas import (
    DiscoveryQuery,
    FrameContext,
    SceneType,
    TaskPriority,
)

log = structlog.get_logger(__name__)


# ── Scene heuristics (seed hints — NOT the ceiling) ──────────────

# Camera ID patterns that hint at scene type
_CAMERA_HINTS: dict[str, SceneType] = {
    "traffic": SceneType.TRAFFIC,
    "highway": SceneType.TRAFFIC,
    "parking": SceneType.PARKING,
    "gate": SceneType.PARKING,
    "indoor": SceneType.INDOOR,
    "warehouse": SceneType.INDUSTRIAL,
    "factory": SceneType.INDUSTRIAL,
}

# Scene → default required capabilities (SEED KNOWLEDGE — used as fast-path
# fallback when LLM is not available.  NOT an upper bound on what the
# system can discover.)
_SCENE_CAPABILITIES: dict[SceneType, frozenset[ComponentCapability]] = {
    SceneType.TRAFFIC: frozenset(
        {
            ComponentCapability.VEHICLE_DETECTION,
            ComponentCapability.PLATE_DETECTION,
            ComponentCapability.PLATE_OCR,
            ComponentCapability.TRACKING,
        }
    ),
    SceneType.PARKING: frozenset(
        {
            ComponentCapability.VEHICLE_DETECTION,
            ComponentCapability.PLATE_DETECTION,
            ComponentCapability.PLATE_OCR,
        }
    ),
    SceneType.SURVEILLANCE: frozenset(
        {
            ComponentCapability.PERSON_DETECTION,
            ComponentCapability.FACE_DETECTION,
            ComponentCapability.TRACKING,
        }
    ),
    SceneType.INDUSTRIAL: frozenset(
        {
            ComponentCapability.OBJECT_DETECTION,
            ComponentCapability.ANOMALY_DETECTION,
        }
    ),
    SceneType.INDOOR: frozenset(
        {
            ComponentCapability.PERSON_DETECTION,
            ComponentCapability.SCENE_CLASSIFICATION,
        }
    ),
    SceneType.UNKNOWN: frozenset(
        {
            ComponentCapability.OBJECT_DETECTION,
            ComponentCapability.ANOMALY_DETECTION,
            ComponentCapability.SCENE_CLASSIFICATION,
        }
    ),
    SceneType.GENERAL: frozenset(
        {
            ComponentCapability.OBJECT_DETECTION,
            ComponentCapability.ANOMALY_DETECTION,
            ComponentCapability.SCENE_CLASSIFICATION,
        }
    ),
}


class ContextAnalyzer:
    """Analyze frames to determine required CV pipeline capabilities.

    Parameters
    ----------
    llm_client:
        Optional async LLM client for deep analysis.  If None, only
        heuristic analysis is available.
    default_scene:
        Fallback scene type when heuristics can't determine one.
    """

    def __init__(
        self,
        llm_client: Any | None = None,
        *,
        default_scene: SceneType = SceneType.UNKNOWN,
    ) -> None:
        self._llm = llm_client
        self._default_scene = default_scene

        # Cache of camera_id → last-seen scene type
        self._camera_scene_cache: dict[str, SceneType] = {}

    # ── Public API ────────────────────────────────────────────────

    async def analyze(
        self,
        frame: np.ndarray,
        *,
        camera_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        use_llm: bool = False,
    ) -> FrameContext:
        """Analyze a frame and return a FrameContext.

        Parameters
        ----------
        frame:
            BGR or RGB numpy array.
        camera_id:
            Source camera identifier (used for hint lookup).
        metadata:
            Additional metadata (e.g., GPS, timestamp).
        use_llm:
            If True, use Gemma 4 E2B for deep scene understanding.
        """
        metadata = metadata or {}

        # Heuristic path
        scene = self._heuristic_scene(frame, camera_id)

        if use_llm and self._llm is not None:
            llm_ctx = await self._llm_analysis(frame, camera_id, metadata)
            if llm_ctx is not None:
                return llm_ctx

        required = set(_SCENE_CAPABILITIES.get(scene, frozenset()))
        optional = self._optional_capabilities(frame, scene)

        context = FrameContext(
            scene_type=scene,
            required_capabilities=frozenset(required),
            optional_capabilities=frozenset(optional),
            priority=self._infer_priority(scene, metadata),
            camera_id=camera_id or "unknown",
            metadata=metadata,
        )

        # Update cache
        if camera_id:
            self._camera_scene_cache[camera_id] = scene

        log.info(
            "context_analyzed",
            scene=scene.value,
            required=[c.value for c in required],
            camera_id=camera_id,
        )
        return context

    # ── Heuristic analysis ────────────────────────────────────────

    def _heuristic_scene(
        self,
        frame: np.ndarray,
        camera_id: str | None,
    ) -> SceneType:
        """Infer scene type from camera ID hints and image stats."""
        # 1. Camera ID hint
        if camera_id:
            # Check cache first
            if camera_id in self._camera_scene_cache:
                return self._camera_scene_cache[camera_id]

            # Check keyword hints
            cam_lower = camera_id.lower()
            for keyword, scene in _CAMERA_HINTS.items():
                if keyword in cam_lower:
                    return scene

        # 2. Image statistics heuristics
        h, w = frame.shape[:2]
        brightness = float(np.mean(frame))

        # Wide aspect ratio + outdoor brightness — don't assume traffic
        # for uploaded videos; default to UNKNOWN so we get broad detection.
        w / max(h, 1)

        # Dark scene → surveillance at night
        if brightness < 40:
            return SceneType.SURVEILLANCE

        # Very high brightness with warm tones could indicate fire/industrial
        if brightness > 150 and frame.shape[2] >= 3:
            # Check red-channel dominance (fire heuristic)
            mean_bgr = np.mean(frame, axis=(0, 1))
            if len(mean_bgr) >= 3 and mean_bgr[2] > mean_bgr[0] * 1.3:
                return SceneType.INDUSTRIAL

        return self._default_scene

    def _optional_capabilities(
        self,
        frame: np.ndarray,
        scene: SceneType,
    ) -> set[ComponentCapability]:
        """Suggest optional capabilities based on frame quality."""
        optional: set[ComponentCapability] = set()

        h, w = frame.shape[:2]

        # Low resolution → suggest super resolution
        if max(h, w) < 480:
            optional.add(ComponentCapability.SUPER_RESOLUTION)

        # Potentially noisy image → denoising
        brightness = float(np.mean(frame))
        if brightness < 50:
            optional.add(ComponentCapability.IMAGE_ENHANCE)

        return optional

    # ── LLM-assisted analysis — DISABLED (manual CV mode) ─────────

    async def _llm_analysis(
        self,
        frame: np.ndarray,
        camera_id: str | None,
        metadata: dict[str, Any],
    ) -> FrameContext | None:
        """Placeholder — LLM analysis is disabled in pure-CV mode.

        Always returns None, causing the caller to fall back to
        heuristic-based scene classification.
        """
        return None

    @staticmethod
    def _match_capability(name: str) -> ComponentCapability | None:
        """Attempt to match a free-form capability name to the enum.

        Returns the enum member if matched, else None (dynamic cap).
        """
        # Direct value match
        normalized = name.lower().strip().replace(" ", "_").replace("-", "_")
        for member in ComponentCapability:
            if member.value == normalized:
                return member
        # Also check enum member names (e.g., "VEHICLE_DETECTION")
        for member in ComponentCapability:
            if member.name.lower() == normalized:
                return member
        return None

    # ── Helpers ────────────────────────────────────────────────────

    @staticmethod
    def _infer_priority(
        scene: SceneType,
        metadata: dict[str, Any],
    ) -> TaskPriority:
        """Infer task priority from scene type and metadata."""
        if metadata.get("alert") or metadata.get("alarm"):
            return TaskPriority.CRITICAL
        if scene == SceneType.TRAFFIC:
            return TaskPriority.HIGH
        if scene == SceneType.SURVEILLANCE:
            return TaskPriority.HIGH
        return TaskPriority.NORMAL
