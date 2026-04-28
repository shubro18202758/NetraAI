"""Qwen 3.5 autonomous anomaly detection pipeline.

Six-phase autonomous agent that receives a natural-language prompt,
plans a detection strategy, scouts a sample frame, dynamically
acquires models/packages from the internet, processes video frames,
produces structured analysis, and flushes all resources.

Phases
------
1. **PLAN**    – Swarm analyses prompt → decides anomaly type + approach
2. **SCOUT**   – Swarm examines a sample frame → refines the plan
3. **ACQUIRE** – Download models / install packages dynamically
4. **DETECT**  – Run acquired models on video frames, flag anomalies
5. **ANALYSE** – Swarm produces CoT + risk + impact analysis
6. **CLEANUP** – Flush every acquired resource to free memory
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from uni_vision.agent.dynamic_executor import (
    Detection,
    OpenCVExecutor,
    UltralyticsExecutor,
    create_executor,
)
from uni_vision.agent.llm_client import OllamaClient, frame_to_base64
from uni_vision.agent.resource_manager import ResourceManager
from uni_vision.orchestrator.pipeline_events import (
    PipelineEvent,
    PipelineEventBroadcaster,
    _draw_bounding_boxes,
    _encode_thumbnail,
)

logger = logging.getLogger(__name__)


# ── Tech-stack introspection helpers ─────────────────────────────

def _get_package_version(name: str) -> str:
    """Return installed version of a package, or 'n/a'."""
    try:
        from importlib.metadata import version as _ver
        return _ver(name)
    except Exception:
        return "n/a"


def _collect_runtime_techstack() -> list[dict[str, Any]]:
    """Snapshot of Python packages actively loaded for CV inference."""
    items: list[dict[str, Any]] = []

    # Core always-loaded
    for pkg, category in [
        ("numpy", "array-processing"),
        ("opencv-python-headless", "computer-vision"),
    ]:
        items.append({
            "name": pkg.replace("-", "_"),
            "display": pkg,
            "version": _get_package_version(pkg),
            "category": category,
            "role": "core",
        })

    # Optional inference libs — only report if actually imported
    import sys
    optional = [
        ("torch", "torch", "deep-learning-framework", "PyTorch runtime"),
        ("ultralytics", "ultralytics", "object-detection", "YOLOv8/v11 inference"),
        ("transformers", "transformers", "transformer-models", "HuggingFace Transformers"),
        ("PIL", "Pillow", "image-processing", "PIL image handling"),
        ("onnxruntime", "onnxruntime-gpu", "inference-runtime", "ONNX Runtime"),
        ("easyocr", "easyocr", "ocr", "EasyOCR text recognition"),
        ("huggingface_hub", "huggingface_hub", "model-hub", "HuggingFace Hub downloads"),
        ("pynvml", "pynvml", "gpu-monitoring", "NVIDIA GPU memory manager"),
    ]
    for mod, pkg, category, role in optional:
        if mod in sys.modules:
            items.append({
                "name": pkg,
                "display": pkg,
                "version": _get_package_version(pkg),
                "category": category,
                "role": role,
            })

    return items


# ── Prompt templates ──────────────────────────────────────────────

AUTONOMOUS_PLAN_PROMPT = """\
You are an autonomous anomaly detection agent powered by Qwen 3.5.
Plan how to detect anomalies in a video based on the user's description.

User request: {prompt}

Available executor types:
- "ultralytics" — for YOLO-based object detection models on HuggingFace \
(fire, smoke, weapons, PPE, vehicles, animals, floods, etc.)
- "huggingface_pipeline" — for HuggingFace transformers models \
(image-classification, object-detection, zero-shot-image-classification)
- "opencv" — for built-in CV methods (background_subtraction, \
color_detection, brightness_anomaly, edge_anomaly)

For YOLO models: search HuggingFace for specialised .pt models.
For HuggingFace classifiers: use well-known repos like \
"google/vit-base-patch16-224" or "openai/clip-vit-base-patch32".
For OpenCV methods: specify method name and parameters.

Output ONLY valid JSON — no markdown, no commentary:
{{
  "anomaly_type": "what to detect",
  "description": "human-readable strategy description",
  "approach": "detailed detection approach",
  "resources": [
    {{
      "type": "pip_package | huggingface_model | torch_hub_model",
      "identifier": "package name or HuggingFace repo_id",
      "filename": "specific file for HF downloads or null",
      "version": "pip version or null",
      "reason": "why needed"
    }}
  ],
  "executor": {{
    "type": "ultralytics | huggingface_pipeline | opencv",
    "task": "object-detection | image-classification | segmentation | anomaly-scoring",
    "model_identifier": "which resource provides the model",
    "target_labels": ["labels indicating anomaly"],
    "confidence_threshold": 0.15,
    "method": "opencv method name if type=opencv else null",
    "parameters": {{}}
  }},
  "preprocessing": {{
    "resize": [640, 640],
    "fps_sample": 2
  }},
  "reasoning": "step-by-step thinking for this plan"
}}
"""

AUTONOMOUS_SCOUT_PROMPT = """\
You are an autonomous anomaly detection agent examining a sample \
video frame to refine your detection plan.

User request: {prompt}

Your initial plan:
{plan_json}

Based on the visual content of this frame:
1. Confirm or refine your detection approach.
2. Adjust models and packages if needed.
3. Tune confidence threshold for scene complexity.

Output the REFINED plan as valid JSON in the SAME format. \
If no changes needed, return the original plan unchanged.
"""

AUTONOMOUS_ANALYSE_PROMPT = """\
You are an industrial-grade anomaly analysis engine. Anomalies have been \
detected during autonomous video surveillance processing. Produce a \
comprehensive, expert-level structured report combining BOTH technical \
system analysis AND real-world situational context analysis.

User request: {prompt}
Detection plan: {plan_summary}
Total frames processed: {total_frames}
Frames with anomalies: {anomaly_frames}

Detection results (first anomalies):
{detections_json}

Tech-stack packages loaded during processing:
{techstack_json}

Inference performance data:
{inference_stats_json}

Executor / model configuration:
{executor_info_json}

Resources acquired for this pipeline run:
{resources_json}

CRITICAL INSTRUCTIONS:
1. Analyse the REAL-WORLD CONTEXT of the detected anomaly — not just \
   which model component flagged it, but what is actually happening \
   in the scene (e.g. "active fire spreading across vegetation" not \
   just "fire class detected with 0.4 confidence").
2. Provide PREDICTIVE CONSEQUENCE MODELLING: given the anomaly type and \
   context, predict what will likely happen at T+5 minutes, T+30 minutes, \
   and T+1 hour if the anomaly is NOT addressed immediately.
3. Provide EVIDENCE from specific frame indices and confidence patterns.
4. Assign severity using real-world industrial safety standards \
   (NFPA, OSHA, ISO 31000, IEC 61508 as applicable).
5. Recommend concrete OPERATIONAL RESPONSE steps (emergency protocols, \
   personnel actions, equipment needed) — not just software config tweaks.
6. In the "technicalities" section, report the COMPLETE end-to-end \
   tech stack used: Qwen 3.5 as the autonomous orchestrator (decides \
   workflow, pulls resources — but NEVER processes frames itself), \
   the specific inference engine/executor, all Python packages loaded \
   with exact versions, models acquired, and the 6-phase processing \
   pipeline (PLAN → SCOUT → ACQUIRE → DETECT → ANALYSE → CLEANUP).
7. In "performance_metrics", provide quantitative assessment of \
   detection quality: estimate precision, recall, F1 based on \
   confidence distributions; report actual inference speed from the \
   provided stats; assess false positive/negative likelihood.

Do NOT use <think> tags. Output ONLY valid JSON:
{{
  "anomaly_description": "detailed description of the real-world event \
observed — what is happening in the scene, not just detection metadata",
  "chain_of_thought": [
    "Step 1: Scene Assessment — describe what the video shows",
    "Step 2: Anomaly Characterisation — type, behaviour pattern, spread",
    "Step 3: Evidence Correlation — frame indices, confidence trends, \
spatial distribution",
    "Step 4: Contextual Risk Evaluation — real-world severity given \
the environment",
    "Step 5: Predictive Trajectory — what happens if unaddressed",
    "Step 6: Response Recommendation — operational actions required"
  ],
  "risk_level": "LOW | MEDIUM | HIGH | CRITICAL",
  "risk_analysis": {{
    "likelihood_of_escalation": "low | moderate | high",
    "impact_severity": "minor | moderate | severe | catastrophic",
    "risk_score": 0,
    "affected_areas": [],
    "escalation_potential": "description of how situation could worsen",
    "industry_standards_referenced": ["list applicable standards \
e.g. NFPA 72, ISO 31000"],
    "confidence_assessment": "assessment of detection reliability \
based on confidence scores and frame coverage"
  }},
  "impact_analysis": {{
    "immediate_impact": "what is happening RIGHT NOW in the scene",
    "cascading_effects": [],
    "mitigation_actions": [],
    "long_term_recommendations": []
  }},
  "situational_context": {{
    "scene_description": "detailed description of the environment/scene",
    "anomaly_behaviour": "how the anomaly is behaving — static, \
spreading, intermittent, intensifying",
    "environmental_factors": ["factors that could worsen or mitigate \
the anomaly — wind, terrain, proximity to structures/people"],
    "critical_observations": ["key frame-level observations with \
frame indices"]
  }},
  "predictive_assessment": {{
    "t_plus_5min": "predicted state of the anomaly in 5 minutes if \
unaddressed",
    "t_plus_30min": "predicted state in 30 minutes if unaddressed",
    "t_plus_1hr": "predicted state in 1 hour if unaddressed",
    "worst_case_scenario": "worst realistic outcome if completely \
unaddressed",
    "intervention_window": "estimated time window for effective \
intervention before situation becomes uncontrollable"
  }},
  "operational_response": {{
    "immediate_actions": ["concrete emergency actions to take NOW — \
personnel deployment, equipment, evacuation"],
    "resource_requirements": ["specific resources needed — fire \
engines, hazmat teams, medical units"],
    "notification_chain": ["who should be notified in priority \
order — control room, emergency services, management"],
    "containment_strategy": "recommended approach to contain the \
anomaly before it escalates"
  }},
  "technicalities": {{
    "orchestrator": {{
      "name": "Qwen 3.5",
      "variant": "model variant e.g. qwen-3-5",
      "role": "Autonomous workflow orchestrator — decides detection \
strategy, acquires resources, coordinates pipeline phases. Does NOT \
process video frames directly."
    }},
    "processing_pipeline": [
      "PLAN: Qwen 3.5 analyses prompt and decides anomaly type + approach",
      "SCOUT: Qwen 3.5 examines sample frame to refine detection plan",
      "ACQUIRE: Downloads/installs required models and packages",
      "DETECT: Inference engine processes video frames for anomaly detection",
      "ANALYSE: Qwen 3.5 produces comprehensive analysis report",
      "CLEANUP: All acquired resources flushed from memory"
    ],
    "packages_used": [
      {{"name": "package_name", "version": "x.y.z", "category": \
"category", "role": "what this package does in the pipeline"}}
    ],
    "models_used": [
      {{"name": "model name or path", "type": "model type e.g. \
huggingface_model", "framework": "inference framework e.g. ultralytics"}}
    ],
    "inference_engine": {{
      "executor_type": "executor type used",
      "task": "detection task type",
      "model_identifier": "specific model used",
      "confidence_threshold": 0.0,
      "target_labels": []
    }},
    "hardware_utilization": "description of compute resources used \
(GPU model if available, CPU fallback, memory usage)"
  }},
  "performance_metrics": {{
    "detection_accuracy_assessment": "qualitative assessment of \
detection accuracy based on confidence distribution and frame evidence",
    "precision_estimate": 0.0,
    "recall_estimate": 0.0,
    "f1_score_estimate": 0.0,
    "avg_inference_ms": 0.0,
    "processing_fps": 0.0,
    "confidence_analysis": {{
      "mean": 0.0,
      "std_dev": 0.0,
      "min": 0.0,
      "max": 0.0
    }},
    "spatial_coverage": "assessment of detection spatial distribution \
across frames",
    "temporal_consistency": "assessment of detection temporal patterns \
— sporadic vs sustained",
    "false_positive_assessment": "estimated false positive likelihood \
based on confidence patterns",
    "false_negative_assessment": "estimated false negative likelihood \
— what might have been missed"
  }},
  "summary": "one-paragraph executive summary combining technical \
findings with real-world situational assessment and urgency level"
}}
"""
AUTONOMOUS_ANALYSE_NO_DETECTIONS_PROMPT = """\
You are an industrial-grade anomaly analysis engine. The autonomous \
anomaly detection pipeline finished processing a video but found no \
definitive anomaly detections.

User request: {prompt}
Detection plan: {plan_summary}
Total frames processed: {total_frames}
Executor used: {executor_type}

Tech-stack packages loaded during processing:
{techstack_json}

Inference performance data:
{inference_stats_json}

Executor / model configuration:
{executor_info_json}

Resources acquired for this pipeline run:
{resources_json}

Despite no anomalies being detected, provide an expert-level thorough \
analysis that covers BOTH the technical detection assessment AND the \
real-world situational context. Consider:
- Was the detection approach appropriate for this anomaly type?
- Could anomalies have been missed (false negatives)?
- What is the confidence level of the negative result?
- What does the VIDEO SCENE itself look like — are there any \
  environmental risk factors even without active anomalies?
- Are there precautionary recommendations based on the scene context?

Also report the COMPLETE tech stack used (Qwen 3.5 as orchestrator — \
it decides workflow and pulls resources but NEVER processes frames; \
the actual inference engine/executor; all packages with versions; \
the 6-phase pipeline). Include performance metrics for the pipeline run.

Do NOT use <think> tags.  Output ONLY valid JSON:
{{
  "anomaly_description": "description of what was searched for and the \
scene observed — include environmental details",
  "chain_of_thought": [
    "Step 1: Scene Assessment — describe the video environment",
    "Step 2: Detection Strategy Review — evaluate approach suitability",
    "Step 3: False Negative Analysis — assess what could be missed",
    "Step 4: Environmental Risk Factors — risks present even without \
active anomalies",
    "Step 5: Confidence Assessment — reliability of negative result",
    "Step 6: Precautionary Recommendations"
  ],
  "risk_level": "LOW | MEDIUM | HIGH | CRITICAL",
  "risk_analysis": {{
    "likelihood_of_escalation": "low | moderate | high",
    "impact_severity": "minor | moderate | severe | catastrophic",
    "risk_score": 0,
    "affected_areas": [],
    "escalation_potential": "assessment of whether the situation could \
worsen even without current detections",
    "industry_standards_referenced": [],
    "confidence_assessment": "confidence in the negative result"
  }},
  "impact_analysis": {{
    "immediate_impact": "current situation assessment",
    "cascading_effects": [],
    "mitigation_actions": [],
    "long_term_recommendations": []
  }},
  "situational_context": {{
    "scene_description": "detailed description of the environment/scene",
    "anomaly_behaviour": "N/A — no anomalies detected",
    "environmental_factors": ["pre-existing risk factors observed in scene"],
    "critical_observations": ["notable observations about the scene"]
  }},
  "predictive_assessment": {{
    "t_plus_5min": "expected state based on scene conditions",
    "t_plus_30min": "expected state",
    "t_plus_1hr": "expected state",
    "worst_case_scenario": "worst realistic outcome given environmental \
risk factors",
    "intervention_window": "N/A or proactive recommendation timeframe"
  }},
  "operational_response": {{
    "immediate_actions": ["preventive actions if any risk factors noted"],
    "resource_requirements": [],
    "notification_chain": [],
    "containment_strategy": "preventive posture recommendation"
  }},
  "technicalities": {{
    "orchestrator": {{
      "name": "Qwen 3.5",
      "variant": "model variant e.g. qwen-3-5",
      "role": "Autonomous workflow orchestrator — decides detection \
strategy, acquires resources, coordinates pipeline phases. Does NOT \
process video frames directly."
    }},
    "processing_pipeline": [
      "PLAN: Qwen 3.5 analyses prompt and decides anomaly type + approach",
      "SCOUT: Qwen 3.5 examines sample frame to refine detection plan",
      "ACQUIRE: Downloads/installs required models and packages",
      "DETECT: Inference engine processes video frames for anomaly detection",
      "ANALYSE: Qwen 3.5 produces comprehensive analysis report",
      "CLEANUP: All acquired resources flushed from memory"
    ],
    "packages_used": [
      {{"name": "package_name", "version": "x.y.z", "category": \
"category", "role": "what this package does in the pipeline"}}
    ],
    "models_used": [
      {{"name": "model name or path", "type": "model type", \
"framework": "inference framework"}}
    ],
    "inference_engine": {{
      "executor_type": "executor type used",
      "task": "detection task type",
      "model_identifier": "specific model used",
      "confidence_threshold": 0.0,
      "target_labels": []
    }},
    "hardware_utilization": "description of compute resources used"
  }},
  "performance_metrics": {{
    "detection_accuracy_assessment": "qualitative assessment — no \
anomalies detected, evaluate pipeline sensitivity",
    "precision_estimate": 0.0,
    "recall_estimate": 0.0,
    "f1_score_estimate": 0.0,
    "avg_inference_ms": 0.0,
    "processing_fps": 0.0,
    "confidence_analysis": {{
      "mean": 0.0,
      "std_dev": 0.0,
      "min": 0.0,
      "max": 0.0
    }},
    "spatial_coverage": "assessment of frame spatial analysis coverage",
    "temporal_consistency": "assessment of temporal scanning consistency",
    "false_positive_assessment": "N/A — no detections made",
    "false_negative_assessment": "assessment of potential missed anomalies"
  }},
  "summary": "one-paragraph executive summary with confidence \
assessment and situational context"
}}
"""

# ── Data classes ──────────────────────────────────────────────────


@dataclass
class DetectionPlan:
    """Swarm's plan for detecting anomalies."""

    anomaly_type: str
    description: str
    approach: str
    resources: list[dict[str, Any]]
    executor: dict[str, Any]
    preprocessing: dict[str, Any] = field(default_factory=dict)
    reasoning: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class AutonomousResult:
    """Final result of the autonomous pipeline run."""

    job_id: str
    plan: DetectionPlan
    total_frames: int = 0
    anomaly_frames: int = 0
    first_anomaly_frame: int | None = None
    detections: list[dict[str, Any]] = field(default_factory=list)
    analysis: dict[str, Any] = field(default_factory=dict)
    cleanup_summary: dict[str, Any] = field(default_factory=dict)
    phases_completed: list[str] = field(default_factory=list)
    total_elapsed_ms: float = 0.0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "plan": {
                "anomaly_type": self.plan.anomaly_type,
                "description": self.plan.description,
                "approach": self.plan.approach,
                "executor_type": self.plan.executor.get("type"),
            },
            "total_frames": self.total_frames,
            "anomaly_frames": self.anomaly_frames,
            "first_anomaly_frame": self.first_anomaly_frame,
            "detections": self.detections[:10],
            "analysis": self.analysis,
            "cleanup_summary": self.cleanup_summary,
            "phases_completed": self.phases_completed,
            "total_elapsed_ms": round(self.total_elapsed_ms, 1),
            "error": self.error,
        }


# ── Main agent ────────────────────────────────────────────────────


class AutonomousPipelineAgent:
    """Swarm-driven autonomous anomaly detection pipeline.

    Executes 6 phases, broadcasting every step via WebSocket
    for full frontend transparency.
    """

    def __init__(
        self,
        llm_client: OllamaClient,
        broadcaster: PipelineEventBroadcaster,
    ) -> None:
        self._llm = llm_client
        self._broadcaster = broadcaster
        self._resource_mgr = ResourceManager()

    # ── Public API ────────────────────────────────────────────────

    async def run(
        self,
        prompt: str,
        video_path: str,
        job_id: str,
        *,
        max_frames: int = 300,
        stop_on_first_anomaly: bool = False,
        workflow_context: dict | None = None,
    ) -> AutonomousResult:
        """Execute the complete 6-phase autonomous pipeline."""
        t0 = time.perf_counter()
        result = AutonomousResult(
            job_id=job_id,
            plan=DetectionPlan(
                anomaly_type="", description="", approach="",
                resources=[], executor={},
            ),
        )

        try:
            # ── Emit initial tech-stack snapshot ──
            await self._broadcast_event(job_id, "techstack", {
                "action": "init",
                "phase": "plan",
                "items": _collect_runtime_techstack(),
                "models": [],
                "llm": {
                    "name": "Qwen 3.5",
                    "variant": "qwen-3-5",
                    "backend": "Ollama",
                    "role": "Autonomous reasoning / planning / analysis",
                },
            })

            # 1 ── PLAN
            plan = await self._phase_plan(prompt, job_id, workflow_context=workflow_context)
            result.plan = plan
            result.phases_completed.append("plan")

            # 2 ── SCOUT
            plan = await self._phase_scout(plan, video_path, prompt, job_id)
            result.plan = plan
            result.phases_completed.append("scout")

            # 3 ── ACQUIRE
            model_path = await self._phase_acquire(plan, job_id)
            result.phases_completed.append("acquire")

            # ── Emit post-acquire tech-stack (models + newly installed pkgs) ──
            await self._broadcast_event(job_id, "techstack", {
                "action": "acquire_complete",
                "phase": "acquire",
                "items": _collect_runtime_techstack(),
                "models": [{
                    "name": r.get("identifier", ""),
                    "type": r.get("type", ""),
                    "reason": r.get("reason", ""),
                } for r in plan.resources],
                "inventory": self._resource_mgr.inventory.summary,
            })

            # 4 ── DETECT
            detections, total, anom, first, inference_stats = await self._phase_detect(
                video_path, plan, model_path, job_id,
                max_frames=max_frames,
                stop_on_first=stop_on_first_anomaly,
            )
            result.detections = [d.to_dict() for d in detections]
            result.total_frames = total
            result.anomaly_frames = anom
            result.first_anomaly_frame = first
            result.phases_completed.append("detect")

            # Capture tech-stack snapshot before analysis (models still in memory)
            tech_stack_snapshot = _collect_runtime_techstack()

            # 5 ── ANALYSE  (always run — even with 0 detections)
            analysis = await self._phase_analyse(
                detections, prompt, plan, total, anom, job_id,
                inference_stats=inference_stats,
                tech_stack=tech_stack_snapshot,
            )
            result.analysis = analysis
            result.phases_completed.append("analyse")

            # 6 ── CLEANUP
            cleanup = await self._phase_cleanup(job_id)
            result.cleanup_summary = cleanup
            result.phases_completed.append("cleanup")

        except Exception as exc:
            logger.exception("autonomous_pipeline_error job_id=%s", job_id)
            result.error = str(exc)
            try:
                await self._phase_cleanup(job_id)
            except Exception:
                pass

        result.total_elapsed_ms = (time.perf_counter() - t0) * 1000

        await self._broadcast_phase(job_id, "complete", "complete", {
            "total_elapsed_ms": round(result.total_elapsed_ms, 1),
            "phases_completed": result.phases_completed,
            "anomalies_found": result.anomaly_frames,
            "total_frames": result.total_frames,
            "analysis": result.analysis,
            "error": result.error,
        })
        return result

    # ── Phase 1: PLAN ─────────────────────────────────────────────

    async def _phase_plan(
        self, prompt: str, job_id: str,
        *, workflow_context: dict | None = None,
    ) -> DetectionPlan:
        has_workflow = bool(
            workflow_context
            and workflow_context.get("blocks")
        )
        await self._broadcast_phase(job_id, "plan", "started", {
            "message": (
                "Using your composed workflow to build the detection plan…"
                if has_workflow
                else "Qwen 3.5 is analysing your request and "
                     "creating a detection plan…"
            ),
            "has_workflow_context": has_workflow,
        })

        # ── Fast path: derive plan directly from the composed workflow ──
        # The user already designed the pipeline via the Workflow Composer
        # (which used Swarm).  Re-asking Swarm is slow and redundant.
        if has_workflow:
            plan = self._plan_from_workflow(prompt, workflow_context)  # type: ignore[arg-type]
            data = plan.raw
            await self._broadcast_phase(job_id, "plan", "complete", {
                "anomaly_type": plan.anomaly_type,
                "description": plan.description,
                "approach": plan.approach,
                "resources_count": len(plan.resources),
                "executor_type": plan.executor.get("type", "unknown"),
                "reasoning": plan.reasoning,
                "plan": data,
                "workflow_driven": True,
            })
            logger.info(
                "autonomous_plan_from_workflow job=%s anomaly=%s resources=%d",
                job_id, plan.anomaly_type, len(plan.resources),
            )
            return plan

        # ── Normal path: ask Swarm to plan from scratch ──
        plan_prompt = AUTONOMOUS_PLAN_PROMPT.format(prompt=prompt)

        response = await self._llm.chat(
            [{"role": "user", "content": plan_prompt}],
            temperature=0.3,
        )

        data = self._parse_json(response.content)
        plan = DetectionPlan(
            anomaly_type=data.get("anomaly_type", "unknown"),
            description=data.get("description", ""),
            approach=data.get("approach", ""),
            resources=data.get("resources", []),
            executor=data.get("executor", {}),
            preprocessing=data.get("preprocessing", {}),
            reasoning=data.get("reasoning", ""),
            raw=data,
        )

        await self._broadcast_phase(job_id, "plan", "complete", {
            "anomaly_type": plan.anomaly_type,
            "description": plan.description,
            "approach": plan.approach,
            "resources_count": len(plan.resources),
            "executor_type": plan.executor.get("type", "unknown"),
            "reasoning": plan.reasoning,
            "plan": data,
        })
        logger.info(
            "autonomous_plan_complete job=%s anomaly=%s resources=%d",
            job_id, plan.anomaly_type, len(plan.resources),
        )
        return plan

    # ── Workflow → DetectionPlan mapper ────────────────────────────

    @staticmethod
    def _plan_from_workflow(
        prompt: str,
        workflow_context: dict,
    ) -> DetectionPlan:
        """Translate composed workflow blocks into a concrete DetectionPlan
        without calling the LLM.  The workflow was *already* designed by
        Swarm inside the Workflow Composer, so we honour it directly."""

        blocks: list[dict] = workflow_context.get("blocks") or []
        compose_prompt: str = workflow_context.get("compose_prompt", prompt)

        # ── Categorise blocks ──
        detection_blocks = [
            b for b in blocks if b.get("category") in ("detection", "analysis")
        ]
        preprocess_blocks = [
            b for b in blocks if b.get("category") == "preprocessing"
        ]
        source_blocks = [
            b for b in blocks if b.get("category") in ("source", "ingest", "ingestion")
        ]

        # ── Derive anomaly type from detection block labels / instructions ──
        labels = [
            b.get("instruction") or b.get("label", "")
            for b in detection_blocks
        ]
        anomaly_type = " + ".join(labels) if labels else prompt

        # ── Derive executor config from the first detection block ──
        det0 = detection_blocks[0] if detection_blocks else {}
        cfg0 = det0.get("config") or {}
        btype = det0.get("type", "")

        # Map workflow block types to executor types
        BLOCK_TO_EXEC: dict[str, str] = {
            "yolo-detector": "ultralytics",
            "fire-detector": "ultralytics",
            "smoke-detector": "ultralytics",
            "weapon-detector": "ultralytics",
            "ppe-detector": "ultralytics",
            "flood-detector": "ultralytics",
            "person-detector": "ultralytics",
            "vehicle-detector": "ultralytics",
            "animal-detector": "ultralytics",
            "hf-classifier": "huggingface_pipeline",
            "zero-shot-classifier": "huggingface_pipeline",
            "image-classifier": "huggingface_pipeline",
            "background-subtraction": "opencv",
            "color-detection": "opencv",
            "brightness-anomaly": "opencv",
            "edge-anomaly": "opencv",
            "thermal-analysis": "opencv",
            "motion-detection": "opencv",
        }

        exec_type = (
            cfg0.get("executor_type")
            or BLOCK_TO_EXEC.get(btype, "ultralytics")
        )

        # Gather all target labels across detection blocks
        target_labels: list[str] = []
        for db in detection_blocks:
            dc = db.get("config") or {}
            if dc.get("target_labels"):
                if isinstance(dc["target_labels"], list):
                    target_labels.extend(dc["target_labels"])
                else:
                    target_labels.append(str(dc["target_labels"]))
            elif db.get("instruction"):
                target_labels.append(db["instruction"])

        if not target_labels:
            target_labels = [prompt]

        model_id = cfg0.get("model", cfg0.get("model_identifier", ""))

        # If no model specified in block config, try to find a matching
        # local model in models/ — keeps the system general-purpose
        # (scans whatever .pt files are available, not hardcoded).
        if not model_id and exec_type == "ultralytics":
            model_id = AutonomousPipelineAgent._resolve_local_model(
                anomaly_type, btype,
            )

        executor_cfg: dict = {
            "type": exec_type,
            "task": cfg0.get("task", "object-detection"),
            "model_identifier": model_id,
            "target_labels": target_labels,
            "confidence_threshold": float(cfg0.get("confidence", cfg0.get("confidence_threshold", 0.15))),
            "method": cfg0.get("method") if exec_type == "opencv" else None,
            "parameters": cfg0.get("parameters", {}),
        }

        # ── Resources from all detection blocks ──
        resources: list[dict] = []
        seen_ids: set[str] = set()
        for db in detection_blocks:
            dc = db.get("config") or {}
            mid = dc.get("model", dc.get("model_identifier", ""))
            etype = BLOCK_TO_EXEC.get(db.get("type", ""), exec_type)
            if mid and mid not in seen_ids:
                seen_ids.add(mid)
                resources.append({
                    "type": "huggingface_model" if etype in ("ultralytics", "huggingface_pipeline") else "pip_package",
                    "identifier": mid,
                    "filename": dc.get("filename"),
                    "version": None,
                    "reason": f"Model for {db.get('label', db.get('type', 'detection'))}",
                })
        # Auto-add framework package
        if exec_type == "ultralytics" and not any(
            r["identifier"] == "ultralytics" for r in resources
        ):
            resources.insert(0, {
                "type": "pip_package",
                "identifier": "ultralytics",
                "version": None,
                "reason": "Required framework for YOLO detection",
            })

        # ── Preprocessing from workflow blocks ──
        pre_cfg: dict = {}
        for pb in preprocess_blocks:
            pc = pb.get("config") or {}
            if pc.get("resize"):
                pre_cfg["resize"] = pc["resize"]
            if pc.get("fps_sample"):
                pre_cfg["fps_sample"] = int(pc["fps_sample"])
        pre_cfg.setdefault("resize", [640, 640])
        pre_cfg.setdefault("fps_sample", 2)

        # ── Build description ──
        block_names = [b.get("label", b.get("type", "?")) for b in blocks]
        description = (
            f"Workflow-driven pipeline executing: "
            f"{' → '.join(block_names)}. "
            f"Original intent: {compose_prompt}"
        )

        raw: dict = {
            "anomaly_type": anomaly_type,
            "description": description,
            "approach": f"Directly following the {len(blocks)}-block composed workflow",
            "resources": resources,
            "executor": executor_cfg,
            "preprocessing": pre_cfg,
            "reasoning": (
                "Plan derived directly from the user's composed workflow "
                "— no LLM re-planning needed. The workflow was already "
                "designed by Swarm in the Workflow Composer."
            ),
            "workflow_driven": True,
        }

        return DetectionPlan(
            anomaly_type=anomaly_type,
            description=description,
            approach=raw["approach"],
            resources=resources,
            executor=executor_cfg,
            preprocessing=pre_cfg,
            reasoning=raw["reasoning"],
            raw=raw,
        )

    # ── Local model resolution ────────────────────────────────────

    @staticmethod
    def _resolve_local_model(anomaly_hint: str, block_type: str = "") -> str:
        """Scan ``models/`` for a ``.pt`` file whose name matches keywords
        from the anomaly description or block type.  Returns an absolute
        path string, or ``""`` if nothing matches.

        This keeps the system general-purpose — it dynamically matches
        whatever models happen to be present locally rather than
        hard-coding specific model names.
        """
        models_dir = Path(__file__).resolve().parents[3] / "models"
        if not models_dir.is_dir():
            return ""

        # Build search terms from anomaly hint + block type
        stop_words = {
            "the", "and", "for", "detection", "detector", "analysis",
            "monitor", "anomaly", "video", "image", "frame", "in",
            "this", "with", "from", "using",
        }
        terms: set[str] = set()
        for src in (anomaly_hint, block_type):
            for word in re.split(r"[\s\-_/+,.]+", src.lower()):
                if len(word) > 2 and word not in stop_words:
                    terms.add(word)

        if not terms:
            return ""

        for pt_file in sorted(models_dir.glob("*.pt")):
            stem = pt_file.stem.lower().replace("_", " ").replace("-", " ")
            if any(term in stem for term in terms):
                return str(pt_file.resolve())

        return ""

    # ── Phase 2: SCOUT ────────────────────────────────────────────

    async def _phase_scout(
        self,
        plan: DetectionPlan,
        video_path: str,
        prompt: str,
        job_id: str,
    ) -> DetectionPlan:
        await self._broadcast_phase(job_id, "scout", "started", {
            "message": (
                "Qwen 3.5 is examining a sample frame to "
                "refine the detection plan…"
            ),
        })

        sample_frame = self._extract_sample_frame(video_path)
        if sample_frame is None:
            await self._broadcast_phase(job_id, "scout", "complete", {
                "message": "Could not extract sample frame; using initial plan",
                "refined": False,
            })
            return plan

        frame_b64 = frame_to_base64(sample_frame)
        thumbnail = _encode_thumbnail(sample_frame, max_width=480, quality=70)

        scout_prompt = AUTONOMOUS_SCOUT_PROMPT.format(
            prompt=prompt,
            plan_json=json.dumps(plan.raw, indent=2),
        )

        response = await self._llm.chat(
            [{"role": "user", "content": scout_prompt}],
            temperature=0.2,
            images=[frame_b64],
        )

        refined = self._parse_json(response.content)
        if refined and refined.get("anomaly_type"):
            plan = DetectionPlan(
                anomaly_type=refined.get("anomaly_type", plan.anomaly_type),
                description=refined.get("description", plan.description),
                approach=refined.get("approach", plan.approach),
                resources=refined.get("resources", plan.resources),
                executor=refined.get("executor", plan.executor),
                preprocessing=refined.get("preprocessing", plan.preprocessing),
                reasoning=refined.get("reasoning", plan.reasoning),
                raw=refined,
            )

        await self._broadcast_phase(job_id, "scout", "complete", {
            "message": "Sample frame analysed — plan refined",
            "refined": bool(refined and refined.get("anomaly_type")),
            "thumbnail": thumbnail,
            "anomaly_type": plan.anomaly_type,
            "executor_type": plan.executor.get("type", "unknown"),
            "plan": plan.raw,
        })
        logger.info("autonomous_scout_complete job=%s", job_id)
        return plan

    # ── Phase 3: ACQUIRE ──────────────────────────────────────────

    async def _phase_acquire(
        self, plan: DetectionPlan, job_id: str,
    ) -> str | None:
        await self._broadcast_phase(job_id, "acquire", "started", {
            "message": "Downloading models and installing packages…",
            "resources": plan.resources,
        })

        # Auto-install framework packages required by chosen executor
        exec_type = plan.executor.get("type", "")
        if exec_type == "ultralytics":
            already_listed = any(
                r.get("type") == "pip_package"
                and "ultralytics" in r.get("identifier", "")
                for r in plan.resources
            )
            if not already_listed:
                logger.info("auto_installing_ultralytics for executor")
                await self._resource_mgr.install_package("ultralytics")

        model_path: str | None = None
        failed_count = 0
        for idx, resource in enumerate(plan.resources):
            res_type = resource.get("type", "")
            identifier = resource.get("identifier", "")
            filename = resource.get("filename")

            await self._broadcast_event(job_id, "resource_downloading", {
                "index": idx,
                "total": len(plan.resources),
                "type": res_type,
                "identifier": identifier,
                "message": f"Acquiring {res_type}: {identifier}",
            })

            if res_type == "pip_package":
                success = await self._resource_mgr.install_package(
                    identifier, resource.get("version"),
                )
                if not success:
                    failed_count += 1
                await self._broadcast_event(job_id, "resource_ready", {
                    "index": idx, "type": res_type,
                    "identifier": identifier, "success": success,
                })

            elif res_type == "huggingface_model":
                path = await self._resource_mgr.download_huggingface_model(
                    identifier, filename,
                )
                if path:
                    model_path = str(path)
                else:
                    failed_count += 1
                await self._broadcast_event(job_id, "resource_ready", {
                    "index": idx, "type": res_type,
                    "identifier": identifier,
                    "success": path is not None,
                    "path": str(path) if path else None,
                })

            elif res_type == "torch_hub_model":
                model = await self._resource_mgr.download_torch_hub_model(
                    identifier, resource.get("model_name", "custom"),
                )
                if model is None:
                    failed_count += 1
                await self._broadcast_event(job_id, "resource_ready", {
                    "index": idx, "type": res_type,
                    "identifier": identifier,
                    "success": model is not None,
                })

            else:
                logger.warning(
                    "autonomous_unknown_resource type=%s id=%s",
                    res_type, identifier,
                )
                failed_count += 1

        # ── Fallback: resolve model from executor config or local dir ──
        if model_path is None:
            eid = plan.executor.get("model_identifier", "")
            if eid and Path(eid).is_file():
                model_path = eid
                logger.info("acquire_resolved_local_model path=%s", eid)
            elif eid and "/" in eid:
                # Looks like a HuggingFace repo — try downloading
                dl = await self._resource_mgr.download_huggingface_model(eid)
                if dl:
                    model_path = str(dl)
                    logger.info("acquire_downloaded_hf_model path=%s", dl)
            if model_path is None:
                # Last resort: scan local models/ directory
                local = self._resolve_local_model(
                    plan.anomaly_type,
                    plan.executor.get("type", ""),
                )
                if local:
                    model_path = local
                    logger.info("acquire_local_fallback path=%s", local)

        await self._broadcast_phase(job_id, "acquire", "complete", {
            "message": (
                "All resources acquired"
                if failed_count == 0
                else f"Acquired resources ({failed_count} failed)"
            ),
            "summary": self._resource_mgr.inventory.summary,
            "model_path": model_path,
            "failed_count": failed_count,
        })
        logger.info(
            "autonomous_acquire_complete job=%s model=%s", job_id, model_path,
        )
        return model_path

    # ── Phase 4: DETECT ───────────────────────────────────────────

    async def _phase_detect(
        self,
        video_path: str,
        plan: DetectionPlan,
        model_path: str | None,
        job_id: str,
        *,
        max_frames: int = 300,
        stop_on_first: bool = False,
    ) -> tuple[list[Detection], int, int, int | None, dict[str, Any]]:
        await self._broadcast_phase(job_id, "detect", "started", {
            "message": "Processing video frames for anomaly detection…",
            "max_frames": max_frames,
            "stop_on_first": stop_on_first,
        })

        # ── Confidence threshold separation ──
        # The planner-emitted confidence_threshold is the *acceptance*
        # threshold used to decide whether a detection counts as an
        # anomaly. We must NOT pass it to YOLO's predict(conf=…) — that
        # would suppress low-conf boxes server-side and we'd never see
        # them. Instead we run inference at a low floor (so we get all
        # plausible boxes) and apply the planner's acceptance threshold
        # afterwards, with a sensible cap so the LLM can't accidentally
        # blind us by emitting an unreasonably high value.
        _planner_conf = float(
            plan.executor.get("confidence_threshold", 0.15)
        )
        # Inference floor — what we ask YOLO to return at all.
        _INFER_FLOOR = 0.05
        # Cap acceptance so a hallucinated 0.8 from the LLM cannot wipe
        # out a real fire scoring 0.30.
        _ACCEPT_CAP = 0.35
        _accept_threshold = max(
            _INFER_FLOOR, min(_planner_conf, _ACCEPT_CAP)
        )
        # Force the executor to run inference at the floor.
        plan.executor["confidence_threshold"] = _INFER_FLOOR
        logger.info(
            "autonomous_conf planner=%.3f infer_floor=%.3f accept=%.3f",
            _planner_conf, _INFER_FLOOR, _accept_threshold,
        )

        # Create appropriate executor adapter
        executor = create_executor(plan.executor)

        await self._broadcast_event(job_id, "process_log", {
            "category": "model",
            "action": "creating_executor",
            "message": f"Creating executor: {executor.name}",
            "detail": {
                "executor_type": executor.name,
                "config": {k: v for k, v in plan.executor.items()
                           if k != "model_identifier"},
            },
        })

        # Determine model path
        effective_path = model_path or plan.executor.get(
            "model_identifier", "",
        )

        await self._broadcast_event(job_id, "process_log", {
            "category": "model",
            "action": "loading_model",
            "message": f"Loading model: {effective_path or '(built-in)'}",
            "detail": {"path": effective_path or "(built-in)"},
        })

        if effective_path:
            await executor.load(effective_path)
        else:
            await executor.load("")

        # ── Fallback chain when primary model fails to load ──
        if not executor.is_loaded:
            logger.warning(
                "primary_model_failed path=%s", effective_path,
            )
            await self._broadcast_event(job_id, "process_log", {
                "category": "model",
                "action": "fallback",
                "message": f"Primary model failed — trying fallbacks",
                "detail": {"failed_path": effective_path},
            })

            # For ultralytics: try standard YOLO models
            if isinstance(executor, UltralyticsExecutor):
                for fb in ("yolov8n.pt", "yolov8s.pt"):
                    await self._broadcast_event(job_id, "process_log", {
                        "category": "model",
                        "action": "fallback_attempt",
                        "message": f"Trying fallback: {fb}",
                        "detail": {"model": fb},
                    })
                    await executor.load(fb)
                    if executor.is_loaded:
                        effective_path = fb
                        break
            # Last resort: fall back to OpenCV with anomaly-tuned params
            if not executor.is_loaded:
                logger.warning(
                    "fallback_to_opencv anomaly=%s", plan.anomaly_type,
                )
                fb_cfg = self._get_opencv_fallback_config(plan)
                executor = OpenCVExecutor(
                    method=fb_cfg["method"],
                    target_labels=fb_cfg["target_labels"],
                    confidence=fb_cfg["confidence"],
                    parameters=fb_cfg["parameters"],
                )
                await executor.load("")
                effective_path = "(opencv-fallback)"
                await self._broadcast_event(job_id, "process_log", {
                    "category": "model",
                    "action": "opencv_fallback",
                    "message": f"Fell back to OpenCV: {fb_cfg['method']}",
                    "detail": fb_cfg,
                })

        await self._broadcast_event(job_id, "process_log", {
            "category": "model",
            "action": "model_ready",
            "message": f"Model ready: {executor.name} → {effective_path or '(built-in)'}",
            "detail": {
                "executor": executor.name,
                "model_path": effective_path or "(built-in)",
                "framework": executor.name.split("-")[0],
                "is_loaded": executor.is_loaded,
            },
        })

        await self._broadcast_event(job_id, "model_loaded", {
            "executor": executor.name,
            "model_path": effective_path or "(built-in)",
        })

        # ── Emit detection-phase tech-stack (model now loaded on GPU) ──
        await self._broadcast_event(job_id, "techstack", {
            "action": "model_loaded",
            "phase": "detect",
            "items": _collect_runtime_techstack(),
            "active_model": {
                "executor": executor.name,
                "path": effective_path or "(built-in)",
                "framework": executor.name.split("-")[0],
            },
        })

        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            await self._broadcast_phase(job_id, "detect", "complete", {
                "total_frames": 0,
                "anomaly_frames": 0,
                "total_detections": 0,
                "error": f"Cannot open video: {video_path}",
            })
            raise RuntimeError(f"Cannot open video: {video_path}")

        total_fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        sample_rate = max(
            1, int(total_fps / plan.preprocessing.get("fps_sample", 2)),
        )
        resize = plan.preprocessing.get("resize")

        all_detections: list[Detection] = []
        inference_times: list[float] = []
        frame_index = 0
        processed = 0
        anomaly_frames = 0
        first_anomaly: int | None = None

        try:
            while processed < max_frames:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_index += 1
                if frame_index % sample_rate != 0:
                    continue
                processed += 1

                # ── LIVE-PANEL BRIDGE: emit standard pipeline events ──
                # The Stats + Pipeline Monitor panels listen for the
                # canonical event stream (frame_accepted, stage_started,
                # model_activity, stage_completed, pipeline_complete).
                # Bridge the autonomous loop into that stream so the
                # live dashboards update in real time during video
                # analysis (not just the Autonomous panel).
                _bridge_camera_id = f"autonomous-{job_id[:8]}"
                _bridge_frame_id = (
                    self._broadcaster.generate_frame_id()
                )
                _stage_t0 = time.perf_counter()
                await self._broadcaster.emit_frame_accepted(
                    _bridge_frame_id,
                    _bridge_camera_id,
                    frame_index=frame_index,
                    queue_depth=0,
                )
                await self._broadcaster.emit_stage_started(
                    _bridge_frame_id,
                    _bridge_camera_id,
                    "S3_anomaly_detection",
                )

                # Preprocessing
                if (
                    resize
                    and isinstance(resize, (list, tuple))
                    and len(resize) == 2
                ):
                    frame = cv2.resize(frame, (int(resize[0]), int(resize[1])))

                # Run detection
                t_det = time.perf_counter()
                detections = await executor.detect(frame, frame_index)
                det_ms = (time.perf_counter() - t_det) * 1000
                inference_times.append(det_ms)

                # Emit model activity for the live panel
                await self._broadcaster.emit_model_activity(
                    frame_id=_bridge_frame_id,
                    camera_id=_bridge_camera_id,
                    model_name=executor.name,
                    action="inference",
                    data={
                        "inference_ms": round(det_ms, 2),
                        "detections": len(detections),
                        "frame_index": frame_index,
                    },
                    stage_id="S3_anomaly_detection",
                )

                # ── Anomaly decision (workflow-driven) ──
                # Use the *acceptance* threshold computed once above
                # (clamped from the planner's value). YOLO already
                # returned everything ≥ _INFER_FLOOR, so this filter
                # is what actually decides whether a frame is flagged.
                _conf_threshold = _accept_threshold
                _valid_detections = [
                    d for d in detections
                    if float(getattr(d, "confidence", 0.0)) >= _conf_threshold
                ]
                is_anomaly = len(_valid_detections) > 0
                # Keep only the filtered set so downstream paths
                # (thumbnails, broadcasts, stats) reflect reality.
                detections = _valid_detections

                # Thumbnail — send for EVERY frame for live preview
                thumb = ""
                if self._broadcaster.client_count:
                    if is_anomaly:
                        # Flatten bbox dicts for _draw_bounding_boxes
                        boxes = []
                        for d in detections:
                            dd = d.to_dict()
                            if "bbox" in dd:
                                boxes.append({
                                    **dd["bbox"],
                                    "class_name": dd["class_name"],
                                    "confidence": dd["confidence"],
                                })
                        annotated = _draw_bounding_boxes(frame, boxes)
                        thumb = _encode_thumbnail(
                            annotated, max_width=480, quality=65,
                        )
                    else:
                        thumb = _encode_thumbnail(
                            frame, max_width=320, quality=50,
                        )

                if is_anomaly:
                    anomaly_frames += 1
                    if first_anomaly is None:
                        first_anomaly = frame_index
                    all_detections.extend(detections)

                    # Broadcast anomaly flagged
                    await self._broadcast_event(
                        job_id, "anomaly_flagged", {
                            "frame_index": frame_index,
                            "detections": [d.to_dict() for d in detections],
                            "thumbnail": thumb,
                        },
                    )

                    # ── Emit tech-stack flush signal on anomaly ──
                    await self._broadcast_event(job_id, "techstack", {
                        "action": "anomaly_flush",
                        "phase": "detect",
                        "frame_index": frame_index,
                        "message": "Anomaly flagged — tech-stack snapshot before flush",
                        "items": _collect_runtime_techstack(),
                        "active_model": {
                            "executor": executor.name,
                            "path": effective_path or "(built-in)",
                        },
                    })

                # Broadcast frame progress — thumbnail for EVERY frame
                await self._broadcast_event(job_id, "frame_processed", {
                    "frame_index": frame_index,
                    "processed": processed,
                    "max_frames": max_frames,
                    "total_video_frames": total_frame_count,
                    "detections_count": len(detections),
                    "anomaly": is_anomaly,
                    "inference_ms": round(det_ms, 1),
                    "thumbnail": thumb,
                    "frame_width": frame.shape[1],
                    "frame_height": frame.shape[0],
                })

                # ── LIVE-PANEL BRIDGE: close out this frame ──
                _stage_ms = (time.perf_counter() - _stage_t0) * 1000
                await self._broadcaster.emit_stage_completed(
                    _bridge_frame_id,
                    _bridge_camera_id,
                    "S3_anomaly_detection",
                    _stage_ms,
                    details={
                        "detections": len(detections),
                        "anomaly": is_anomaly,
                        "source": "autonomous",
                    },
                )
                await self._broadcaster.emit_pipeline_complete(
                    _bridge_frame_id,
                    _bridge_camera_id,
                    _stage_ms,
                    1 if is_anomaly else 0,
                )

                if stop_on_first and is_anomaly:
                    logger.info(
                        "autonomous_early_stop job=%s frame=%d",
                        job_id, frame_index,
                    )
                    break

                # Yield control periodically
                if processed % 10 == 0:
                    await asyncio.sleep(0)

        finally:
            cap.release()
            await executor.unload()

        await self._broadcast_phase(job_id, "detect", "complete", {
            "total_frames": processed,
            "anomaly_frames": anomaly_frames,
            "total_detections": len(all_detections),
            "first_anomaly_frame": first_anomaly,
        })
        logger.info(
            "autonomous_detect_complete job=%s frames=%d anomalies=%d",
            job_id, processed, anomaly_frames,
        )

        inference_stats = {
            "avg_ms": round(sum(inference_times) / len(inference_times), 2) if inference_times else 0,
            "min_ms": round(min(inference_times), 2) if inference_times else 0,
            "max_ms": round(max(inference_times), 2) if inference_times else 0,
            "total_ms": round(sum(inference_times), 2),
            "sample_count": len(inference_times),
            "fps": round(len(inference_times) / (sum(inference_times) / 1000), 2) if inference_times and sum(inference_times) > 0 else 0,
        }

        return all_detections, processed, anomaly_frames, first_anomaly, inference_stats

    # ── Phase 5: ANALYSE ──────────────────────────────────────────

    async def _phase_analyse(
        self,
        detections: list[Detection],
        prompt: str,
        plan: DetectionPlan,
        total_frames: int,
        anomaly_frames: int,
        job_id: str,
        *,
        inference_stats: dict[str, Any] | None = None,
        tech_stack: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        await self._broadcast_phase(job_id, "analyse", "started", {
            "message": "Qwen 3.5 is analysing detection results…",
            "detections_count": len(detections),
        })

        det_summary = [d.to_dict() for d in detections[:20]]
        techstack_json = json.dumps(tech_stack or [], indent=2)
        inference_json = json.dumps(inference_stats or {}, indent=2)

        # Build executor/model context
        executor_info = {
            "type": plan.executor.get("type", "unknown"),
            "task": plan.executor.get("task", "unknown"),
            "model_identifier": plan.executor.get("model_identifier", ""),
            "target_labels": plan.executor.get("target_labels", []),
            "confidence_threshold": plan.executor.get("confidence_threshold", 0.15),
        }
        resources_json = json.dumps(plan.resources, indent=2)

        if detections:
            analyse_prompt = AUTONOMOUS_ANALYSE_PROMPT.format(
                prompt=prompt,
                plan_summary=f"{plan.anomaly_type}: {plan.description}",
                total_frames=total_frames,
                anomaly_frames=anomaly_frames,
                detections_json=json.dumps(det_summary, indent=2),
                techstack_json=techstack_json,
                inference_stats_json=inference_json,
                executor_info_json=json.dumps(executor_info, indent=2),
                resources_json=resources_json,
            )
        else:
            analyse_prompt = AUTONOMOUS_ANALYSE_NO_DETECTIONS_PROMPT.format(
                prompt=prompt,
                plan_summary=f"{plan.anomaly_type}: {plan.description}",
                total_frames=total_frames,
                executor_type=plan.executor.get("type", "unknown"),
                techstack_json=techstack_json,
                inference_stats_json=inference_json,
                executor_info_json=json.dumps(executor_info, indent=2),
                resources_json=resources_json,
            )

        response = await self._llm.chat(
            [{"role": "user", "content": analyse_prompt}],
            temperature=0.3,
        )

        # Dump raw response for debugging when parse fails downstream.
        try:
            from pathlib import Path as _Path
            _Path("debug_analyse_raw.txt").write_text(
                response.content or "", encoding="utf-8",
            )
        except Exception:
            pass

        analysis = self._parse_json(response.content)
        # Retry once if the model returned prose / partial JSON.
        if "raw_response" in analysis or not any(
            k in analysis for k in (
                "risk_level", "risk_score", "executive_summary",
                "anomaly_description", "summary",
            )
        ):
            logger.warning(
                "autonomous_analyse_retry job=%s reason=parse_or_empty",
                job_id,
            )
            retry_prompt = (
                analyse_prompt
                + "\n\nIMPORTANT: Reply with ONLY a single valid JSON "
                "object. No prose, no markdown fences, no commentary. "
                "Start with `{` and end with `}`."
            )
            response = await self._llm.chat(
                [{"role": "user", "content": retry_prompt}],
                temperature=0.1,
            )
            try:
                from pathlib import Path as _Path
                _Path("debug_analyse_retry_raw.txt").write_text(
                    response.content or "", encoding="utf-8",
                )
            except Exception:
                pass
            analysis = self._parse_json(response.content)
        analysis.setdefault("anomaly_description", "Anomaly detected")
        analysis.setdefault("chain_of_thought", [])
        analysis.setdefault("risk_level", "MEDIUM")
        analysis.setdefault("risk_analysis", {})
        analysis.setdefault("impact_analysis", {})
        analysis.setdefault("situational_context", {})
        analysis.setdefault("predictive_assessment", {})
        analysis.setdefault("operational_response", {})
        analysis.setdefault("technicalities", {})
        analysis.setdefault("performance_metrics", {})
        analysis.setdefault("summary", "")

        await self._broadcast_phase(job_id, "analyse", "complete", {
            "analysis": analysis,
        })
        logger.info(
            "autonomous_analyse_complete job=%s risk=%s",
            job_id, analysis.get("risk_level"),
        )
        return analysis

    # ── Phase 6: CLEANUP ──────────────────────────────────────────

    async def _phase_cleanup(self, job_id: str) -> dict[str, Any]:
        await self._broadcast_phase(job_id, "cleanup", "started", {
            "message": "Flushing all acquired resources…",
            "inventory": self._resource_mgr.inventory.summary,
        })

        # ── Pre-cleanup tech-stack snapshot ──
        await self._broadcast_event(job_id, "techstack", {
            "action": "pre_cleanup",
            "phase": "cleanup",
            "items": _collect_runtime_techstack(),
            "inventory": self._resource_mgr.inventory.summary,
        })

        summary = await self._resource_mgr.cleanup()

        # ── Post-cleanup: signal full flush ──
        await self._broadcast_event(job_id, "techstack", {
            "action": "flushed",
            "phase": "cleanup",
            "items": _collect_runtime_techstack(),
            "cleanup_summary": summary,
        })

        await self._broadcast_phase(job_id, "cleanup", "complete", {
            "message": "All resources flushed",
            "summary": summary,
        })
        logger.info("autonomous_cleanup_complete job=%s", job_id)
        return summary

    # ── Broadcasting helpers ──────────────────────────────────────

    async def _broadcast_phase(
        self,
        job_id: str,
        phase: str,
        status: str,
        data: dict[str, Any],
    ) -> None:
        """Broadcast an autonomous phase-level event."""
        event = PipelineEvent(
            type="autonomous_phase",
            frame_id=job_id,
            camera_id=f"autonomous-{job_id}",
            timestamp=time.time(),
            details={
                "phase": phase,
                "status": status,
                "job_id": job_id,
                **data,
            },
        )
        await self._broadcaster._broadcast(event)

    async def _broadcast_event(
        self,
        job_id: str,
        event_type: str,
        data: dict[str, Any],
    ) -> None:
        """Broadcast a granular autonomous event."""
        event = PipelineEvent(
            type=f"autonomous_{event_type}",
            frame_id=job_id,
            camera_id=f"autonomous-{job_id}",
            timestamp=time.time(),
            details=data,
        )
        await self._broadcaster._broadcast(event)

    # ── Utilities ─────────────────────────────────────────────────

    @staticmethod
    def _get_opencv_fallback_config(
        plan: DetectionPlan,
    ) -> dict[str, Any]:
        """Generate OpenCV parameters tuned for the anomaly type."""
        anomaly = plan.anomaly_type.lower()
        labels = plan.executor.get("target_labels") or [plan.anomaly_type]

        if any(k in anomaly for k in ("fire", "flame", "burn", "heat", "blaze")):
            return {
                "method": "color_detection",
                "target_labels": labels,
                "confidence": 0.008,
                "parameters": {
                    "color_ranges": [
                        {"lower": [0, 100, 180], "upper": [25, 255, 255], "label": "fire-orange"},
                        {"lower": [155, 80, 180], "upper": [180, 255, 255], "label": "fire-red"},
                        {"lower": [25, 80, 200], "upper": [45, 255, 255], "label": "fire-yellow"},
                    ],
                },
            }
        if any(k in anomaly for k in ("smoke", "haze", "fog")):
            return {
                "method": "color_detection",
                "target_labels": labels,
                "confidence": 0.015,
                "parameters": {
                    "color_ranges": [
                        {"lower": [0, 0, 100], "upper": [180, 60, 220], "label": "smoke-gray"},
                    ],
                },
            }
        if any(k in anomaly for k in ("flood", "water", "leak")):
            return {
                "method": "color_detection",
                "target_labels": labels,
                "confidence": 0.02,
                "parameters": {
                    "color_ranges": [
                        {"lower": [90, 50, 50], "upper": [130, 255, 255], "label": "water-blue"},
                    ],
                },
            }
        # Default: motion-based detection
        return {
            "method": "background_subtraction",
            "target_labels": labels,
            "confidence": 0.5,
            "parameters": {"motion_threshold": 0.03, "min_area": 300},
        }

    @staticmethod
    def _extract_sample_frame(video_path: str) -> np.ndarray | None:
        """Extract a frame from ~10 % into the video."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        target = max(1, total // 10)
        cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ret, frame = cap.read()
        cap.release()
        return frame if ret else None

    @staticmethod
    def _parse_json(text: str) -> dict[str, Any]:
        """Parse JSON from LLM output with repair logic."""
        # Strip <think> blocks (closed and unclosed)
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
        text = re.sub(r"<think>.*", "", text, flags=re.DOTALL)
        # Strip markdown fences
        text = re.sub(r"```(?:json|JSON)?\s*", "", text)
        text = re.sub(r"```\s*$", "", text)
        text = text.strip()

        # Direct parse
        try:
            return json.loads(text)  # type: ignore[no-any-return]
        except json.JSONDecodeError:
            pass

        # Extract widest top-level { … } (greedy: walk to last matching brace)
        first = text.find("{")
        last = text.rfind("}")
        candidates: list[str] = []
        if first >= 0 and last > first:
            candidates.append(text[first : last + 1])

        # Also gather the first balanced object (handles concatenated JSON)
        depth = 0
        start = -1
        for i, c in enumerate(text):
            if c == "{":
                if depth == 0:
                    start = i
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0 and start >= 0:
                    candidates.append(text[start : i + 1])
                    break

        for cand in candidates:
            try:
                return json.loads(cand)  # type: ignore[no-any-return]
            except json.JSONDecodeError:
                pass
            # Repair common LLM JSON issues:
            #   1. Trailing commas before } or ]
            #   2. Unterminated string at the very end (truncated output)
            repaired = re.sub(r",(\s*[}\]])", r"\1", cand)
            try:
                return json.loads(repaired)  # type: ignore[no-any-return]
            except json.JSONDecodeError:
                pass
            # Try closing dangling braces / brackets / quotes.
            patched = repaired
            # Close an unterminated string at end of text.
            quote_count = len(re.findall(r'(?<!\\)"', patched))
            if quote_count % 2 == 1:
                patched += '"'
            # Balance brackets/braces.
            patched += "]" * max(0, patched.count("[") - patched.count("]"))
            patched += "}" * max(0, patched.count("{") - patched.count("}"))
            try:
                return json.loads(patched)  # type: ignore[no-any-return]
            except json.JSONDecodeError:
                pass

        logger.warning("autonomous_json_parse_failed text_len=%d", len(text))
        return {"raw_response": text}
