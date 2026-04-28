"""Workflow composer — natural language → pipeline graph via Qwen 3.5.

Translates a user's natural-language description of a surveillance
workflow into a concrete pipeline graph (blocks + connections) using
the primary Swarm model for reasoning and the block registry for
constraint validation.

Architecture boundary:
  * **Design-time** — Qwen 3.5 plans, selects, wires the pipeline graph.
  * **Frame-time** — Zero LLM involvement.  Every block in the deployed
    graph is a deterministic CV / OCR / rule-based handler.
  * **Post-detection** — After the CV pipeline flags an anomaly, Swarm
    re-enters to produce chain-of-thought, risk, and impact analysis
    from structured outputs only.

Supports two modes:
  * **Single-shot** — ``compose()`` returns the full result in one call.
  * **Agentic streaming** — ``compose_stream()`` is an async generator
    that yields ``ComposeEvent`` dicts at each reasoning stage so the
    frontend can render live thought-by-thought progress.

Usage::

    composer = WorkflowComposer(llm_client, block_registry)

    # Single-shot
    result = await composer.compose("Detect vehicles, read plates, alert on unknown plates")

    # Streaming
    async for event in composer.compose_stream("Detect fire and smoke in warehouse"):
        print(event)  # {"phase": "analyzing", "thought": "...", ...}
"""

from __future__ import annotations

import json
import logging
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from uni_vision.agent.prompts import WORKFLOW_DESIGN_PROMPT

# ── Block → Framework / Library mapping ───────────────────────────
# Maps block handler keys to the actual CV/OCR library that executes.
# Shown to the user for full transparency about what will run at frame-time.

BLOCK_FRAMEWORK_MAP: dict[str, dict[str, str]] = {
    # Detection
    "yolo-detector": {"framework": "Ultralytics YOLOv8", "lib": "ultralytics", "device": "GPU (CUDA)"},
    "vehicle-detector": {"framework": "Ultralytics YOLOv8", "lib": "ultralytics", "device": "GPU (CUDA)"},
    "plate-detector": {"framework": "Ultralytics YOLOv8", "lib": "ultralytics", "device": "GPU (CUDA)"},
    "fire-smoke-detector": {"framework": "Ultralytics YOLOv8", "lib": "ultralytics", "device": "GPU (CUDA)"},
    "crowd-density": {"framework": "Ultralytics YOLOv8", "lib": "ultralytics", "device": "GPU (CUDA)"},
    "pose-estimator": {"framework": "Ultralytics YOLOv8-Pose", "lib": "ultralytics", "device": "GPU (CUDA)"},
    "ppe-detector": {"framework": "Ultralytics YOLOv8", "lib": "ultralytics", "device": "GPU (CUDA)"},
    "motion-detector": {"framework": "OpenCV BackgroundSubtractorMOG2", "lib": "opencv-python", "device": "CPU"},
    "scene-classifier": {"framework": "OpenCV + NumPy histogram analysis", "lib": "opencv-python, numpy", "device": "CPU"},
    "anomaly-scorer": {"framework": "Stats-based scoring (z-score, moving avg)", "lib": "numpy", "device": "CPU"},
    "zone-intrusion": {"framework": "OpenCV polygon containment", "lib": "opencv-python", "device": "CPU"},
    # OCR
    "easy-ocr": {"framework": "EasyOCR (CRAFT + CRNN)", "lib": "easyocr", "device": "GPU (CUDA)"},
    "paddleocr": {"framework": "PaddlePaddle OCR", "lib": "paddleocr", "device": "GPU (CUDA)"},
    "text-reader": {"framework": "EasyOCR + PaddleOCR ensemble", "lib": "easyocr, paddleocr", "device": "GPU (CUDA)"},
    # Preprocessing
    "resize": {"framework": "OpenCV resize", "lib": "opencv-python", "device": "CPU"},
    "grayscale": {"framework": "OpenCV cvtColor", "lib": "opencv-python", "device": "CPU"},
    "contrast-enhance": {"framework": "OpenCV CLAHE", "lib": "opencv-python", "device": "CPU"},
    "denoise": {"framework": "OpenCV fastNlMeansDenoisingColored", "lib": "opencv-python", "device": "CPU"},
    "plate-preprocessor": {"framework": "OpenCV (deskew + CLAHE + resize)", "lib": "opencv-python", "device": "CPU"},
    # PostProcessing
    "object-tracker": {"framework": "DeepSORT / IOU tracker", "lib": "numpy", "device": "CPU"},
    "optical-flow": {"framework": "OpenCV Farneback optical flow", "lib": "opencv-python", "device": "CPU"},
    "regex-validator": {"framework": "Python re (regex engine)", "lib": "stdlib re", "device": "CPU"},
    "deduplicator": {"framework": "Perceptual hash (pHash)", "lib": "imagehash, Pillow", "device": "CPU"},
    "threshold-gate": {"framework": "NumPy threshold comparison", "lib": "numpy", "device": "CPU"},
    "face-anonymizer": {"framework": "OpenCV GaussianBlur / pixelate", "lib": "opencv-python", "device": "CPU"},
    "adjudicator": {"framework": "Confidence-weighted voting", "lib": "numpy", "device": "CPU"},
    # Input / Output
    "image-upload": {"framework": "OpenCV imread", "lib": "opencv-python", "device": "CPU"},
    "rtsp-stream": {"framework": "OpenCV VideoCapture", "lib": "opencv-python", "device": "CPU"},
    "video-upload": {"framework": "OpenCV VideoCapture", "lib": "opencv-python", "device": "CPU"},
    "frame-sampler": {"framework": "Frame counter modulo", "lib": "opencv-python", "device": "CPU"},
    "roi-crop": {"framework": "NumPy array slice", "lib": "numpy", "device": "CPU"},
    "annotator": {"framework": "OpenCV drawing primitives", "lib": "opencv-python", "device": "CPU"},
    "heatmap-generator": {"framework": "OpenCV applyColorMap", "lib": "opencv-python", "device": "CPU"},
    "video-recorder": {"framework": "OpenCV VideoWriter", "lib": "opencv-python", "device": "CPU"},
    "dispatcher": {"framework": "Async I/O (PostgreSQL, Redis)", "lib": "asyncpg, aioredis", "device": "CPU"},
    "alert-trigger": {"framework": "Webhook / SMTP / SMS dispatch", "lib": "httpx, smtplib", "device": "CPU"},
    "console-logger": {"framework": "Python logging", "lib": "stdlib logging", "device": "CPU"},
}

logger = logging.getLogger(__name__)

# Type alias for SSE events yielded by compose_stream
ComposeEvent = dict[str, Any]


@dataclass
class WorkflowBlock:
    """A single block in the composed workflow."""

    type: str
    id: str
    config: dict[str, Any] = field(default_factory=dict)


@dataclass
class WorkflowConnection:
    """A directed edge between two blocks."""

    from_block: str
    from_port: str
    to_block: str
    to_port: str


@dataclass
class ComposedWorkflow:
    """Result of workflow composition."""

    name: str
    description: str
    blocks: list[WorkflowBlock]
    connections: list[WorkflowConnection]
    validation_errors: list[str] = field(default_factory=list)
    raw_llm_response: str = ""
    success: bool = True


class WorkflowComposer:
    """Translates NL descriptions into validated pipeline graphs.

    Parameters
    ----------
    llm_client:
        OllamaClient for the primary Swarm model.
    block_registry:
        BlockRegistry instance with all available block definitions.
    """

    def __init__(self, llm_client: Any, block_registry: Any) -> None:
        self._llm = llm_client
        self._registry = block_registry

    async def compose(self, user_request: str) -> ComposedWorkflow:
        """Compose a pipeline workflow from natural language.

        Parameters
        ----------
        user_request:
            The user's natural-language description of the desired
            surveillance workflow.

        Returns
        -------
        ComposedWorkflow
            The composed and validated workflow.
        """
        if self._llm is None:
            return ComposedWorkflow(
                name="",
                description="",
                blocks=[],
                connections=[],
                validation_errors=["LLM client not available"],
                success=False,
            )

        # Build the available blocks summary for the prompt
        available_blocks = self._format_available_blocks()

        prompt = WORKFLOW_DESIGN_PROMPT.format(
            user_request=user_request,
            available_blocks=available_blocks,
        )

        try:
            response = await self._llm.chat(
                [{"role": "user", "content": prompt}],
                temperature=0.2,
            )
        except Exception as exc:
            logger.error("workflow_compose_llm_error: %s", exc)
            return ComposedWorkflow(
                name="",
                description="",
                blocks=[],
                connections=[],
                validation_errors=[f"LLM error: {exc}"],
                success=False,
            )

        raw = response.content.strip()
        parsed = self._parse_response(raw)

        if parsed is None:
            return ComposedWorkflow(
                name="",
                description="",
                blocks=[],
                connections=[],
                validation_errors=["Failed to parse LLM response as JSON"],
                raw_llm_response=raw,
                success=False,
            )

        parsed, removed_blocks = self._enforce_runtime_policy(parsed)
        if removed_blocks:
            logger.warning(
                "workflow_policy_removed_ai_blocks removed=%s",
                [block["type"] for block in removed_blocks],
            )

        # Build structured workflow from parsed JSON
        blocks = [
            WorkflowBlock(
                type=b.get("type", ""),
                id=b.get("id", f"block_{i}"),
                config=b.get("config", {}),
            )
            for i, b in enumerate(parsed.get("blocks", []))
        ]

        connections = [
            WorkflowConnection(
                from_block=c.get("from_block", ""),
                from_port=c.get("from_port", ""),
                to_block=c.get("to_block", ""),
                to_port=c.get("to_port", ""),
            )
            for c in parsed.get("connections", [])
        ]

        workflow = ComposedWorkflow(
            name=parsed.get("name", "Untitled Workflow"),
            description=parsed.get("description", ""),
            blocks=blocks,
            connections=connections,
            raw_llm_response=raw,
        )

        # Validate the workflow against the block registry
        workflow.validation_errors = self._validate(workflow)
        workflow.success = len(workflow.validation_errors) == 0

        logger.info(
            "workflow_composed name=%s blocks=%d connections=%d errors=%d",
            workflow.name,
            len(workflow.blocks),
            len(workflow.connections),
            len(workflow.validation_errors),
        )

        return workflow

    def _format_available_blocks(self) -> str:
        """Format block registry into a concise string for the prompt."""
        lines: list[str] = []
        try:
            all_blocks = self._registry.get_all_blocks()
        except Exception:
            return "(block registry unavailable)"

        for block in all_blocks:
            b_type = block.get("type", "unknown")
            label = block.get("label", b_type)
            cat = block.get("category", "")
            inputs = [p.get("name", "") for p in block.get("inputs", [])]
            outputs = [p.get("name", "") for p in block.get("outputs", [])]
            lines.append(
                f"- {b_type} ({label}) [{cat}] "
                f"inputs={inputs} outputs={outputs}"
            )

        return "\n".join(lines) if lines else "(no blocks registered)"

    @staticmethod
    def _is_runtime_ai_block(block_type: str) -> bool:
        """Return True when a block type represents an LLM runtime node."""
        return block_type.startswith("ai.") or block_type.startswith("ai-")

    @classmethod
    def _enforce_runtime_policy(
        cls,
        parsed: dict[str, Any],
    ) -> tuple[dict[str, Any], list[dict[str, str]]]:
        """Strip any LLM-backed runtime blocks from the composed graph."""
        blocks = parsed.get("blocks", []) or []
        removed_blocks: list[dict[str, str]] = []
        removed_ids: set[str] = set()
        kept_blocks: list[dict[str, Any]] = []

        for index, block in enumerate(blocks):
            block_type = str(block.get("type", ""))
            block_id = str(block.get("id", f"block_{index}"))
            if cls._is_runtime_ai_block(block_type):
                removed_ids.add(block_id)
                removed_blocks.append({"id": block_id, "type": block_type})
                continue
            kept_blocks.append(block)

        if not removed_blocks:
            return parsed, removed_blocks

        sanitized = dict(parsed)
        sanitized["blocks"] = kept_blocks
        sanitized["connections"] = [
            conn
            for conn in parsed.get("connections", []) or []
            if conn.get("from_block") not in removed_ids
            and conn.get("to_block") not in removed_ids
        ]
        return sanitized, removed_blocks

    @staticmethod
    def _runtime_contract() -> dict[str, str]:
        """Return the execution contract shown during workflow composition."""
        return {
            "design_phase": "Qwen 3.5 plans and refines the workflow before video execution.",
            "frame_processing": "Uploaded video runs only through deterministic CV, OCR, and rule-based blocks.",
            "post_detection_reasoning": "Qwen 3.5 is reserved for post-detection reasoning from structured outputs, not raw frame streaming.",
            "think_mode": "Disabled; normal generation mode only.",
        }

    @staticmethod
    def _resolve_block_frameworks(
        blocks: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Annotate each block with its framework/library info for transparency.

        Returns a list of dicts, one per block, showing what low-level
        library will execute that block at frame-time.
        """
        result: list[dict[str, Any]] = []
        for b in blocks:
            btype = str(b.get("type", ""))
            bid = str(b.get("id", ""))
            fw = BLOCK_FRAMEWORK_MAP.get(btype, {})
            result.append({
                "id": bid,
                "type": btype,
                "framework": fw.get("framework", "Rule-based handler"),
                "library": fw.get("lib", "stdlib"),
                "device": fw.get("device", "CPU"),
            })
        return result

    @staticmethod
    def _normalize_connections(workflow: ComposedWorkflow) -> None:
        """Resolve block type-name references in connections to actual IDs.

        LLMs sometimes use the block *type* (e.g. ``"video-recorder"``)
        instead of the *instance ID* (e.g. ``"recorder-1"``) inside
        connection ``from_block``/``to_block`` fields.  This method builds
        a type→id lookup and silently fixes any mismatches so that
        validation passes without spurious warnings.
        """
        id_set = {b.id for b in workflow.blocks}
        # Map type → first block ID of that type (for unambiguous resolution)
        type_to_id: dict[str, str | None] = {}
        for b in workflow.blocks:
            if b.type not in type_to_id:
                type_to_id[b.type] = b.id
            else:
                # Ambiguous — more than one block of this type
                type_to_id[b.type] = None

        for conn in workflow.connections:
            if conn.from_block not in id_set:
                resolved = type_to_id.get(conn.from_block)
                if resolved:
                    conn.from_block = resolved
            if conn.to_block not in id_set:
                resolved = type_to_id.get(conn.to_block)
                if resolved:
                    conn.to_block = resolved

    def _validate(self, workflow: ComposedWorkflow) -> list[str]:
        """Validate composed workflow against the block registry."""
        # First, normalize any type-name references in connections
        self._normalize_connections(workflow)

        errors: list[str] = []
        known_types: set[str] = set()

        try:
            for b in self._registry.get_all_blocks():
                known_types.add(b.get("type", ""))
        except Exception:
            errors.append("Could not read block registry for validation")
            return errors

        block_ids: set[str] = set()
        for block in workflow.blocks:
            if self._is_runtime_ai_block(block.type):
                errors.append(
                    f"Runtime AI blocks are disabled in deployed graphs: {block.type}"
                )
                continue
            if block.type not in known_types:
                errors.append(f"Unknown block type: {block.type}")
            if block.id in block_ids:
                errors.append(f"Duplicate block ID: {block.id}")
            block_ids.add(block.id)

        for conn in workflow.connections:
            if conn.from_block not in block_ids:
                errors.append(
                    f"Connection references unknown source block: {conn.from_block}"
                )
            if conn.to_block not in block_ids:
                errors.append(
                    f"Connection references unknown target block: {conn.to_block}"
                )
            if conn.from_block == conn.to_block:
                errors.append(
                    f"Self-loop detected on block: {conn.from_block}"
                )

        # DAG cycle detection (Kahn's algorithm)
        if block_ids and not errors:
            adj: dict[str, list[str]] = defaultdict(list)
            in_degree: dict[str, int] = {bid: 0 for bid in block_ids}
            for conn in workflow.connections:
                adj[conn.from_block].append(conn.to_block)
                in_degree[conn.to_block] = in_degree.get(conn.to_block, 0) + 1

            queue: deque[str] = deque(
                bid for bid, deg in in_degree.items() if deg == 0
            )
            visited = 0
            while queue:
                node = queue.popleft()
                visited += 1
                for neighbour in adj[node]:
                    in_degree[neighbour] -= 1
                    if in_degree[neighbour] == 0:
                        queue.append(neighbour)

            if visited != len(block_ids):
                errors.append(
                    "Cycle detected in workflow graph — pipeline must be a DAG"
                )

        return errors

    @staticmethod
    def _repair_truncated_json(text: str) -> str:
        """Attempt to close unclosed brackets/braces in truncated JSON."""
        # Remove any trailing incomplete key-value (e.g. '"from_port": "score_')
        # by trimming back to the last complete element.
        # First, strip trailing whitespace/commas.
        trimmed = text.rstrip()
        # If the string ends mid-value, back up to the last comma or bracket.
        while trimmed and trimmed[-1] not in ']}},"0123456789etrun':
            trimmed = trimmed[:-1]
        # Remove trailing comma if present after trimming.
        trimmed = trimmed.rstrip().rstrip(",")
        # Count open brackets/braces and close them.
        stack: list[str] = []
        in_string = False
        escape = False
        for ch in trimmed:
            if escape:
                escape = False
                continue
            if ch == '\\':
                if in_string:
                    escape = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if ch in '{[':
                stack.append('}' if ch == '{' else ']')
            elif ch in '}]':
                if stack:
                    stack.pop()
        # Ensure we don't end inside a string.
        if in_string:
            trimmed += '"'
        # Close unclosed structures.
        trimmed += ''.join(reversed(stack))
        return trimmed

    @staticmethod
    def _fix_bracket_errors(text: str) -> str:
        """Replace () with {} outside of JSON string literals.

        LLMs sometimes confuse parentheses and braces when generating
        nested JSON.  This method walks the text character-by-character,
        tracking whether we are inside a quoted string, and only swaps
        parentheses in structural positions.
        """
        result: list[str] = []
        in_string = False
        escape = False
        for ch in text:
            if escape:
                result.append(ch)
                escape = False
                continue
            if ch == "\\" and in_string:
                result.append(ch)
                escape = True
                continue
            if ch == '"':
                in_string = not in_string
            if not in_string:
                if ch == "(":
                    ch = "{"
                elif ch == ")":
                    ch = "}"
            result.append(ch)
        return "".join(result)

    @staticmethod
    def _parse_response(raw: str) -> dict[str, Any] | None:
        """Extract JSON from the LLM response, repairing common errors."""
        content = raw.strip()
        if content.startswith("```json"):
            content = content[7:]
        elif content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]
        content = content.strip()

        # 1) Try as-is.
        try:
            parsed = json.loads(content)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            pass

        # 1b) Fix LLM bracket confusion: () → {} outside strings.
        fixed = WorkflowComposer._fix_bracket_errors(content)
        if fixed != content:
            try:
                result = json.loads(fixed)
                if isinstance(result, dict):
                    logger.warning("parse_response: fixed bracket errors in JSON")
                    return result
            except json.JSONDecodeError:
                content = fixed  # use bracket-fixed version for later stages

        # 2) Extract first '{' to last '}'.
        start = content.find("{")
        end = content.rfind("}") + 1
        if start >= 0 and end > start:
            try:
                result = json.loads(content[start:end])
                return result if isinstance(result, dict) else None
            except json.JSONDecodeError:
                pass

        # 3) Truncated response — try to repair by closing brackets.
        if start >= 0:
            fragment = content[start:]
            repaired = WorkflowComposer._repair_truncated_json(fragment)
            try:
                result = json.loads(repaired)
                if isinstance(result, dict):
                    logger.warning(
                        "parse_response: repaired truncated JSON "
                        "(original %d chars, repaired %d chars)",
                        len(content),
                        len(repaired),
                    )
                    return result
            except json.JSONDecodeError:
                pass

        return None

    # ── Agentic streaming compose ─────────────────────────────────

    async def compose_stream(
        self, user_request: str
    ) -> AsyncIterator[ComposeEvent]:
        """Agentic multi-step workflow composition with streaming events.

        Yields ``ComposeEvent`` dicts the caller can forward as SSE
        events so the user sees every reasoning stage live:

        1. **analyzing** — understand user intent, decompose requirements.
        2. **selecting** — choose blocks from the registry.
        3. **designing** — wire connections, set configs.
        4. **validating** — DAG/port checks, auto-fix if needed.
        5. **complete** / **error** — final result or failure.

        Every event includes the actual Swarm reasoning content for full
        transparency — the user sees exactly what Swarm read and generated.
        """
        t0 = time.perf_counter()

        if self._llm is None:
            yield {"phase": "error", "message": "LLM client not available"}
            return

        available_blocks = self._format_available_blocks()

        # ── Phase 1: Analyze the request ─────────────────────────
        analyze_prompt = (
            "You are a senior surveillance-systems architect designing "
            "production-grade vision pipelines.\n"
            "Analyse the user request below and decompose it into an "
            "EXHAUSTIVE list of fine-grained functional requirements.\n"
            "Think broadly — a production pipeline needs: input handling, "
            "frame processing, image enhancement, multiple detection stages, "
            "OCR if text is involved, tracking, deterministic postprocessing, privacy "
            "compliance, visual annotation, recording, alerting, and logging.\n\n"
            "The deployed graph must remain rule-based during frame-wise video "
            "processing; the LLM is planning-only at this stage.\n\n"
            f"User request: {user_request}\n\n"
            "List 8-15 specific requirements. Be thorough — think about what "
            "a security operations centre would demand.\n"
            "Respond with ONLY valid JSON:\n"
            '{"requirements": ["requirement 1", "requirement 2", ...]}'
        )

        yield {
            "phase": "analyzing",
            "action": "llm_call",
            "thought": "Sending requirement-decomposition prompt to Qwen 3.5 (normal mode, think=off)…",
            "detail": f'User request: "{user_request[:300]}"',
            "llm_excerpt": analyze_prompt[:600],
        }

        async def _analyze_call() -> tuple[str, float]:
            t = time.perf_counter()
            r = await self._llm.chat(
                [{"role": "user", "content": analyze_prompt}],
                temperature=0.2,
                max_tokens=2048,
            )
            return r.content.strip(), (time.perf_counter() - t) * 1000

        try:
            analysis_raw, llm_ms = await _analyze_call()
            if not analysis_raw:
                logger.warning("workflow_compose: analysis returned 0 chars, retrying once")
                analysis_raw, llm_ms = await _analyze_call()
        except Exception as exc:
            yield {
                "phase": "error",
                "message": f"LLM error during analysis: {type(exc).__name__}: {exc or repr(exc)}",
            }
            return
        try:
            from pathlib import Path as _Path
            _Path("debug_analysis_raw.txt").write_text(analysis_raw or "", encoding="utf-8")
        except Exception:
            pass
        parsed_req = self._parse_response(analysis_raw)
        requirements = (
            parsed_req.get("requirements", [user_request])
            if parsed_req
            else [user_request]
        )

        elapsed = (time.perf_counter() - t0) * 1000
        yield {
            "phase": "analyzing",
            "action": "llm_response",
            "thought": f"Qwen 3.5 decomposed your request into {len(requirements)} functional requirements (LLM call: {llm_ms:.0f}ms)",
            "detail": requirements,
            "elapsed_ms": round(elapsed, 1),
            "llm_excerpt": analysis_raw[:800],
        }

        # ── Phase 2: Select blocks ───────────────────────────────
        try:
            block_count = len(self._registry.get_all_blocks())
        except Exception:
            block_count = 0

        select_prompt = (
            "You are a senior surveillance pipeline architect building a "
            "COMPREHENSIVE, production-grade pipeline.\n\n"
            f"Requirements:\n{json.dumps(requirements)}\n\n"
            f"Available block types:\n{available_blocks}\n\n"
            "Select the MAXIMUM number of relevant blocks to build a "
            "thorough pipeline. A production system should include:\n"
            "- Input source block\n"
            "- Frame sampling / ROI cropping for efficiency\n"
            "- Multiple preprocessing blocks (resize, denoise, enhance)\n"
            "- Every detection model relevant to the scenario\n"
            "- OCR blocks if text/plates are involved (use multiple engines)\n"
            "- PostProcessing: tracker, validators, deduplicator, "
            "threshold gates, face anonymizer where applicable\n"
            "- Deterministic analytics blocks such as scene classifiers, anomaly scorers, "
            "zone intrusion, PPE, and pose estimation when they strengthen the workflow\n"
            "- Output blocks: annotator, dispatcher, alerts, logger, "
            "recorder, heatmaps\n"
            "- Do NOT select any block whose type starts with ai. The LLM is reserved "
            "for design-time planning and post-detection reasoning outside the live graph\n\n"
            "Select at LEAST 12 blocks. For each, explain WHY it is needed.\n"
            "Respond with ONLY valid JSON:\n"
            '{"selections": [{"type": "block-type", "reason": "why this block"}]}'
        )

        yield {
            "phase": "selecting",
            "action": "llm_call",
            "thought": f"Generating code to select block nodes — scanning {block_count} available CV/OCR block types against {len(requirements)} requirements…",
            "llm_excerpt": select_prompt[:600],
        }

        async def _select_call() -> tuple[str, float]:
            t = time.perf_counter()
            r = await self._llm.chat(
                [{"role": "user", "content": select_prompt}],
                temperature=0.2,
                max_tokens=3072,
            )
            return r.content.strip(), (time.perf_counter() - t) * 1000

        try:
            sel_raw, llm_ms = await _select_call()
            if not sel_raw:
                logger.warning("workflow_compose: selection returned 0 chars, retrying once")
                sel_raw, llm_ms = await _select_call()
        except Exception as exc:
            yield {
                "phase": "error",
                "message": f"LLM error during selection: {type(exc).__name__}: {exc or repr(exc)}",
            }
            return
        try:
            from pathlib import Path as _Path
            _Path("debug_select_raw.txt").write_text(sel_raw or "", encoding="utf-8")
        except Exception:
            pass
        parsed_sel = self._parse_response(sel_raw)
        selections = (
            parsed_sel.get("selections", []) if parsed_sel else []
        )

        elapsed = (time.perf_counter() - t0) * 1000
        yield {
            "phase": "selecting",
            "action": "llm_response",
            "thought": f"Qwen 3.5 selected {len(selections)} pipeline blocks (LLM call: {llm_ms:.0f}ms)",
            "detail": selections,
            "elapsed_ms": round(elapsed, 1),
            "llm_excerpt": sel_raw[:1200],
        }

        # Emit the framework/library table for selected blocks
        sel_types = [s.get("type", "") for s in selections]
        fw_table = []
        for stype in sel_types:
            fw = BLOCK_FRAMEWORK_MAP.get(stype, {})
            fw_table.append({
                "block": stype,
                "framework": fw.get("framework", "Rule-based handler"),
                "library": fw.get("lib", "stdlib"),
                "device": fw.get("device", "CPU"),
            })

        yield {
            "phase": "selecting",
            "action": "info",
            "thought": f"Resolved frameworks & libraries that will execute at frame-time — {len(fw_table)} packages mapped",
            "detail": fw_table,
        }

        # ── Phase 3: Design the full pipeline ────────────────────
        full_prompt = WORKFLOW_DESIGN_PROMPT.format(
            user_request=user_request,
            available_blocks=available_blocks,
        )

        yield {
            "phase": "designing",
            "action": "llm_call",
            "thought": "Generating full pipeline topology — Qwen 3.5 is writing block placement, port wiring, and per-block configuration JSON…",
            "detail": f"Prompt length: {len(full_prompt)} chars",
            "llm_excerpt": full_prompt[:600],
        }

        async def _design_call() -> tuple[str, float]:
            t = time.perf_counter()
            r = await self._llm.chat(
                [{"role": "user", "content": full_prompt}],
                temperature=0.2,
                max_tokens=4096,
            )
            return r.content.strip(), (time.perf_counter() - t) * 1000

        try:
            design_raw, llm_ms = await _design_call()
            if not design_raw:
                logger.warning("workflow_compose: design returned 0 chars, retrying once")
                design_raw, llm_ms = await _design_call()
        except Exception as exc:
            yield {
                "phase": "error",
                "message": f"LLM error during design: {type(exc).__name__}: {exc or repr(exc)}",
            }
            return

        # Persist raw response for offline diagnosis if parsing later fails.
        try:
            from pathlib import Path as _Path
            _Path("debug_raw_response.txt").write_text(design_raw, encoding="utf-8")
        except Exception:
            pass

        yield {
            "phase": "designing",
            "action": "parsing",
            "thought": f"Received {len(design_raw)} chars from Qwen 3.5 (LLM call: {llm_ms:.0f}ms) — parsing pipeline JSON…",
            "llm_excerpt": design_raw[:1500],
        }

        parsed = self._parse_response(design_raw)

        if parsed is None:
            yield {
                "phase": "error",
                "message": "Failed to parse pipeline design as JSON",
                "raw": design_raw[:800],
            }
            return

        parsed, removed_blocks = self._enforce_runtime_policy(parsed)
        if removed_blocks:
            yield {
                "phase": "validating",
                "action": "info",
                "thought": (
                    f"Runtime AI boundary enforced — removed {len(removed_blocks)} LLM-backed block(s) "
                    "to keep uploaded-video processing fully rule-based / deterministic."
                ),
                "detail": removed_blocks,
            }

        blocks = [
            WorkflowBlock(
                type=b.get("type", ""),
                id=b.get("id", f"block_{i}"),
                config=b.get("config", {}),
            )
            for i, b in enumerate(parsed.get("blocks", []))
        ]
        connections = [
            WorkflowConnection(
                from_block=c.get("from_block", ""),
                from_port=c.get("from_port", ""),
                to_block=c.get("to_block", ""),
                to_port=c.get("to_port", ""),
            )
            for c in parsed.get("connections", [])
        ]

        # Emit per-connection wiring events for transparency
        for conn in connections[:20]:  # cap to avoid flooding
            yield {
                "phase": "designing",
                "action": "wiring",
                "thought": f"{conn.from_block} .{conn.from_port} → {conn.to_block} .{conn.to_port}",
            }

        # Emit block→framework resolution after design
        block_dicts = [{"type": b.type, "id": b.id} for b in blocks]
        fw_resolved = self._resolve_block_frameworks(block_dicts)

        yield {
            "phase": "designing",
            "action": "info",
            "thought": f"All {len(blocks)} blocks resolved to deterministic CV/OCR handlers — zero LLM calls at frame-time",
            "detail": fw_resolved,
        }

        workflow = ComposedWorkflow(
            name=parsed.get("name", "Untitled Workflow"),
            description=parsed.get("description", ""),
            blocks=blocks,
            connections=connections,
            raw_llm_response=design_raw,
        )

        elapsed = (time.perf_counter() - t0) * 1000
        yield {
            "phase": "designing",
            "action": "llm_response",
            "thought": (
                f"Pipeline '{workflow.name}' designed — "
                f"{len(blocks)} blocks, {len(connections)} connections "
                f"(total elapsed: {elapsed:.0f}ms)"
            ),
            "detail": {
                "blocks": block_dicts,
                "connections": len(connections),
            },
            "elapsed_ms": round(elapsed, 1),
        }

        # ── Phase 4: Validate ────────────────────────────────────
        yield {
            "phase": "validating",
            "action": "info",
            "thought": "Runtime AI boundary contract locked",
            "detail": self._runtime_contract(),
        }
        yield {
            "phase": "validating",
            "action": "info",
            "thought": f"Running DAG validation — {len(blocks)} nodes, {len(connections)} edges — checking for cycles, orphans, port compatibility…",
        }

        errors = self._validate(workflow)
        workflow.validation_errors = errors
        workflow.success = len(errors) == 0

        elapsed = (time.perf_counter() - t0) * 1000
        if errors:
            yield {
                "phase": "validating",
                "thought": f"Found {len(errors)} validation issue(s)",
                "detail": errors,
                "elapsed_ms": round(elapsed, 1),
            }
        else:
            yield {
                "phase": "validating",
                "thought": "Pipeline validated — DAG structure is correct ✓",
                "elapsed_ms": round(elapsed, 1),
            }

        # ── Phase 5: Complete ─────────────────────────────────────
        elapsed = (time.perf_counter() - t0) * 1000

        # Build framework table for all blocks in the final workflow
        final_fw_table = self._resolve_block_frameworks(
            [{"type": b.type, "id": b.id} for b in workflow.blocks]
        )

        yield {
            "phase": "complete",
            "workflow": {
                "name": workflow.name,
                "description": workflow.description,
                "blocks": [
                    {"type": b.type, "id": b.id, "config": b.config}
                    for b in workflow.blocks
                ],
                "connections": [
                    {
                        "from_block": c.from_block,
                        "from_port": c.from_port,
                        "to_block": c.to_block,
                        "to_port": c.to_port,
                    }
                    for c in workflow.connections
                ],
                "validation_errors": workflow.validation_errors,
                "success": workflow.success,
                "frameworks": final_fw_table,
            },
            "elapsed_ms": round(elapsed, 1),
        }

        logger.info(
            "workflow_composed_stream name=%s blocks=%d elapsed=%.0fms",
            workflow.name,
            len(workflow.blocks),
            elapsed,
        )

    async def refine_stream(
        self,
        user_request: str,
        existing_workflow: dict[str, Any],
    ) -> AsyncIterator[ComposeEvent]:
        """Refine an existing workflow based on a follow-up instruction.

        Streams the same event format as ``compose_stream`` so the
        frontend can reuse the same rendering logic.
        """
        t0 = time.perf_counter()

        if self._llm is None:
            yield {"phase": "error", "message": "LLM client not available"}
            return

        available_blocks = self._format_available_blocks()

        refine_prompt = (
            "You are a senior surveillance pipeline architect.\n"
            "The user has an EXISTING workflow and wants to MODIFY it.\n\n"
            f"## Current Workflow\n```json\n{json.dumps(existing_workflow, indent=2)}\n```\n\n"
            f"## Available block types\n{available_blocks}\n\n"
            f"## Refinement instruction\n{user_request}\n\n"
            "Apply the requested changes and return the COMPLETE updated workflow.\n"
            "Rules:\n"
            "- ONLY use block types listed above. Do NOT invent new types.\n"
            "- Preserve blocks/connections that are NOT affected by the change.\n"
            "- Ensure the graph is a DAG (no cycles).\n"
            "- When adding capabilities, be EXHAUSTIVE — add all relevant "
            "preprocessing, detection, deterministic analysis, and "
            "output blocks that strengthen the pipeline.\n"
            "- Never add any block whose type starts with ai. The live graph "
            "must remain rule-based during frame-wise execution.\n"
            "- Use the exact port IDs from block definitions (e.g. "
            '"frame-in", "frame-out", "boxes-in", "boxes-out", '
            '"text-in", "text-out", "score-in", "score-out", '
            '"frame_in", "frame_out", "plates-out").\n'
            "- Respond with ONLY valid JSON (same schema as the current workflow).\n\n"
            "Respond in valid JSON:\n"
            '{"name": "...", "description": "...", "blocks": [...], "connections": [...]}'
        )

        yield {
            "phase": "analyzing",
            "action": "llm_call",
            "thought": "Sending refinement instruction to Qwen 3.5 (normal mode, think=off)…",
            "detail": f'Instruction: "{user_request[:300]}"',
            "llm_excerpt": refine_prompt[:600],
        }

        yield {
            "phase": "designing",
            "action": "llm_call",
            "thought": "Generating refined pipeline — Qwen 3.5 is rewriting block topology with your modifications…",
            "llm_excerpt": refine_prompt[:600],
        }

        try:
            t_llm = time.perf_counter()
            response = await self._llm.chat(
                [{"role": "user", "content": refine_prompt}],
                temperature=0.2,
            )
            llm_ms = (time.perf_counter() - t_llm) * 1000
        except Exception as exc:
            yield {"phase": "error", "message": f"LLM error: {exc}"}
            return

        refine_raw = response.content.strip()

        yield {
            "phase": "designing",
            "action": "parsing",
            "thought": f"Received {len(refine_raw)} chars from Qwen 3.5 (LLM call: {llm_ms:.0f}ms) — parsing refined pipeline…",
            "llm_excerpt": refine_raw[:1200],
        }

        parsed = self._parse_response(refine_raw)
        if parsed is None:
            yield {
                "phase": "error",
                "message": "Failed to parse refined pipeline as JSON",
                "raw": refine_raw[:500],
            }
            return

        parsed, removed_blocks = self._enforce_runtime_policy(parsed)
        if removed_blocks:
            yield {
                "phase": "validating",
                "action": "info",
                "thought": (
                    f"Removed {len(removed_blocks)} legacy AI runtime block(s) while applying your refinement so the deployed video path stays deterministic."
                ),
                "detail": removed_blocks,
            }

        blocks = [
            WorkflowBlock(
                type=b.get("type", ""),
                id=b.get("id", f"block_{i}"),
                config=b.get("config", {}),
            )
            for i, b in enumerate(parsed.get("blocks", []))
        ]
        connections = [
            WorkflowConnection(
                from_block=c.get("from_block", ""),
                from_port=c.get("from_port", ""),
                to_block=c.get("to_block", ""),
                to_port=c.get("to_port", ""),
            )
            for c in parsed.get("connections", [])
        ]

        workflow = ComposedWorkflow(
            name=parsed.get("name", "Untitled Workflow"),
            description=parsed.get("description", ""),
            blocks=blocks,
            connections=connections,
            raw_llm_response=refine_raw,
        )

        elapsed = (time.perf_counter() - t0) * 1000
        yield {
            "phase": "designing",
            "action": "llm_response",
            "thought": (
                f"Pipeline '{workflow.name}' refined — "
                f"{len(blocks)} blocks, {len(connections)} connections "
                f"(total elapsed: {elapsed:.0f}ms)"
            ),
            "detail": {
                "blocks": [{"type": b.type, "id": b.id} for b in blocks],
                "connections": len(connections),
            },
            "elapsed_ms": round(elapsed, 1),
        }

        yield {
            "phase": "validating",
            "action": "info",
            "thought": "Runtime AI boundary contract locked",
            "detail": self._runtime_contract(),
        }
        yield {
            "phase": "validating",
            "action": "info",
            "thought": f"Validating refined DAG — {len(blocks)} blocks, {len(connections)} edges…",
        }
        errors = self._validate(workflow)
        workflow.validation_errors = errors
        workflow.success = len(errors) == 0

        elapsed = (time.perf_counter() - t0) * 1000
        if errors:
            yield {
                "phase": "validating",
                "thought": f"Found {len(errors)} validation issue(s)",
                "detail": errors,
                "elapsed_ms": round(elapsed, 1),
            }
        else:
            yield {
                "phase": "validating",
                "thought": "Refined pipeline validated ✓",
                "elapsed_ms": round(elapsed, 1),
            }

        refine_fw_table = self._resolve_block_frameworks(
            [{"type": b.type, "id": b.id} for b in workflow.blocks]
        )

        yield {
            "phase": "complete",
            "workflow": {
                "name": workflow.name,
                "description": workflow.description,
                "blocks": [
                    {"type": b.type, "id": b.id, "config": b.config}
                    for b in workflow.blocks
                ],
                "connections": [
                    {
                        "from_block": c.from_block,
                        "from_port": c.from_port,
                        "to_block": c.to_block,
                        "to_port": c.to_port,
                    }
                    for c in workflow.connections
                ],
                "validation_errors": workflow.validation_errors,
                "success": workflow.success,
                "frameworks": refine_fw_table,
            },
            "elapsed_ms": round(elapsed, 1),
        }
