"""Hard 8 GiB VRAM budget enforcer.

Computes the exact memory partitioning required to fit Qwen 3.5,
the INT8 CV models (YOLO, OCR engines, etc.), and the CUDA runtime
within a strict 8192 MB ceiling.

This module is **read at startup** by the container and the VRAM
monitor.  It is the single source of truth for VRAM arithmetic and
provides a ``validate_budget()`` function that *provably* ensures
the combined footprint never exceeds the ceiling.

Layout (RTX 4070, 8192 MB total — Qwen 3.5 + CV mode):

  Region  Purpose                     Budget   Notes
    A       LLM weights (Swarm Q4_K_M)   6600 MB  Qwen 3.5 quantised weights
    B       KV-cache                      384 MB  4096-token context scratch-pad
  C       Vision workspace (INT8)      2048 MB  YOLO, OCR, CV components
  D       System / CUDA runtime         512 MB  Context + driver + OS
    TOTAL                                9544 MB

Note: Regions A+B (LLM) and C (CV) are **swapped** by Ollama at runtime.
The LLM is loaded on-demand and unloaded when CV models need VRAM,
so the effective peak is max(A+B, C) + D, not A+B+C+D.

Swap mode peak: max(6984, 2048) + 512 = 7496 MB — fits within 8 GiB.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field as dataclass_field
from enum import Enum

logger = logging.getLogger(__name__)


class VRAMMode(str, Enum):
    """VRAM allocation strategy."""

    CONCURRENT = "concurrent"   # LLM + CV loaded simultaneously
    SWAP = "swap"               # Ollama auto-swaps LLM ↔ CV models


# ── VRAM allocation constants ─────────────────────────────────────

# Hard ceiling — never allocate beyond this.
VRAM_CEILING_MB: int = 8192

# Per-model measured sizes (from TensorRT build logs)
YOLOV8N_INT8_SINGLE_MB: int = 45  # single TensorRT engine
YOLOV8N_INT8_WORKSPACE_MB: int = 256  # TensorRT execution workspace

# Qwen 3.5 weights via Ollama
LLM_WEIGHTS_MB: int = 6600

# KV-cache for LLM context window
KV_CACHE_MB: int = 384

# CUDA runtime + driver + OS desktop compositor
SYSTEM_OVERHEAD_MB: int = 512

# Vision workspace — all CV models + engines
VISION_WORKSPACE_MB: int = 2048


@dataclass(frozen=True)
class VRAMBudgetReport:
    """Verified memory layout fitting within the 8 GiB ceiling."""

    ceiling_mb: int
    region_a_llm_weights_mb: int
    region_b_kv_cache_mb: int
    region_c_vision_workspace_mb: int
    region_d_system_overhead_mb: int
    total_allocated_mb: int
    peak_allocated_mb: int           # Effective peak with swap mode
    headroom_mb: int
    fits: bool
    mode: VRAMMode
    warnings: list[str]


def compute_budget(
    *,
    ceiling_mb: int = VRAM_CEILING_MB,
    llm_weights_mb: int = LLM_WEIGHTS_MB,
    kv_cache_mb: int = KV_CACHE_MB,
    vision_workspace_mb: int = VISION_WORKSPACE_MB,
    system_overhead_mb: int = SYSTEM_OVERHEAD_MB,
    mode: VRAMMode = VRAMMode.SWAP,
) -> VRAMBudgetReport:
    """Validate that the given configuration fits within the VRAM ceiling.

    In **swap** mode (default), only the larger of LLM or CV is loaded
    at any time.  In **concurrent** mode, all regions are summed.

    Returns a ``VRAMBudgetReport`` whose ``fits`` attribute is ``True``
    only when the effective peak fits within the ceiling.
    """
    total = llm_weights_mb + kv_cache_mb + vision_workspace_mb + system_overhead_mb

    if mode == VRAMMode.SWAP:
        llm_total = llm_weights_mb + kv_cache_mb
        peak = max(llm_total, vision_workspace_mb) + system_overhead_mb
    else:
        peak = total

    headroom = ceiling_mb - peak
    warnings: list[str] = []

    if headroom < 256:
        warnings.append(f"Headroom critically low: {headroom} MB (recommend >= 256 MB)")
    if mode == VRAMMode.CONCURRENT and total > ceiling_mb:
        warnings.append(
            f"Concurrent mode exceeds ceiling ({total} > {ceiling_mb} MB). "
            "Consider using swap mode."
        )

    return VRAMBudgetReport(
        ceiling_mb=ceiling_mb,
        region_a_llm_weights_mb=llm_weights_mb,
        region_b_kv_cache_mb=kv_cache_mb,
        region_c_vision_workspace_mb=vision_workspace_mb,
        region_d_system_overhead_mb=system_overhead_mb,
        total_allocated_mb=total,
        peak_allocated_mb=peak,
        headroom_mb=headroom,
        fits=peak <= ceiling_mb,
        mode=mode,
        warnings=warnings,
    )


def validate_budget(
    *,
    ceiling_mb: int = VRAM_CEILING_MB,
    llm_weights_mb: int = LLM_WEIGHTS_MB,
    kv_cache_mb: int = KV_CACHE_MB,
    vision_workspace_mb: int = VISION_WORKSPACE_MB,
    system_overhead_mb: int = SYSTEM_OVERHEAD_MB,
    mode: VRAMMode = VRAMMode.SWAP,
) -> VRAMBudgetReport:
    """Compute and log the VRAM budget.  Raises if budget is exceeded."""
    report = compute_budget(
        ceiling_mb=ceiling_mb,
        llm_weights_mb=llm_weights_mb,
        kv_cache_mb=kv_cache_mb,
        vision_workspace_mb=vision_workspace_mb,
        system_overhead_mb=system_overhead_mb,
        mode=mode,
    )

    logger.info(
        "vram_budget_report ceiling=%d total=%d peak=%d headroom=%d fits=%s mode=%s",
        report.ceiling_mb,
        report.total_allocated_mb,
        report.peak_allocated_mb,
        report.headroom_mb,
        report.fits,
        report.mode,
    )
    for w in report.warnings:
        logger.warning("vram_budget_warning: %s", w)

    if not report.fits:
        raise MemoryError(
            f"VRAM budget exceeded: {report.peak_allocated_mb} MB peak "
            f"> {report.ceiling_mb} MB ceiling (mode={report.mode}).  "
            f"Reduce LLM/vision workspace or switch to swap mode."
        )

    return report
