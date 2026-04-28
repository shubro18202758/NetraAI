"""Tests for the VRAM budget enforcer (UniMind Swarm hosted LLM + local CV)."""

from __future__ import annotations

import pytest


class TestComputeBudget:
    """Test the budget computation logic."""

    def test_default_budget_fits(self):
        from uni_vision.monitoring.vram_budget import compute_budget

        report = compute_budget()
        assert report.fits is True
        assert report.ceiling_mb == 8192
        # total = LLM(6600) + KV(384) + CV(2048) + SYS(512) = 9544
        assert report.total_allocated_mb == 9544
        # swap peak = max(6600+384, 2048) + 512 = 7496
        assert report.peak_allocated_mb == 7496
        assert report.headroom_mb == 8192 - 7496

    def test_budget_regions_add_up(self):
        from uni_vision.monitoring.vram_budget import compute_budget

        report = compute_budget()
        total = (
            report.region_a_llm_weights_mb
            + report.region_b_kv_cache_mb
            + report.region_c_vision_workspace_mb
            + report.region_d_system_overhead_mb
        )
        assert total == report.total_allocated_mb

    def test_budget_exceeds_ceiling(self):
        from uni_vision.monitoring.vram_budget import compute_budget

        report = compute_budget(ceiling_mb=2000)
        assert report.fits is False
        assert report.headroom_mb < 0

    def test_low_headroom_warning(self):
        from uni_vision.monitoring.vram_budget import compute_budget

        # swap peak = 7496; ceiling 7600 → headroom = 104 (< 256 threshold)
        report = compute_budget(ceiling_mb=7600)
        assert report.fits is True
        assert any("Headroom critically low" in w for w in report.warnings)

    def test_custom_regions(self):
        from uni_vision.monitoring.vram_budget import compute_budget

        report = compute_budget(
            ceiling_mb=16384,
            llm_weights_mb=2000,
            kv_cache_mb=256,
            vision_workspace_mb=4096,
            system_overhead_mb=1024,
        )
        # total = 2000+256+4096+1024 = 7376
        assert report.total_allocated_mb == 7376
        # swap peak = max(2256, 4096)+1024 = 5120
        assert report.peak_allocated_mb == 5120
        assert report.headroom_mb == 16384 - 5120
        assert report.fits is True


class TestValidateBudget:
    """Test validate_budget which raises on overflow."""

    def test_validate_passes(self):
        from uni_vision.monitoring.vram_budget import validate_budget

        report = validate_budget()
        assert report.fits is True

    def test_validate_raises_on_overflow(self):
        from uni_vision.monitoring.vram_budget import validate_budget

        with pytest.raises(MemoryError, match="VRAM budget exceeded"):
            validate_budget(ceiling_mb=2000)


class TestConstants:
    """Verify VRAM constants."""

    def test_ceiling(self):
        from uni_vision.monitoring.vram_budget import VRAM_CEILING_MB

        assert VRAM_CEILING_MB == 8192

    def test_yolov8n_engine_size(self):
        from uni_vision.monitoring.vram_budget import YOLOV8N_INT8_SINGLE_MB

        assert YOLOV8N_INT8_SINGLE_MB == 45

    def test_vision_workspace(self):
        from uni_vision.monitoring.vram_budget import VISION_WORKSPACE_MB

        assert VISION_WORKSPACE_MB == 2048

    def test_system_overhead(self):
        from uni_vision.monitoring.vram_budget import SYSTEM_OVERHEAD_MB

        assert SYSTEM_OVERHEAD_MB == 512
