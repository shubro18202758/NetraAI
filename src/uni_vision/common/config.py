"""YAML configuration loader with environment variable resolution.

Loads config/default.yaml, merges with config/cameras.yaml and
config/models.yaml, then resolves UV_-prefixed environment overrides
via pydantic-settings.  Provides a single validated AppConfig instance
used throughout the application.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# ── Locate config directory relative to project root ──────────────

_PROJECT_ROOT = Path(__file__).resolve().parents[3]  # src/uni_vision/common → project root
_CONFIG_DIR = _PROJECT_ROOT / "config"


def _load_yaml(path: Path) -> dict[str, Any]:
    """Read a single YAML file and return its content as a dict."""
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


# ── Pydantic sub-models ──────────────────────────────────────────


class HardwareConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="UV_")

    device: str = "cuda"
    cuda_device_index: int = 0
    vram_ceiling_mb: int = 8192
    vram_safety_margin_mb: int = 256
    vram_poll_interval_ms: int = 500


class VRAMBudgets(BaseSettings):
    """Static VRAM region budgets — spec §2.1.

    With Qwen 3.5 (local Ollama) the LLM is fully off-device, so Region A
    and Region B reservations are zeroed out and reclaimed by the
    vision workspace.
    """

    llm_weights_mb: int = 0          # LLM is now hosted on local Ollama — no local weights
    kv_cache_mb: int = 0             # KV cache lives on local Ollama side
    vision_workspace_mb: int = 2048
    system_overhead_mb: int = 512


class PipelineConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="UV_")

    stream_queue_maxsize: int = 50
    inference_queue_maxsize: int = 10
    inference_queue_high_water: int = 8
    inference_queue_low_water: int = 3
    adaptive_throttle_factor: float = 0.5


class ProfilingConfig(BaseSettings):
    """Runtime profiling toggle and history parameters — spec §12."""

    model_config = SettingsConfigDict(env_prefix="UV_PROFILING_")

    enabled: bool = True
    device_index: int = 0
    history_size: int = 512
    validate_vram_budget_on_start: bool = True


class QuantizationConfig(BaseSettings):
    """Model quantization descriptors — documentation only, not runtime.

    These mirror TensorRT engine formats so operators can verify
    the expected model configuration at a glance.
    LLM fields retained for structural compatibility but set to 'none'.
    """

    model_config = SettingsConfigDict(env_prefix="UV_QUANT_")

    vision_format: str = "INT8"  # TensorRT INT8 calibrated
    vision_engine_ext: str = ".engine"


class CircuitBreakerConfig(BaseSettings):
    failure_threshold: int = 3
    failure_window_s: int = 60
    recovery_timeout_s: int = 30


class DatabaseConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="UV_POSTGRES_")

    dsn: str = "postgresql://uni_vision:changeme@localhost:5432/uni_vision"
    pool_min: int = 2
    pool_max: int = 8


class StorageConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="UV_S3_")

    endpoint: str = "http://localhost:9000"
    bucket: str = "uni-vision-images"
    access_key: str = "minioadmin"
    secret_key: str = "minioadmin"
    region: str = "us-east-1"


class RedisConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="UV_REDIS_")

    url: str = "redis://localhost:6379/0"


class APIConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="UV_API_")

    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 1
    api_keys: str = ""  # comma-separated API keys; empty = auth disabled
    rate_limit_rpm: int = 120  # requests per minute per IP; 0 = disabled
    cors_origins: str = ""  # comma-separated origins; empty = allow all (dev only)


class LoggingConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="UV_")

    log_level: str = "INFO"
    log_format: str = "json"


class CameraSourceConfig(BaseSettings):
    camera_id: str = ""
    source_url: str = ""
    location_tag: str = ""
    fps_target: int = 15
    enabled: bool = True


class FrameSamplingConfig(BaseSettings):
    """pHash-based temporal dedup parameters — spec §S1."""

    model_config = SettingsConfigDict(env_prefix="UV_FRAME_SAMPLING_")

    phash_size: int = 32
    hamming_distance_threshold: int = 5


class ModelEntry(BaseSettings):
    model_path: str = ""
    model_format: str = "onnx"
    input_size: list[int] = Field(default_factory=lambda: [640, 640])
    confidence_threshold: float = 0.60
    nms_iou_threshold: float = 0.45
    classes: dict[int, str] = Field(default_factory=dict)
    multi_plate_policy: str = "highest_confidence"


class DeskewConfig(BaseSettings):
    """Geometric correction parameters — spec §4 S5."""

    enabled: bool = True
    max_skew_degrees: float = 30.0
    skip_threshold_degrees: float = 3.0
    canny_low: int = 50
    canny_high: int = 150
    hough_threshold: int = 80
    hough_min_line_length: int = 50
    hough_max_line_gap: int = 10


class EnhanceConfig(BaseSettings):
    """Photometric enhancement parameters — spec §4 S6."""

    resize_enabled: bool = True
    resize_min_height: int = 200

    clahe_enabled: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: list[int] = Field(default_factory=lambda: [8, 8])

    gaussian_blur_enabled: bool = True
    gaussian_kernel_size: list[int] = Field(default_factory=lambda: [3, 3])

    bilateral_enabled: bool = True
    bilateral_d: int = 9
    bilateral_sigma_color: float = 75.0
    bilateral_sigma_space: float = 75.0


class PreprocessingConfig(BaseSettings):
    """Detection preprocessing chain — spec §4 S4-S6."""

    padding_px: int = 5
    deskew: DeskewConfig = Field(default_factory=DeskewConfig)
    enhance: EnhanceConfig = Field(default_factory=EnhanceConfig)


class FallbackOCRConfig(BaseSettings):
    """Lightweight fallback OCR engine parameters — spec §9.1 Strategy."""

    model_config = SettingsConfigDict(env_prefix="UV_FALLBACK_OCR_")

    engine: str = "easyocr"  # easyocr | paddleocr
    languages: list[str] = Field(default_factory=lambda: ["en"])
    gpu: bool = False  # fallback runs on CPU to respect VRAM budget
    confidence_threshold: float = 0.4
    allowlist: str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


class ValidationConfig(BaseSettings):
    """Deterministic validation parameters — spec §4 S8.

    Character correction map: keys are OCR-confused characters,
    values are their correct counterparts at that position category
    (alpha or digit).  Applied positionally based on locale regex.
    """

    model_config = SettingsConfigDict(env_prefix="UV_VALIDATION_")

    # Locale-aware regex patterns (evaluated top-to-bottom, first match wins)
    locale_patterns: dict[str, str] = Field(
        default_factory=lambda: {
            "IN": r"^[A-Z]{2}[0-9]{2}[A-Z]{1,2}[0-9]{4}$",
            "GENERIC": r"^[A-Z0-9]{4,10}$",
        }
    )
    default_locale: str = "IN"

    # Character confusion substitution pairs (bidirectional)
    char_corrections: dict[str, str] = Field(
        default_factory=lambda: {
            "O": "0",
            "0": "O",
            "I": "1",
            "1": "I",
            "S": "5",
            "5": "S",
            "B": "8",
            "8": "B",
            "D": "0",
            "Z": "2",
            "2": "Z",
            "G": "6",
            "6": "G",
        }
    )

    # Confidence below this triggers LLM adjudication even if regex passes
    adjudication_confidence_threshold: float = 0.75


class AdjudicationConfig(BaseSettings):
    """Deterministic adjudicator parameters for S8 re-evaluation."""

    model_config = SettingsConfigDict(env_prefix="UV_ADJUDICATION_")

    enabled: bool = True
    timeout_s: float = 5.0
    max_retries: int = 1


class DeduplicationConfig(BaseSettings):
    """Sliding-window temporal deduplication — spec §4 S8.

    Suppresses redundant detections of the same object across
    consecutive frames within the configured time window.
    """

    model_config = SettingsConfigDict(env_prefix="UV_DEDUP_")

    window_seconds: float = 10.0
    purge_interval_seconds: float = 5.0


class DispatchConfig(BaseSettings):
    """Async dispatch parameters — spec §4 S8.

    Controls the decoupled persistence task that commits metadata to
    the database and archives images to object storage.
    """

    model_config = SettingsConfigDict(env_prefix="UV_DISPATCH_")

    queue_maxsize: int = 256
    db_write_timeout_s: float = 2.0
    image_upload_timeout_s: float = 3.0
    max_retries: int = 2
    retry_base_delay_s: float = 0.25
    image_format: str = "png"


class RetentionConfig(BaseSettings):
    """Automated data retention policy for production deployments.

    Controls periodic cleanup of old detection records and audit logs
    to keep the database size manageable.
    """

    model_config = SettingsConfigDict(env_prefix="UV_RETENTION_")

    enabled: bool = False
    max_age_days: int = 90
    audit_max_age_days: int = 180
    check_interval_hours: float = 24.0
    batch_size: int = 1000


class OllamaConfig(BaseSettings):
    """Local Ollama LLM connection parameters (Qwen 3.5 9B Q4_K_M).

    All UniMind LLM calls (autonomous planner, workflow composer, risk
    analyser, chat) flow through a single local Ollama server. With no
    remote rate limit, the HTTP pool and per-call token budget are tuned
    for high-concurrency local inference.
    """

    model_config = SettingsConfigDict(env_prefix="UV_OLLAMA_")

    base_url: str = "http://localhost:11434"
    model: str = "qwen3.5:9b-q4_K_M"
    timeout_s: float = 300.0
    num_ctx: int = 16384
    num_predict: int = 6144
    temperature: float = 0.2
    top_p: float = 0.9
    top_k: int = 40
    keep_alive: str = "30m"
    max_connections: int = 64
    max_keepalive_connections: int = 32


class SwarmConfig(BaseSettings):
    """Qwen 3.5 orchestration configuration.

    The swarm is a multi-role, multi-call ensemble that replaces the
    single Qwen 3.5 model.  Each role can fan out N parallel calls
    (ensemble) and the results are merged either by majority vote or
    by an adjudicator LLM that synthesises a final answer.
    """

    model_config = SettingsConfigDict(env_prefix="UV_SWARM_")

    # ── Models (Qwen 3.5 model) ────────────────────────────────────
    vision_model: str = "qwen3.5:9b-q4_K_M"
    text_model: str = "qwen3.5:9b-q4_K_M"
    utility_model: str = "qwen3.5:9b-q4_K_M"
    adjudicator_model: str = "qwen3.5:9b-q4_K_M"

    # ── Ensemble behaviour ───────────────────────────────────────
    default_fanout: int = 4
    # "adjudicate" → ask adjudicator_model to synthesise; "majority" → vote; "first" → first-success
    default_mode: str = "adjudicate"
    member_timeout_s: float = 30.0
    # Each ensemble member gets temperature = base + uniform(0, jitter)
    temperature_jitter: float = 0.15
    base_temperature: float = 0.2
    max_tokens: int = 2048

    # Per-role fan-out overrides (JSON / dotenv: '{"VisionScout":2,"RiskAnalyst":4}').
    # Tuned for the 30-key Ollama client (900 RPM aggregate): high-value
    # reasoning roles fan out to 5 diverse members; vision/domain to 4;
    # adjudicator stays single (it merges, not votes).
    per_role_fanout: dict[str, int] = Field(
        default_factory=lambda: {
            "Planner": 5,
            "VisionScout": 4,
            "RiskAnalyst": 5,
            "AnomalyHunter": 5,
            "DomainExpert": 4,
            "Adjudicator": 1,
            "Utility": 2,
        }
    )


class AgentConfig(BaseSettings):
    """Agentic reasoning sub-system configuration."""

    model_config = SettingsConfigDict(env_prefix="UV_AGENT_")

    enabled: bool = True
    max_iterations: int = 10
    llm_timeout_s: float = 60.0
    max_tokens: int = 1024
    memory_budget_tokens: int = 3072
    tool_timeout_s: float = 10.0
    enable_workflow_design: bool = True
    enable_anomaly_analysis: bool = True
    enable_risk_analysis: bool = True


class ManagerConfig(BaseSettings):
    """Manager Agent configuration — Qwen-3.5-powered pipeline orchestrator.

    The Manager Agent delegates reasoning, scene analysis and component
    selection to the Qwen 3.5 (local Ollama).  No local LLM VRAM is reserved.
    """

    model_config = SettingsConfigDict(env_prefix="UV_MANAGER_")

    enabled: bool = True
    hub_cache_dir: str = "~/.cache/uni_vision/hub"
    http_timeout_s: float = 30.0
    max_search_results: int = 20
    vram_total_mb: int = 8192
    vram_reserved_mb: int = 0  # Qwen 3.5 served by local Ollama outside the manager's VRAM budget
    prefer_trusted: bool = True
    auto_download: bool = True
    max_concurrent_downloads: int = 2
    component_warmup: bool = True
    default_scene: str = "general"
    trusted_sources: str = ""  # comma-separated; empty = built-in list only


# ── Databricks add-on configuration ──────────────────────────────


class DeltaLakeConfig(BaseSettings):
    """Delta Lake detection sink — ACID versioned storage."""

    model_config = SettingsConfigDict(env_prefix="UV_DELTA_")

    table_path: str = "./data/delta/detections"
    audit_table_path: str = "./data/delta/audit_log"
    partition_columns: list[str] = Field(default_factory=lambda: ["camera_id"])
    checkpoint_interval: int = 50
    vacuum_retain_hours: int = 168  # 7 days
    enable_time_travel: bool = True
    max_versions: int = 500


class MLflowConfig(BaseSettings):
    """MLflow inference experiment tracking."""

    model_config = SettingsConfigDict(env_prefix="UV_MLFLOW_")

    tracking_uri: str = "./data/mlflow"
    experiment_name: str = "uni-vision-inference"
    log_every_n_frames: int = 50
    log_system_metrics: bool = True
    register_models: bool = True
    run_name_prefix: str = "uv-pipeline"


class SparkAnalyticsConfig(BaseSettings):
    """PySpark batch analytics engine."""

    model_config = SettingsConfigDict(env_prefix="UV_SPARK_")

    master: str = "local[*]"
    app_name: str = "UniVisionAnalytics"
    driver_memory: str = "2g"
    executor_memory: str = "1g"
    shuffle_partitions: int = 4
    delta_table_path: str = "./data/delta/detections"


class FAISSConfig(BaseSettings):
    """FAISS vector search for plate similarity and agent RAG."""

    model_config = SettingsConfigDict(env_prefix="UV_FAISS_")

    index_path: str = "./data/faiss/detection_index.bin"
    metadata_path: str = "./data/faiss/detection_metadata.json"
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_dim: int = 384
    nprobe: int = 10
    top_k: int = 20
    similarity_threshold: float = 0.65
    rebuild_interval_s: float = 3600.0


class DatabricksConfig(BaseSettings):
    """Top-level Databricks integration toggle and sub-configs.

    When ``enabled`` is *False*, all Databricks add-ons are skipped
    and the system behaves identically to the base architecture.
    """

    model_config = SettingsConfigDict(env_prefix="UV_DATABRICKS_")

    enabled: bool = False
    delta: DeltaLakeConfig = Field(default_factory=DeltaLakeConfig)
    mlflow: MLflowConfig = Field(default_factory=MLflowConfig)
    spark: SparkAnalyticsConfig = Field(default_factory=SparkAnalyticsConfig)
    faiss: FAISSConfig = Field(default_factory=FAISSConfig)


# ── Top-level application config ─────────────────────────────────


class AppConfig(BaseSettings):
    """Aggregated, validated configuration for the entire pipeline."""

    model_config = SettingsConfigDict(
        env_prefix="UV_",
        env_nested_delimiter="__",
    )

    hardware: HardwareConfig = Field(default_factory=HardwareConfig)
    vram_budgets: VRAMBudgets = Field(default_factory=VRAMBudgets)
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    circuit_breaker: CircuitBreakerConfig = Field(default_factory=CircuitBreakerConfig)
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    redis: RedisConfig = Field(default_factory=RedisConfig)
    api: APIConfig = Field(default_factory=APIConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    cameras: list[CameraSourceConfig] = Field(default_factory=list)
    models: dict[str, ModelEntry] = Field(default_factory=dict)
    frame_sampling: FrameSamplingConfig = Field(default_factory=FrameSamplingConfig)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    fallback_ocr: FallbackOCRConfig = Field(default_factory=FallbackOCRConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    adjudication: AdjudicationConfig = Field(default_factory=AdjudicationConfig)
    deduplication: DeduplicationConfig = Field(default_factory=DeduplicationConfig)
    dispatch: DispatchConfig = Field(default_factory=DispatchConfig)
    profiling: ProfilingConfig = Field(default_factory=ProfilingConfig)
    quantization: QuantizationConfig = Field(default_factory=QuantizationConfig)
    retention: RetentionConfig = Field(default_factory=RetentionConfig)
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    swarm: SwarmConfig = Field(default_factory=SwarmConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    manager: ManagerConfig = Field(default_factory=ManagerConfig)
    databricks: DatabricksConfig = Field(default_factory=DatabricksConfig)
    visualizer_enabled: bool = False


def get_primary_llm_config(config: AppConfig | Any | None) -> SwarmConfig:
    """Return the active primary LLM config — now the Qwen 3.5.

    Retained for backward compatibility with code that previously
    expected a legacy Swarm-shaped object; callers should migrate to reading
    ``config.swarm`` directly.
    """
    if config is None:
        return SwarmConfig()

    swarm_cfg = getattr(config, "swarm", None)
    if swarm_cfg is not None:
        return cast(SwarmConfig, swarm_cfg)

    return SwarmConfig()


def load_config(
    config_dir: Path | None = None,
) -> AppConfig:
    """Build the validated ``AppConfig`` from YAML files + env vars.

    Resolution order (later overrides earlier):
      1. config/default.yaml
      2. config/cameras.yaml  → ``cameras`` list
      3. config/models.yaml   → ``models`` dict
      4. UV_-prefixed environment variables
    """
    config_dir = config_dir or _CONFIG_DIR

    # 1. Base configuration from default.yaml
    base: dict[str, Any] = _load_yaml(config_dir / "default.yaml")

    # 2. Merge camera sources
    cameras_raw = _load_yaml(config_dir / "cameras.yaml")
    if "cameras" in cameras_raw:
        base["cameras"] = cameras_raw["cameras"]

    # 3. Merge model definitions + frame_sampling + preprocessing config
    models_raw = _load_yaml(config_dir / "models.yaml")
    if "frame_sampling" in models_raw:
        base["frame_sampling"] = models_raw["frame_sampling"]
    if "preprocessing" in models_raw:
        base["preprocessing"] = models_raw["preprocessing"]

    # Extract detector entries — top-level keys that are not frame_sampling/preprocessing
    detector_entries: dict[str, Any] = {}
    for key, val in models_raw.items():
        if key in ("frame_sampling", "preprocessing"):
            continue
        if isinstance(val, dict):
            detector_entries[key] = val
    if detector_entries:
        base["models"] = detector_entries

    # 4. Construct config — pydantic-settings auto-reads env vars
    return AppConfig(**base)
