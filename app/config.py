"""Application configuration.

All fields can be overridden by environment variables of the same upper-case name.
See docs/LLD.md §3 for the canonical reference.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore", case_sensitive=False, populate_by_name=True)

    # Paths / model loading
    model_dir: Path = Field(default=Path("./models"), validation_alias=AliasChoices("MODEL_DIR", "model_dir"))
    calibration_path: str = Field(default="calibration.json", validation_alias=AliasChoices("CALIBRATION_PATH", "calibration_path"))

    # Audio / preprocessing
    target_sr: int = Field(default=16000, validation_alias=AliasChoices("TARGET_SR", "target_sr"))
    max_upload_mb: int = Field(default=10, validation_alias=AliasChoices("MAX_UPLOAD_MB", "max_upload_mb"))
    max_audio_seconds: float = Field(default=60.0, validation_alias=AliasChoices("MAX_AUDIO_SECONDS", "max_audio_seconds"))
    analysis_window_s: float = Field(default=8.0, validation_alias=AliasChoices("ANALYSIS_WINDOW_S", "analysis_window_s"))

    # Quality gate thresholds
    min_duration_s: float = Field(default=0.5, validation_alias=AliasChoices("MIN_DURATION_S", "min_duration_s"))
    min_voiced_s: float = Field(default=1.0, validation_alias=AliasChoices("MIN_VOICED_S", "min_voiced_s"))
    good_voiced_s: float = Field(default=2.0, validation_alias=AliasChoices("GOOD_VOICED_S", "good_voiced_s"))
    silence_dbfs: float = Field(default=-55.0, validation_alias=AliasChoices("SILENCE_DBFS", "silence_dbfs"))
    snr_insufficient_db: float = Field(default=0.0, validation_alias=AliasChoices("SNR_INSUFFICIENT_DB", "snr_insufficient_db"))
    snr_degraded_db: float = Field(default=10.0, validation_alias=AliasChoices("SNR_DEGRADED_DB", "snr_degraded_db"))
    clip_degraded_ratio: float = Field(default=0.01, validation_alias=AliasChoices("CLIP_DEGRADED_RATIO", "clip_degraded_ratio"))
    narrowband_hz: int = Field(default=4000, validation_alias=AliasChoices("NARROWBAND_HZ", "narrowband_hz"))

    # Decision policy
    degraded_conf_factor: float = Field(default=0.8, validation_alias=AliasChoices("DEGRADED_CONF_FACTOR", "degraded_conf_factor"))
    gender_min_conf: float = Field(default=0.60, validation_alias=AliasChoices("GENDER_MIN_CONF", "gender_min_conf"))
    age_min_conf: float = Field(default=0.35, validation_alias=AliasChoices("AGE_MIN_CONF", "age_min_conf"))
    language_min_conf: float = Field(default=0.40, validation_alias=AliasChoices("LANGUAGE_MIN_CONF", "language_min_conf"))
    child_threshold: float = Field(default=0.50, validation_alias=AliasChoices("CHILD_THRESHOLD", "child_threshold"))
    age_sigma_years: float = Field(default=10.0, validation_alias=AliasChoices("AGE_SIGMA_YEARS", "age_sigma_years"))
    language_candidates: str = Field(default="", validation_alias=AliasChoices("LANGUAGE_CANDIDATES", "language_candidates"))  # empty = all 107

    # Inference / runtime
    quantize_int8: bool = Field(default=False, validation_alias=AliasChoices("QUANTIZE_INT8", "quantize_int8"))
    # Age/gender backend: ONNX Runtime int8 (model.int8.onnx) with the PyTorch
    # path as fallback when the file is missing (ADR-0007 last mitigation).
    age_gender_runtime: Literal["onnx", "torch"] = Field(default="onnx", validation_alias=AliasChoices("AGE_GENDER_RUNTIME", "age_gender_runtime"))
    # oneDNN (mkldnn) is slower than the plain kernels for these models on Linux ARM (measured in the container).
    torch_mkldnn: bool = Field(default=True, validation_alias=AliasChoices("TORCH_MKLDNN", "torch_mkldnn"))
    torch_threads_override: int | None = Field(default=None, validation_alias=AliasChoices("TORCH_THREADS", "torch_threads_override"))
    max_concurrency: int = Field(default=2, validation_alias=AliasChoices("MAX_CONCURRENCY", "max_concurrency"))
    queue_timeout_ms: int = Field(default=1000, validation_alias=AliasChoices("QUEUE_TIMEOUT_MS", "queue_timeout_ms"))
    inference_timeout_ms: int = Field(default=1500, validation_alias=AliasChoices("INFERENCE_TIMEOUT_MS", "inference_timeout_ms"))
    enable_accent: bool = Field(default=False, validation_alias=AliasChoices("ENABLE_ACCENT", "enable_accent"))

    # Inference backend (PLAN §12 A-007; gemini goes through the Dialflo LLM
    # gateway and falls back to the local estimators on any gateway problem).
    # The API key comes from the process environment only: no env_file.
    inference_backend: Literal["local", "gemini"] = Field(default="local", validation_alias=AliasChoices("INFERENCE_BACKEND", "inference_backend"))
    gemini_api_key: str = Field(default="", validation_alias=AliasChoices("GEMINI_API_KEY", "gemini_api_key"))
    gemini_base_url: str = Field(default="https://llm-gateway.dialflo.ai", validation_alias=AliasChoices("GOOGLE_GEMINI_BASE_URL", "gemini_base_url"))
    gemini_model: str = Field(default="gemini-4-hydrogen", validation_alias=AliasChoices("GEMINI_MODEL", "gemini_model"))
    gemini_timeout_ms: int = Field(default=15000, validation_alias=AliasChoices("GEMINI_TIMEOUT_MS", "gemini_timeout_ms"))

    # Logging / privacy
    log_level: str = Field(default="INFO", validation_alias=AliasChoices("LOG_LEVEL", "log_level"))
    log_predictions: bool = Field(default=False, validation_alias=AliasChoices("LOG_PREDICTIONS", "log_predictions"))

    # Streaming
    ws_hop_s: float = Field(default=1.0, validation_alias=AliasChoices("WS_HOP_S", "ws_hop_s"))
    ws_buffer_s: float = Field(default=15.0, validation_alias=AliasChoices("WS_BUFFER_S", "ws_buffer_s"))
    ws_max_session_s: float = Field(default=120.0, validation_alias=AliasChoices("WS_MAX_SESSION_S", "ws_max_session_s"))
    ws_idle_timeout_s: float = Field(default=10.0, validation_alias=AliasChoices("WS_IDLE_TIMEOUT_S", "ws_idle_timeout_s"))
    ws_ema_alpha: float = Field(default=0.5, validation_alias=AliasChoices("WS_EMA_ALPHA", "ws_ema_alpha"))

    # Metrics / portal
    portal_enabled: bool = Field(default=True, validation_alias=AliasChoices("PORTAL_ENABLED", "portal_enabled"))
    stats_window: int = Field(default=1000, validation_alias=AliasChoices("STATS_WINDOW", "stats_window"))
    stats_label_counts: bool = Field(default=False, validation_alias=AliasChoices("STATS_LABEL_COUNTS", "stats_label_counts"))
    reports_dir: str = Field(default="reports", validation_alias=AliasChoices("REPORTS_DIR", "reports_dir"))

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * (2**20)

    @property
    def torch_threads(self) -> int:
        if self.torch_threads_override is not None:
            return max(1, int(self.torch_threads_override))
        cpu = os.cpu_count() or 1
        denom = max(1, int(self.max_concurrency))
        return max(1, cpu // denom)


@functools.lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
