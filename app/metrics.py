"""Metrics types for the service.

This module currently defines only the frozen RequestRecord dataclass (LLD §15.1).
The MetricsRegistry comes in a later ticket.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping


@dataclass(frozen=True, slots=True)
class RequestRecord:
    # Numbers and enums only: no audio, labels, or IDs.
    ts: float
    channel: Literal["rest", "ws"]
    status: int
    audio_ms: int
    processing_ms: int
    queue_wait_ms: int
    stages_ms: Mapping[str, int]  # decode, preprocess, quality, age_gender, language, policy
    quality: Literal["good", "degraded", "insufficient"]
    reasons: tuple[str, ...]
    snr_db: float | None
    voiced_s: float
    attrs: Mapping[str, tuple[bool, float]]  # attr -> (is_unknown, confidence)
    labels: Mapping[str, str] | None = None  # only when STATS_LABEL_COUNTS=true
