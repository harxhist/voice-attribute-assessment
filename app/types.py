"""Internal types used across the pipeline.

These are frozen dataclasses with no I/O, so they are cheap to build in tests.
See docs/LLD.md §2.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from app.models import AgeBracketAttribute, GenderAttribute, LanguageAttribute


class DecodeError(Exception):
    """Raised when audio bytes cannot be decoded into a usable waveform."""

    def __init__(self, code: str, message: str | None = None) -> None:
        self.code = code
        super().__init__(message or code)


@dataclass(frozen=True, slots=True)
class Waveform:
    samples: np.ndarray  # float32, mono, range [-1, 1], unnormalised (as decoded)
    sr: int  # always settings.target_sr (16_000)
    source_sr: int  # sample rate of the original stream (8_000 for telephony)
    duration_s: float


@dataclass(frozen=True, slots=True)
class QualityReport:
    label: Literal["good", "degraded", "insufficient"]
    reasons: tuple[str, ...]  # reason codes, see LLD §6.3
    duration_s: float
    voiced_s: float
    snr_db: float | None
    level_dbfs: float
    clip_ratio: float
    bandwidth_hz: float | None
    speech: np.ndarray  # voiced-only window fed to models (<= ANALYSIS_WINDOW_S)


@dataclass(frozen=True, slots=True)
class AgeGenderRaw:
    p_female: float
    p_male: float
    p_child: float  # 3-way softmax
    age_years: float  # 0..100


@dataclass(frozen=True, slots=True)
class LanguageRaw:
    codes: tuple[str, ...]  # ISO codes aligned with log_probs
    log_probs: np.ndarray  # shape (107,)


@dataclass(frozen=True, slots=True)
class AttributeProbs:
    labels: tuple[str, ...]  # e.g. ("female", "male", "child")
    probs: np.ndarray  # sums to 1
    abstain_labels: frozenset[str] = field(default_factory=frozenset)  # labels that map to "unknown"
    max_conf: float = 1.0  # cap for heuristic sources (pitch: 0.75)


@dataclass(frozen=True, slots=True)
class AnalysisResult:
    gender: GenderAttribute
    age_bracket: AgeBracketAttribute
    language: LanguageAttribute
    quality: QualityReport | None
    timings_ms: dict[str, int]

    @classmethod
    def all_unknown(cls, quality: QualityReport | None, timings_ms: dict[str, int] | object) -> "AnalysisResult":
        if hasattr(timings_ms, "as_dict"):
            timings_ms = timings_ms.as_dict()  # type: ignore[assignment]
        return cls(
            gender=GenderAttribute(),
            age_bracket=AgeBracketAttribute(),
            language=LanguageAttribute(),
            quality=quality,
            timings_ms=dict(timings_ms),  # type: ignore[arg-type]
        )
