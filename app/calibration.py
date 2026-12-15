"""Confidence calibration and abstention decision policy.

See docs/LLD.md §8 and docs/adr/0006-confidence-calibration.md.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, overload

import numpy as np

from app.config import Settings
from app.models import (
    AgeBracketAttribute,
    AudioQuality,
    GenderAttribute,
    LanguageAttribute,
)
from app.types import AgeGenderRaw, AttributeProbs, LanguageRaw, QualityReport

log = logging.getLogger(__name__)

GENDER_LABELS: tuple[str, ...] = ("female", "male", "child")
AGE_BRACKETS: tuple[tuple[str, float, float], ...] = (
    ("18-30", 18.0, 31.0),
    ("31-45", 31.0, 46.0),
    ("46-60", 46.0, 61.0),
    ("60+", 61.0, 100.0),
)
AGE_LABELS: tuple[str, ...] = ("18-30", "31-45", "46-60", "60+", "child")


@dataclass(frozen=True, slots=True)
class Calibration:
    gender_temperature: float = 1.0
    language_temperature: float = 1.0
    age_sigma_years: float = 10.0


def load_calibration(path: str | Path, *, default_sigma: float = 10.0) -> Calibration:
    """Load calibration parameters from JSON; warn and return defaults on any error."""
    p = Path(path)
    default = Calibration(age_sigma_years=default_sigma)
    if not p.is_file():
        log.warning("calibration.missing", extra={"path": str(p)})
        return default

    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("version") != 1:
            raise ValueError("invalid calibration schema or version")
        gender_t = float(data["gender"]["temperature"])
        lang_t = float(data["language"]["temperature"])
        age_sigma = float(data["age"]["sigma_years"])
        for val in (gender_t, lang_t, age_sigma):
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError("calibration parameter must be finite and positive")
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        log.warning("calibration.invalid", extra={"path": str(p), "error": str(exc)})
        return default

    return Calibration(
        gender_temperature=gender_t,
        language_temperature=lang_t,
        age_sigma_years=age_sigma,
    )


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _tempered_softmax_from_logits(logits: np.ndarray, temperature: float) -> np.ndarray:
    t = max(float(temperature), 1e-6)
    arr = np.asarray(logits, dtype=np.float64)
    scaled = arr / t
    scaled = scaled - np.max(scaled)
    exp_v = np.exp(scaled)
    total = float(np.sum(exp_v))
    if total <= 0.0 or not math.isfinite(total):
        return np.full(arr.shape, 1.0 / len(arr), dtype=np.float64)
    return exp_v / total


def _tempered_softmax_from_probs(probs: np.ndarray, temperature: float) -> np.ndarray:
    log_p = np.log(np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0))
    return _tempered_softmax_from_logits(log_p, temperature)


def gender_to_probs(
    raw: AgeGenderRaw,
    cal: Calibration,
    settings: Settings | None = None,
) -> AttributeProbs:
    """Convert raw age/gender outputs into calibrated 3-way gender probabilities."""
    p = np.array([raw.p_female, raw.p_male, raw.p_child], dtype=np.float64)
    probs = _tempered_softmax_from_probs(p, cal.gender_temperature)
    return AttributeProbs(
        labels=GENDER_LABELS,
        probs=probs,
        abstain_labels=frozenset({"child"}),
    )


def age_to_probs(
    raw: AgeGenderRaw,
    cal: Calibration,
    settings: Settings | None = None,
) -> AttributeProbs:
    """Convert regressed age and child probability into a 5-entry bracket vector."""
    sigma = max(float(cal.age_sigma_years), 1e-3)
    mu = float(raw.age_years)

    z_norm = _norm_cdf((100.0 - mu) / sigma) - _norm_cdf((18.0 - mu) / sigma)
    if z_norm <= 1e-12:
        bracket_masses = [1.0, 0.0, 0.0, 0.0] if mu <= 18.0 else [0.0, 0.0, 0.0, 1.0]
    else:
        bracket_masses = [
            max(0.0, (_norm_cdf((hi - mu) / sigma) - _norm_cdf((lo - mu) / sigma)) / z_norm)
            for _, lo, hi in AGE_BRACKETS
        ]

    p_child = float(np.clip(raw.p_child, 0.0, 1.0))
    adult_scale = 1.0 - p_child
    probs = np.array([m * adult_scale for m in bracket_masses] + [p_child], dtype=np.float64)
    total = float(np.sum(probs))
    if total > 0.0:
        probs = probs / total

    return AttributeProbs(
        labels=AGE_LABELS,
        probs=probs,
        abstain_labels=frozenset({"child"}),
    )


def language_to_probs(
    raw: LanguageRaw,
    cal: Calibration,
    settings: Settings | None = None,
) -> AttributeProbs:
    """Apply temperature scaling to VoxLingua107 log-posteriors, then the optional
    LANGUAGE_CANDIDATES deployment prior (LLD §8.4): keep only the listed codes
    and renormalise. Unknown codes are ignored; if none match, all 107 are kept."""
    labels: tuple[str, ...] = raw.codes
    probs = _tempered_softmax_from_logits(raw.log_probs, cal.language_temperature)
    wanted = _language_candidates(settings)
    if wanted:
        idx = [i for i, code in enumerate(labels) if code in wanted]
        total = float(probs[idx].sum()) if idx else 0.0
        if idx and total > 0.0:
            labels = tuple(labels[i] for i in idx)
            probs = probs[idx] / total
    return AttributeProbs(
        labels=labels,
        probs=probs,
        abstain_labels=frozenset(),
    )


def _language_candidates(settings: Settings | None) -> frozenset[str]:
    raw = (settings.language_candidates if settings is not None else "") or ""
    return frozenset(c.strip().lower() for c in raw.split(",") if c.strip())


def to_probs(
    raw: AgeGenderRaw | LanguageRaw,
    cal: Calibration,
    settings: Settings | None = None,
    *,
    attr: Literal["gender", "age", "age_bracket", "language"] | None = None,
) -> AttributeProbs:
    """Dispatch raw estimator output to calibrated AttributeProbs."""
    if isinstance(raw, LanguageRaw):
        return language_to_probs(raw, cal, settings)
    if isinstance(raw, AgeGenderRaw):
        if attr == "gender":
            return gender_to_probs(raw, cal, settings)
        if attr in ("age", "age_bracket"):
            return age_to_probs(raw, cal, settings)
        raise ValueError("attr ('gender' or 'age_bracket') is required for AgeGenderRaw")
    raise TypeError(f"unsupported raw type: {type(raw).__name__}")


def _attr_class_for_labels(
    labels: tuple[str, ...],
) -> type[GenderAttribute] | type[AgeBracketAttribute] | type[LanguageAttribute]:
    if labels == GENDER_LABELS:
        return GenderAttribute
    if labels == AGE_LABELS:
        return AgeBracketAttribute
    return LanguageAttribute


@overload
def decide(
    probs: AttributeProbs,
    quality_label: AudioQuality | QualityReport,
    min_conf: float,
    settings: Settings | None = None,
) -> GenderAttribute | AgeBracketAttribute | LanguageAttribute: ...


def decide(
    probs: AttributeProbs,
    quality_label: AudioQuality | QualityReport,
    min_conf: float,
    settings: Settings | None = None,
) -> GenderAttribute | AgeBracketAttribute | LanguageAttribute:
    """Apply quality gate, child abstention, degraded penalty and confidence threshold."""
    attr_cls = _attr_class_for_labels(probs.labels)
    q_label = quality_label.label if isinstance(quality_label, QualityReport) else quality_label

    if q_label == "insufficient" or len(probs.probs) == 0:
        return attr_cls(prediction="unknown", confidence=0.0)

    child_threshold = settings.child_threshold if settings is not None else 0.50
    if "child" in probs.abstain_labels and "child" in probs.labels:
        child_idx = probs.labels.index("child")
        if float(probs.probs[child_idx]) >= child_threshold:
            return attr_cls(prediction="unknown", confidence=0.0)

    k = int(np.argmax(probs.probs))
    label = probs.labels[k]
    if label in probs.abstain_labels:
        return attr_cls(prediction="unknown", confidence=0.0)

    conf = min(float(probs.probs[k]), probs.max_conf)
    if q_label == "degraded":
        degraded_factor = settings.degraded_conf_factor if settings is not None else 0.8
        conf *= degraded_factor

    if conf < min_conf:
        return attr_cls(prediction="unknown", confidence=0.0)

    conf_rounded = min(1.0, max(0.0, round(conf, 2)))
    return attr_cls(prediction=label, confidence=conf_rounded)  # type: ignore[arg-type]
