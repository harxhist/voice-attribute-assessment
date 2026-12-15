"""Predictor orchestration: loads models, runs estimators in parallel under a deadline.

See docs/LLD.md §9.1.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from dataclasses import dataclass
from time import monotonic, perf_counter
from typing import Any

import numpy as np

from app.calibration import (
    Calibration,
    age_to_probs,
    decide,
    gender_to_probs,
    language_to_probs,
    load_calibration,
)
from app.config import Settings, get_settings
from app.estimators.base import Estimator
from app.estimators.gemini import GeminiError, GeminiEstimator
from app.models import AgeBracketAttribute, GenderAttribute, LanguageAttribute
from app.timing import StageTimer
from app.types import (
    AgeGenderRaw,
    AnalysisResult,
    AttributeProbs,
    DecodeError,
    LanguageRaw,
    QualityReport,
    Waveform,
)

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Details:
    """Calibrated probability vectors and raw continuous outputs for eval/streaming."""

    gender: AttributeProbs | None = None
    age_bracket: AttributeProbs | None = None
    language: AttributeProbs | None = None
    age_years: float | None = None


def _decode_error_quality() -> QualityReport:
    return QualityReport(
        label="insufficient",
        reasons=("decode_error",),
        duration_s=0.0,
        voiced_s=0.0,
        snr_db=None,
        level_dbfs=-120.0,
        clip_ratio=0.0,
        bandwidth_hz=None,
        speech=np.empty(0, dtype=np.float32),
    )


def _timed_estimate(est: Estimator, speech: np.ndarray, sr: int) -> tuple[object, int]:
    t0 = perf_counter()
    raw = est.estimate(speech, sr)
    return raw, int((perf_counter() - t0) * 1000)


class Predictor:
    """Owns the VAD, attribute estimators, calibration and worker thread pool."""

    def __init__(
        self,
        settings: Settings | None = None,
        calibration: Calibration | None = None,
        *,
        estimators: Sequence[Estimator] | None = None,
        vad: Any = None,
        gemini: GeminiEstimator | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        if calibration is None:
            self._calibration = load_calibration(
                self._settings.calibration_path,
                default_sigma=self._settings.age_sigma_years,
            )
        else:
            self._calibration = calibration

        if estimators is None:
            from app.estimators.age_gender import AgeGenderEstimator
            from app.estimators.language import LanguageEstimator

            self._estimators: tuple[Estimator, ...] = (
                AgeGenderEstimator(),
                LanguageEstimator(),
            )
        else:
            self._estimators = tuple(estimators)

        self._vad = vad
        self._injected_gemini = gemini
        self._gemini: GeminiEstimator | None = None
        # The backend actually in effect: corrected to "local" in load() when
        # gemini is requested but cannot be activated (e.g. missing key).
        self.backend: str = self._settings.inference_backend
        self.gemini_fallbacks: int = 0
        self._ready = False
        self.load_ms: dict[str, int] = {}
        self.estimator_errors: int = 0
        self.estimator_timeouts: int = 0
        self._counter_lock = threading.Lock()
        self._pool = ThreadPoolExecutor(
            max_workers=2 * max(1, self._settings.max_concurrency)
        )

    @property
    def ready(self) -> bool:
        return self._ready

    def load(self) -> None:
        """Load VAD and estimators, warm them up, and mark predictor ready."""
        self._ready = False
        self.load_ms = {}
        self.backend = self._settings.inference_backend
        self._gemini = None
        try:
            import torch

            torch.backends.mkldnn.enabled = bool(self._settings.torch_mkldnn)

            torch.set_num_threads(self._settings.torch_threads)

            if self._vad is None:
                from app.quality import SileroVAD

                self._vad = SileroVAD()

            t0 = perf_counter()
            if hasattr(self._vad, "load"):
                self._vad.load()
            self.load_ms["vad"] = int((perf_counter() - t0) * 1000)

            for est in self._estimators:
                t0 = perf_counter()
                est.load(self._settings.model_dir, self._settings)
                est.warmup()
                self.load_ms[est.name] = int((perf_counter() - t0) * 1000)

            # The local estimators stay loaded in gemini mode: they are the
            # fallback for every gateway problem (PLAN §12 A-007).
            if self._settings.inference_backend == "gemini":
                gem = self._injected_gemini or GeminiEstimator()
                t0 = perf_counter()
                try:
                    gem.load(self._settings.model_dir, self._settings)
                    gem.warmup()
                except GeminiError as exc:
                    self.backend = "local"
                    log.warning(
                        "gemini.load_failed",
                        extra={"estimator": "gemini", "error_type": type(exc).__name__},
                    )
                else:
                    self.load_ms["gemini"] = int((perf_counter() - t0) * 1000)
                    self._gemini = gem
                    self.backend = "gemini"

            self._ready = True
            log.info("startup.models_loaded", extra={"load_ms": dict(self.load_ms)})
        except Exception:
            self._ready = False
            log.critical("startup.load_failed", exc_info=True)

    def analyze(self, raw: bytes) -> AnalysisResult:
        """Decode raw audio bytes, run quality gate and parallel estimators."""
        result, _ = self.analyze_detailed(raw)
        return result

    def analyze_wave(self, w: Waveform) -> AnalysisResult:
        """Run preprocessing, quality gate and parallel estimators on a Waveform."""
        result, _ = self.analyze_wave_detailed(w)
        return result

    def analyze_detailed(self, raw: bytes) -> tuple[AnalysisResult, Details]:
        """Like analyze(), also returning calibrated probabilities and continuous age."""
        timer = StageTimer()
        try:
            from app.audio import decode

            with timer("decode"):
                w = decode(
                    raw,
                    target_sr=self._settings.target_sr,
                    max_seconds=self._settings.max_audio_seconds,
                )
        except DecodeError:
            return AnalysisResult.all_unknown(_decode_error_quality(), timer), Details()

        return self._analyze_wave_with_timer(w, timer)

    def analyze_wave_detailed(self, w: Waveform) -> tuple[AnalysisResult, Details]:
        """Like analyze_wave(), also returning calibrated probabilities and continuous age."""
        return self._analyze_wave_with_timer(w, StageTimer())

    def _analyze_wave_with_timer(
        self, w: Waveform, timer: StageTimer
    ) -> tuple[AnalysisResult, Details]:
        from app.audio import preprocess
        from app.quality import assess_quality

        with timer("preprocess"):
            x = preprocess(w)
        with timer("quality"):
            q = assess_quality(w, x, self._vad, self._settings)

        if q.label == "insufficient":
            return AnalysisResult.all_unknown(q, timer), Details()

        if self._gemini is not None:
            gemini_out = self._try_gemini(q, timer)
            if gemini_out is not None:
                return gemini_out
            # The gateway failed or timed out: run the local path below.

        return self._run_local(q, timer)

    def _try_gemini(
        self, q: QualityReport, timer: StageTimer
    ) -> tuple[AnalysisResult, Details] | None:
        """Try the Gemini backend; None means the local path must run instead."""
        assert self._gemini is not None
        fut = self._pool.submit(self._gemini.estimate, q.speech, self._settings.target_sr)
        try:
            with timer("gemini"):
                probs = fut.result(timeout=self._settings.gemini_timeout_ms / 1000.0)
        except FuturesTimeout:
            self._record_fallback("timeout")
            return None
        except Exception as exc:
            self._record_fallback(type(exc).__name__)
            return None

        # Same decide() policy as the local path: degraded cap and thresholds.
        with timer("policy"):
            gender_attr = decide(
                probs["gender"], q.label, self._settings.gender_min_conf, self._settings
            )
            age_attr = decide(
                probs["age_bracket"], q.label, self._settings.age_min_conf, self._settings
            )
            lang_attr = decide(
                probs["language"], q.label, self._settings.language_min_conf, self._settings
            )

        assert isinstance(gender_attr, GenderAttribute)
        assert isinstance(age_attr, AgeBracketAttribute)
        assert isinstance(lang_attr, LanguageAttribute)

        result = AnalysisResult(
            gender=gender_attr,
            age_bracket=age_attr,
            language=lang_attr,
            quality=q,
            timings_ms=timer.as_dict(),
        )
        details = Details(
            gender=probs["gender"],
            age_bracket=probs["age_bracket"],
            language=probs["language"],
        )
        return result, details

    def _record_fallback(self, error_type: str) -> None:
        with self._counter_lock:
            self.gemini_fallbacks += 1
        log.warning(
            "gemini.fallback", extra={"estimator": "gemini", "error_type": error_type}
        )

    def _run_local(
        self, q: QualityReport, timer: StageTimer
    ) -> tuple[AnalysisResult, Details]:
        """Run the local estimators under the inference deadline and decide."""
        raws: dict[str, object] = {}
        t_submit = perf_counter()
        futures = {
            est.name: self._pool.submit(_timed_estimate, est, q.speech, self._settings.target_sr)
            for est in self._estimators
        }
        deadline = monotonic() + self._settings.inference_timeout_ms / 1000.0

        for name, fut in futures.items():
            remaining = max(0.0, deadline - monotonic())
            try:
                raw, elapsed_ms = fut.result(timeout=remaining)
                timer.record(name, elapsed_ms)
                raws[name] = raw
            except FuturesTimeout:
                timer.record(name, int((perf_counter() - t_submit) * 1000))
                with self._counter_lock:
                    self.estimator_timeouts += 1
                log.warning("estimator.timeout", extra={"estimator": name})
            except Exception:
                timer.record(name, int((perf_counter() - t_submit) * 1000))
                with self._counter_lock:
                    self.estimator_errors += 1
                log.exception("estimator.error", extra={"estimator": name})

        with timer("policy"):
            ag_raw = raws.get("age_gender")
            if isinstance(ag_raw, AgeGenderRaw):
                gender_probs = gender_to_probs(ag_raw, self._calibration, self._settings)
                age_probs = age_to_probs(ag_raw, self._calibration, self._settings)
                gender_attr = decide(
                    gender_probs, q.label, self._settings.gender_min_conf, self._settings
                )
                age_attr = decide(
                    age_probs, q.label, self._settings.age_min_conf, self._settings
                )
                age_years: float | None = ag_raw.age_years
            else:
                gender_probs = None
                age_probs = None
                gender_attr = GenderAttribute()
                age_attr = AgeBracketAttribute()
                age_years = None

            lang_raw = raws.get("language")
            if isinstance(lang_raw, LanguageRaw):
                lang_probs = language_to_probs(lang_raw, self._calibration, self._settings)
                lang_attr = decide(
                    lang_probs, q.label, self._settings.language_min_conf, self._settings
                )
            else:
                lang_probs = None
                lang_attr = LanguageAttribute()

        assert isinstance(gender_attr, GenderAttribute)
        assert isinstance(age_attr, AgeBracketAttribute)
        assert isinstance(lang_attr, LanguageAttribute)

        result = AnalysisResult(
            gender=gender_attr,
            age_bracket=age_attr,
            language=lang_attr,
            quality=q,
            timings_ms=timer.as_dict(),
        )
        details = Details(
            gender=gender_probs,
            age_bracket=age_probs,
            language=lang_probs,
            age_years=age_years,
        )
        return result, details

    def close(self) -> None:
        """Shut down the estimator worker pool without blocking on hung tasks."""
        self._pool.shutdown(wait=False, cancel_futures=True)
        if self._gemini is not None:
            self._gemini.close()
