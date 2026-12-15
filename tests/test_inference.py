"""Unit and real-model tests for Predictor orchestration.

Covers TC-I1..TC-I6 in docs/TEST_PLAN.md.
"""

from __future__ import annotations

import logging
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

from app.calibration import Calibration
from app.config import Settings
from app.inference import Details, Predictor
from app.models import AgeBracketAttribute, GenderAttribute, LanguageAttribute
from app.types import AgeGenderRaw, DecodeError, LanguageRaw, QualityReport, Waveform


class _FakeEstimator:
    def __init__(
        self,
        name: str,
        result: object = None,
        *,
        delay_s: float = 0.0,
        exc: Exception | None = None,
        load_exc: Exception | None = None,
    ) -> None:
        self.name = name
        self._result = result
        self._delay_s = delay_s
        self._exc = exc
        self._load_exc = load_exc
        self.calls = 0
        self.warmed = False

    def load(self, model_dir: Path, settings: Settings) -> None:
        if self._load_exc is not None:
            raise self._load_exc

    def warmup(self) -> None:
        self.warmed = True

    def estimate(self, speech: np.ndarray, sr: int) -> object:
        self.calls += 1
        if self._delay_s > 0:
            time.sleep(self._delay_s)
        if self._exc is not None:
            raise self._exc
        return self._result


class _FakeVAD:
    def __init__(self, load_exc: Exception | None = None) -> None:
        self._load_exc = load_exc
        self.loaded = False

    def load(self) -> None:
        if self._load_exc is not None:
            raise self._load_exc
        self.loaded = True

    def __call__(self, x: np.ndarray, sr: int) -> list[tuple[int, int]]:
        return [(0, len(x))]


def _make_quality(label: str = "good", n_samples: int = 16000) -> QualityReport:
    return QualityReport(
        label=label,  # type: ignore[arg-type]
        reasons=() if label == "good" else ("no_speech",),
        duration_s=n_samples / 16000.0,
        voiced_s=n_samples / 16000.0 if label != "insufficient" else 0.0,
        snr_db=20.0 if label != "insufficient" else None,
        level_dbfs=-18.0,
        clip_ratio=0.0,
        bandwidth_hz=8000.0,
        speech=np.ones(n_samples, dtype=np.float32) * 0.1,
    )


def _patch_audio_and_quality(
    monkeypatch: pytest.MonkeyPatch,
    *,
    quality_label: str = "good",
    decode_exc: Exception | None = None,
) -> None:
    audio_mod = types.ModuleType("app.audio")
    quality_mod = types.ModuleType("app.quality")

    def fake_decode(raw: bytes, *, target_sr: int, max_seconds: float) -> Waveform:
        if decode_exc is not None:
            raise decode_exc
        samples = np.zeros(target_sr * 2, dtype=np.float32)
        return Waveform(samples=samples, sr=target_sr, source_sr=target_sr, duration_s=2.0)

    def fake_preprocess(w: Waveform) -> np.ndarray:
        return w.samples

    def fake_assess_quality(w: Waveform, x: np.ndarray, vad: object, settings: Settings) -> QualityReport:
        return _make_quality(quality_label, len(x))

    audio_mod.decode = fake_decode  # type: ignore[attr-defined]
    audio_mod.preprocess = fake_preprocess  # type: ignore[attr-defined]
    quality_mod.SileroVAD = _FakeVAD  # type: ignore[attr-defined]
    quality_mod.assess_quality = fake_assess_quality  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "app.audio", audio_mod)
    monkeypatch.setitem(sys.modules, "app.quality", quality_mod)


def _default_ag_raw() -> AgeGenderRaw:
    return AgeGenderRaw(p_female=0.92, p_male=0.07, p_child=0.01, age_years=38.0)


def _default_lang_raw() -> LanguageRaw:
    codes = ("en", "hi", "es")
    log_probs = np.log(np.array([0.85, 0.10, 0.05], dtype=np.float64))
    return LanguageRaw(codes=codes, log_probs=log_probs)


def test_tc_i1_all_estimators_succeed(monkeypatch: pytest.MonkeyPatch) -> None:
    """TC-I1: all estimators succeed and populate AnalysisResult + Details + timings."""
    _patch_audio_and_quality(monkeypatch, quality_label="good")
    ag = _FakeEstimator("age_gender", _default_ag_raw())
    lang = _FakeEstimator("language", _default_lang_raw())
    vad = _FakeVAD()

    pred = Predictor(Settings(), Calibration(), estimators=[ag, lang], vad=vad)
    pred.load()
    assert pred.ready is True
    assert set(pred.load_ms) == {"vad", "age_gender", "language"}
    assert ag.warmed and lang.warmed and vad.loaded

    try:
        result, details = pred.analyze_detailed(b"fake-audio")
    finally:
        pred.close()

    assert result.gender == GenderAttribute(prediction="female", confidence=0.92)
    assert result.age_bracket == AgeBracketAttribute(prediction="31-45", confidence=0.55)
    assert result.language == LanguageAttribute(prediction="en", confidence=0.85)
    assert result.quality is not None and result.quality.label == "good"
    assert set(["decode", "preprocess", "quality", "age_gender", "language", "policy"]) <= result.timings_ms.keys()

    assert isinstance(details, Details)
    assert details.gender is not None
    assert details.age_bracket is not None
    assert details.language is not None
    assert details.age_years == pytest.approx(38.0)


def test_tc_i2_estimator_error_isolates_failure(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """TC-I2: age_gender error leaves gender & age unknown, language intact, logs estimator.error."""
    _patch_audio_and_quality(monkeypatch, quality_label="good")
    ag = _FakeEstimator("age_gender", exc=RuntimeError("boom"))
    lang = _FakeEstimator("language", _default_lang_raw())

    pred = Predictor(Settings(), Calibration(), estimators=[ag, lang], vad=_FakeVAD())
    pred.load()

    with caplog.at_level(logging.ERROR):
        try:
            result, details = pred.analyze_detailed(b"fake-audio")
        finally:
            pred.close()

    assert result.gender == GenderAttribute(prediction="unknown", confidence=0.0)
    assert result.age_bracket == AgeBracketAttribute(prediction="unknown", confidence=0.0)
    assert result.language == LanguageAttribute(prediction="en", confidence=0.85)
    assert details.gender is None
    assert details.age_bracket is None
    assert details.age_years is None
    assert details.language is not None
    assert pred.estimator_errors == 1
    assert pred.estimator_timeouts == 0
    assert any("estimator.error" in r.message for r in caplog.records)


def test_tc_i3_estimator_timeout_respects_deadline(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """TC-I3: language sleeping past INFERENCE_TIMEOUT_MS -> language unknown near deadline."""
    _patch_audio_and_quality(monkeypatch, quality_label="good")
    settings = Settings(inference_timeout_ms=100)
    ag = _FakeEstimator("age_gender", _default_ag_raw())
    lang = _FakeEstimator("language", _default_lang_raw(), delay_s=0.6)

    pred = Predictor(settings, Calibration(), estimators=[ag, lang], vad=_FakeVAD())
    pred.load()

    t0 = time.monotonic()
    with caplog.at_level(logging.WARNING):
        try:
            result, details = pred.analyze_detailed(b"fake-audio")
        finally:
            pred.close()
    elapsed = time.monotonic() - t0

    assert result.gender.prediction == "female"
    assert result.age_bracket.prediction == "31-45"
    assert result.language == LanguageAttribute(prediction="unknown", confidence=0.0)
    assert details.language is None
    assert elapsed < 0.35
    assert pred.estimator_timeouts == 1
    assert any("estimator.timeout" in r.message for r in caplog.records)


def test_tc_i4_insufficient_quality_never_calls_estimators(monkeypatch: pytest.MonkeyPatch) -> None:
    """TC-I4: insufficient quality returns all unknown without calling any estimator."""
    _patch_audio_and_quality(monkeypatch, quality_label="insufficient")
    ag = _FakeEstimator("age_gender", _default_ag_raw())
    lang = _FakeEstimator("language", _default_lang_raw())

    pred = Predictor(Settings(), Calibration(), estimators=[ag, lang], vad=_FakeVAD())
    pred.load()
    try:
        result = pred.analyze(b"fake-audio")
    finally:
        pred.close()

    assert ag.calls == 0
    assert lang.calls == 0
    assert result.gender == GenderAttribute(prediction="unknown", confidence=0.0)
    assert result.age_bracket == AgeBracketAttribute(prediction="unknown", confidence=0.0)
    assert result.language == LanguageAttribute(prediction="unknown", confidence=0.0)
    assert result.quality is not None and result.quality.label == "insufficient"


def test_decode_error_returns_all_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    """DecodeError returns insufficient with reason decode_error and never calls estimators."""
    _patch_audio_and_quality(monkeypatch, decode_exc=DecodeError("corrupt"))
    ag = _FakeEstimator("age_gender", _default_ag_raw())
    lang = _FakeEstimator("language", _default_lang_raw())

    pred = Predictor(Settings(), Calibration(), estimators=[ag, lang], vad=_FakeVAD())
    pred.load()
    try:
        result = pred.analyze(b"bad-bytes")
    finally:
        pred.close()

    assert ag.calls == 0
    assert lang.calls == 0
    assert result.quality is not None
    assert result.quality.label == "insufficient"
    assert "decode_error" in result.quality.reasons
    assert result.gender == GenderAttribute()
    assert result.age_bracket == AgeBracketAttribute()
    assert result.language == LanguageAttribute()


def test_tc_i5_load_failure_keeps_ready_false(caplog: pytest.LogCaptureFixture) -> None:
    """TC-I5: load() failure logs CRITICAL and leaves ready == False."""
    ag = _FakeEstimator("age_gender", load_exc=RuntimeError("weights missing"))
    lang = _FakeEstimator("language", _default_lang_raw())

    pred = Predictor(Settings(), Calibration(), estimators=[ag, lang], vad=_FakeVAD())
    with caplog.at_level(logging.CRITICAL):
        pred.load()
    pred.close()

    assert pred.ready is False
    assert any(r.levelno == logging.CRITICAL and "startup.load_failed" in r.message for r in caplog.records)


@pytest.mark.models
def test_real_predictor_on_sample_clips() -> None:
    """TC-I6: real Predictor on samples/en_us_female.wav, en_gb_male.wav, hi_in_female.wav."""
    try:
        from app import audio as audio_mod
        from app import quality as quality_mod
    except ImportError:
        pytest.skip("app.audio / app.quality not implemented yet")

    if not all(
        hasattr(mod, attr)
        for mod, attr in (
            (audio_mod, "decode"),
            (audio_mod, "preprocess"),
            (quality_mod, "SileroVAD"),
            (quality_mod, "assess_quality"),
        )
    ):
        pytest.skip("app.audio.decode/preprocess or app.quality not implemented yet")

    settings = Settings()
    if not (settings.model_dir / "age_gender").exists() or not (settings.model_dir / "voxlingua107").exists():
        pytest.skip("Model weights not present in MODEL_DIR")

    pred = Predictor(settings)
    pred.load()
    assert pred.ready is True

    try:
        clips = [
            ("samples/en_us_female.wav", {"gender": "female", "language": "en"}),
            ("samples/en_gb_male.wav", {"gender": "male"}),
            ("samples/hi_in_female.wav", {"language": "hi"}),
        ]
        for path_str, expected in clips:
            raw = Path(path_str).read_bytes()
            res = pred.analyze(raw)
            print(f"{path_str}: {res}")
            assert res.quality is not None and res.quality.label in {"good", "degraded"}
            if "gender" in expected:
                assert res.gender.prediction == expected["gender"]
            if "language" in expected:
                assert res.language.prediction == expected["language"]
    finally:
        pred.close()
