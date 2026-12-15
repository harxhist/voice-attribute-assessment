"""Tests for the optional Gemini inference backend (PLAN §12 A-007, LLD §7.5).

TC-G1..TC-G6 run fully offline through httpx.MockTransport and monkeypatched
audio/quality modules. The last test is marked ``gateway``: it needs
GEMINI_API_KEY and network access and skips otherwise.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import sys
import time
import types
import wave
from pathlib import Path
from typing import Callable

import httpx
import numpy as np
import pytest

from app.calibration import AGE_LABELS, GENDER_LABELS, Calibration, decide
from app.config import Settings
from app.estimators.gemini import GeminiError, GeminiEstimator
from app.inference import Predictor
from app.models import AgeBracketAttribute, GenderAttribute, LanguageAttribute
from app.types import AgeGenderRaw, LanguageRaw, QualityReport, Waveform

VALID_REPLY = json.dumps(
    {
        "gender": {"prediction": "female", "confidence": 0.93},
        "age_bracket": {"prediction": "31-45", "confidence": 0.8},
        "language": {"prediction": "en", "confidence": 0.9},
    }
)

SPEECH = np.linspace(-0.5, 0.5, 16000, dtype=np.float32)

Handler = Callable[[httpx.Request], httpx.Response]


# --- Fakes (same shape as tests/test_inference.py) ---------------------------


class _FakeEstimator:
    """Local estimator stand-in: returns a canned result and counts calls."""

    def __init__(
        self, name: str, result: object = None, *, exc: Exception | None = None
    ) -> None:
        self.name = name
        self._result = result
        self._exc = exc
        self.calls = 0

    def load(self, model_dir: Path, settings: Settings) -> None:
        return None

    def warmup(self) -> None:
        return None

    def estimate(self, speech: np.ndarray, sr: int) -> object:
        self.calls += 1
        if self._exc is not None:
            raise self._exc
        return self._result


class _FakeVAD:
    def load(self) -> None:
        return None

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
    monkeypatch: pytest.MonkeyPatch, *, quality_label: str = "good"
) -> None:
    audio_mod = types.ModuleType("app.audio")
    quality_mod = types.ModuleType("app.quality")

    def fake_decode(raw: bytes, *, target_sr: int, max_seconds: float) -> Waveform:
        samples = np.zeros(target_sr * 2, dtype=np.float32)
        return Waveform(samples=samples, sr=target_sr, source_sr=target_sr, duration_s=2.0)

    def fake_preprocess(w: Waveform) -> np.ndarray:
        return w.samples

    def fake_assess_quality(
        w: Waveform, x: np.ndarray, vad: object, settings: Settings
    ) -> QualityReport:
        return _make_quality(quality_label, len(x))

    audio_mod.decode = fake_decode  # type: ignore[attr-defined]
    audio_mod.preprocess = fake_preprocess  # type: ignore[attr-defined]
    quality_mod.SileroVAD = _FakeVAD  # type: ignore[attr-defined]
    quality_mod.assess_quality = fake_assess_quality  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "app.audio", audio_mod)
    monkeypatch.setitem(sys.modules, "app.quality", quality_mod)


def _fake_local_estimators() -> tuple[_FakeEstimator, _FakeEstimator]:
    """FAKE local estimators whose decided results match tests/test_inference.py."""
    ag = _FakeEstimator(
        "age_gender",
        AgeGenderRaw(p_female=0.92, p_male=0.07, p_child=0.01, age_years=38.0),
    )
    lang = _FakeEstimator(
        "language",
        LanguageRaw(
            codes=("en", "hi", "es"),
            log_probs=np.log(np.array([0.85, 0.10, 0.05], dtype=np.float64)),
        ),
    )
    return ag, lang


def _assert_local_result(result: object) -> None:
    """The result the FAKE local estimators produce (TC-I1 expectations)."""
    assert result.gender == GenderAttribute(prediction="female", confidence=0.92)
    assert result.age_bracket == AgeBracketAttribute(prediction="31-45", confidence=0.55)
    assert result.language == LanguageAttribute(prediction="en", confidence=0.85)


def _mock_handler(
    content: str = VALID_REPLY,
    *,
    status: int = 200,
    delay_s: float = 0.0,
    captured: list[httpx.Request] | None = None,
) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        if captured is not None:
            captured.append(request)
        if delay_s > 0.0:
            time.sleep(delay_s)
        return httpx.Response(
            status, json={"choices": [{"message": {"content": content}}]}
        )

    return handler


def _gemini_with(handler: Handler) -> GeminiEstimator:
    est = GeminiEstimator(transport=httpx.MockTransport(handler))
    est.load(Path("models"), Settings(gemini_api_key="test-key"))
    return est


# --- Estimator-level tests (no network, no models) --------------------------


def test_tc_g1_valid_reply_maps_to_attributes() -> None:
    """TC-G1: a valid JSON reply maps to the right attributes and confidences."""
    est = _gemini_with(_mock_handler())
    probs = est.estimate(SPEECH, 16000)

    assert set(probs) == {"gender", "age_bracket", "language"}
    assert probs["gender"].labels == GENDER_LABELS
    assert probs["age_bracket"].labels == AGE_LABELS
    assert probs["language"].labels == ("en", "und")

    assert probs["gender"].probs == pytest.approx([0.93, 0.07, 0.0])
    assert probs["age_bracket"].probs == pytest.approx([1 / 15, 0.8, 1 / 15, 1 / 15, 0.0])
    assert probs["language"].probs == pytest.approx([0.9, 0.1])
    for p in probs.values():
        assert float(np.sum(p.probs)) == pytest.approx(1.0)

    settings = Settings()
    assert decide(probs["gender"], "good", settings.gender_min_conf, settings) == (
        GenderAttribute(prediction="female", confidence=0.93)
    )
    assert decide(probs["age_bracket"], "good", settings.age_min_conf, settings) == (
        AgeBracketAttribute(prediction="31-45", confidence=0.8)
    )
    assert decide(probs["language"], "good", settings.language_min_conf, settings) == (
        LanguageAttribute(prediction="en", confidence=0.9)
    )
    # The shared policy still applies: degraded caps confidence by 0.8.
    assert decide(probs["gender"], "degraded", settings.gender_min_conf, settings) == (
        GenderAttribute(prediction="female", confidence=0.74)
    )


def test_tc_g2_fenced_json_is_parsed() -> None:
    """TC-G2: ```-fenced JSON parses to the same attributes."""
    fenced = "```json\n" + VALID_REPLY + "\n```"
    est = _gemini_with(_mock_handler(fenced))
    probs = est.estimate(SPEECH, 16000)

    settings = Settings()
    assert decide(probs["gender"], "good", settings.gender_min_conf, settings) == (
        GenderAttribute(prediction="female", confidence=0.93)
    )
    assert decide(probs["language"], "good", settings.language_min_conf, settings) == (
        LanguageAttribute(prediction="en", confidence=0.9)
    )


@pytest.mark.parametrize(
    "content",
    [
        "not json at all",
        "```\n{'gender': broken}\n```",
        "[]",
        '"a string"',
        "",
    ],
)
def test_tc_g2_invalid_json_raises(content: str) -> None:
    """TC-G2: unparseable or non-object content raises GeminiError."""
    est = _gemini_with(_mock_handler(content))
    with pytest.raises(GeminiError):
        est.estimate(SPEECH, 16000)


def test_tc_g2_http_and_envelope_errors_raise() -> None:
    """TC-G2: a non-200 status and a response without choices raise GeminiError."""

    def no_choices(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"error": {"message": "quota exceeded"}})

    est = _gemini_with(_mock_handler(status=500))
    with pytest.raises(GeminiError):
        est.estimate(SPEECH, 16000)

    est2 = _gemini_with(no_choices)
    with pytest.raises(GeminiError):
        est2.estimate(SPEECH, 16000)


def test_tc_g2_out_of_enum_labels_become_unknown() -> None:
    """TC-G2: labels outside the contract enums decide to unknown."""
    reply = json.dumps(
        {
            "gender": {"prediction": "nonbinary", "confidence": 0.99},
            "age_bracket": {"prediction": "17", "confidence": 0.99},
            "language": {"prediction": "ENGLISH", "confidence": 0.99},
        }
    )
    est = _gemini_with(_mock_handler(reply))
    probs = est.estimate(SPEECH, 16000)

    settings = Settings()
    for attr, min_conf in (
        ("gender", settings.gender_min_conf),
        ("age_bracket", settings.age_min_conf),
        ("language", settings.language_min_conf),
    ):
        decided = decide(probs[attr], "good", min_conf, settings)
        assert decided.prediction == "unknown"
        assert decided.confidence == 0.0


@pytest.mark.parametrize("code", ["ENGLISH", "und", "e", "english"])
def test_tc_g2_invalid_language_codes_become_unknown(code: str) -> None:
    """TC-G2: language codes outside ^[a-z]{2,3}$ (or 'und') decide to unknown."""
    reply = json.dumps({"language": {"prediction": code, "confidence": 0.99}})
    est = _gemini_with(_mock_handler(reply))
    probs = est.estimate(SPEECH, 16000)

    settings = Settings()
    decided = decide(probs["language"], "good", settings.language_min_conf, settings)
    assert decided.prediction == "unknown"
    assert decided.confidence == 0.0


def test_tc_g2_explicit_unknown_and_missing_keys_become_unknown() -> None:
    """TC-G2: an explicit 'unknown' or a missing attribute decides to unknown."""
    reply = json.dumps(
        {
            "gender": {"prediction": "unknown", "confidence": 0.9},
            "age_bracket": {"prediction": "unknown", "confidence": 0.9},
            "language": {"prediction": "unknown", "confidence": 0.9},
        }
    )
    est = _gemini_with(_mock_handler(reply))
    probs = est.estimate(SPEECH, 16000)
    settings = Settings()
    for attr, min_conf in (
        ("gender", settings.gender_min_conf),
        ("age_bracket", settings.age_min_conf),
        ("language", settings.language_min_conf),
    ):
        assert decide(probs[attr], "good", min_conf, settings).prediction == "unknown"

    partial = json.dumps({"gender": {"prediction": "male", "confidence": 0.9}})
    est2 = _gemini_with(_mock_handler(partial))
    probs2 = est2.estimate(SPEECH, 16000)
    assert decide(probs2["age_bracket"], "good", settings.age_min_conf, settings).prediction == "unknown"
    assert decide(probs2["gender"], "good", settings.gender_min_conf, settings) == (
        GenderAttribute(prediction="male", confidence=0.9)
    )


def test_tc_g2_zero_or_non_numeric_confidence_abstains() -> None:
    """A confidence that carries no signal must not manufacture certainty."""
    reply = json.dumps(
        {
            "gender": {"prediction": "female", "confidence": 0.0},
            "age_bracket": {"prediction": "31-45", "confidence": "high"},
            "language": {"prediction": "en", "confidence": 0.9},
        }
    )
    est = _gemini_with(_mock_handler(reply))
    probs = est.estimate(SPEECH, 16000)

    settings = Settings()
    assert decide(probs["gender"], "good", settings.gender_min_conf, settings).prediction == "unknown"
    assert decide(probs["age_bracket"], "good", settings.age_min_conf, settings).prediction == "unknown"
    assert decide(probs["language"], "good", settings.language_min_conf, settings) == (
        LanguageAttribute(prediction="en", confidence=0.9)
    )


def test_tc_g2_local_thresholds_still_apply() -> None:
    """The local min_conf thresholds gate gemini confidences too."""
    reply = json.dumps(
        {
            "gender": {"prediction": "female", "confidence": 0.55},
            "age_bracket": {"prediction": "31-45", "confidence": 0.9},
            "language": {"prediction": "en", "confidence": 0.9},
        }
    )
    est = _gemini_with(_mock_handler(reply))
    probs = est.estimate(SPEECH, 16000)

    settings = Settings()
    assert decide(probs["gender"], "good", settings.gender_min_conf, settings) == (
        GenderAttribute(prediction="unknown", confidence=0.0)
    )
    assert decide(probs["age_bracket"], "good", settings.age_min_conf, settings) == (
        AgeBracketAttribute(prediction="31-45", confidence=0.9)
    )


def test_tc_g6_request_carries_base64_wav() -> None:
    """TC-G6: the request body carries an input_audio part with a 16 kHz mono WAV."""
    captured: list[httpx.Request] = []
    est = _gemini_with(_mock_handler(captured=captured))
    est.estimate(SPEECH, 16000)

    assert len(captured) == 1
    request = captured[0]
    assert str(request.url) == "https://llm-gateway.dialflo.ai/v1/chat/completions"
    assert request.headers["Authorization"] == "Bearer test-key"

    body = json.loads(request.content)
    assert body["model"] == "gemini-4-hydrogen"
    assert body["temperature"] == 0
    parts = body["messages"][0]["content"]
    assert parts[0]["type"] == "text"
    assert "compact JSON" in parts[0]["text"]

    audio = parts[1]
    assert audio["type"] == "input_audio"
    assert audio["input_audio"]["format"] == "wav"

    with wave.open(io.BytesIO(base64.b64decode(audio["input_audio"]["data"]))) as wf:
        assert wf.getframerate() == 16000
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        decoded = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")
    assert decoded.shape == (16000,)
    assert np.allclose(decoded.astype(np.float32) / 32767.0, SPEECH, atol=2 / 32767.0)


def test_gemini_error_logs_no_payloads(caplog: pytest.LogCaptureFixture) -> None:
    """gemini.error carries only error_type and status; no audio, text or key."""
    with caplog.at_level(logging.WARNING):
        est = _gemini_with(_mock_handler(status=503))
        with pytest.raises(GeminiError):
            est.estimate(SPEECH, 16000)

    assert any(r.message == "gemini.error" for r in caplog.records)
    for record in caplog.records:
        rendered = record.getMessage()
        assert "test-key" not in rendered
        assert "female" not in rendered  # the reply text never leaks
        assert str(SPEECH.tobytes()) not in rendered


# --- Predictor-level tests (no network, no models) --------------------------


def test_tc_g3_gateway_500_falls_back_to_local(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """TC-G3: a 500 from the gateway serves the FAKE local estimators once."""
    _patch_audio_and_quality(monkeypatch)
    settings = Settings(inference_backend="gemini", gemini_api_key="test-key")
    ag, lang = _fake_local_estimators()
    gem = GeminiEstimator(transport=httpx.MockTransport(_mock_handler(status=500)))

    pred = Predictor(
        settings, Calibration(), estimators=[ag, lang], vad=_FakeVAD(), gemini=gem
    )
    pred.load()
    assert pred.backend == "gemini"

    with caplog.at_level(logging.WARNING):
        try:
            result, _ = pred.analyze_detailed(b"fake-audio")
        finally:
            pred.close()

    assert pred.gemini_fallbacks == 1
    assert ag.calls == 1 and lang.calls == 1
    _assert_local_result(result)
    assert "gemini" in result.timings_ms  # the failed attempt is still timed
    assert "age_gender" in result.timings_ms
    assert any(r.message == "gemini.fallback" for r in caplog.records)


def test_gemini_success_skips_local_estimators(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On a successful gateway call the local estimators do not run."""
    _patch_audio_and_quality(monkeypatch)
    settings = Settings(inference_backend="gemini", gemini_api_key="test-key")
    ag, lang = _fake_local_estimators()
    gem = GeminiEstimator(transport=httpx.MockTransport(_mock_handler()))

    pred = Predictor(
        settings, Calibration(), estimators=[ag, lang], vad=_FakeVAD(), gemini=gem
    )
    pred.load()
    try:
        result, details = pred.analyze_detailed(b"fake-audio")
    finally:
        pred.close()

    assert pred.backend == "gemini"
    assert pred.gemini_fallbacks == 0
    assert ag.calls == 0 and lang.calls == 0
    assert result.gender == GenderAttribute(prediction="female", confidence=0.93)
    assert result.age_bracket == AgeBracketAttribute(prediction="31-45", confidence=0.8)
    assert result.language == LanguageAttribute(prediction="en", confidence=0.9)
    assert {"gemini", "policy"} <= result.timings_ms.keys()
    assert "age_gender" not in result.timings_ms
    assert "language" not in result.timings_ms
    assert details.gender is not None
    assert details.age_bracket is not None
    assert details.language is not None
    assert details.age_years is None


def test_tc_g4_slow_transport_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """TC-G4: a transport slower than GEMINI_TIMEOUT_MS falls back to local."""
    _patch_audio_and_quality(monkeypatch)
    settings = Settings(
        inference_backend="gemini", gemini_api_key="test-key", gemini_timeout_ms=100
    )
    ag, lang = _fake_local_estimators()
    gem = GeminiEstimator(transport=httpx.MockTransport(_mock_handler(delay_s=0.5)))

    pred = Predictor(
        settings, Calibration(), estimators=[ag, lang], vad=_FakeVAD(), gemini=gem
    )
    pred.load()
    t0 = time.monotonic()
    try:
        result, _ = pred.analyze_detailed(b"fake-audio")
    finally:
        pred.close()
    elapsed = time.monotonic() - t0

    assert pred.gemini_fallbacks == 1
    assert ag.calls == 1 and lang.calls == 1
    _assert_local_result(result)
    assert elapsed < 0.4  # did not wait for the slow transport


def test_tc_g5_empty_key_serves_local(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """TC-G5: gemini requested with an empty key warns and serves local."""
    _patch_audio_and_quality(monkeypatch)
    settings = Settings(inference_backend="gemini", gemini_api_key="")
    ag, lang = _fake_local_estimators()

    pred = Predictor(settings, Calibration(), estimators=[ag, lang], vad=_FakeVAD())
    with caplog.at_level(logging.WARNING):
        pred.load()
    try:
        result, _ = pred.analyze_detailed(b"fake-audio")
    finally:
        pred.close()

    assert pred.ready is True
    assert pred.backend == "local"
    assert any(r.message == "gemini.load_failed" for r in caplog.records)
    assert pred.gemini_fallbacks == 0
    assert ag.calls == 1 and lang.calls == 1
    _assert_local_result(result)


def test_insufficient_quality_skips_gemini(monkeypatch: pytest.MonkeyPatch) -> None:
    """The gateway is never called when the quality gate says insufficient."""
    _patch_audio_and_quality(monkeypatch, quality_label="insufficient")
    captured: list[httpx.Request] = []
    settings = Settings(inference_backend="gemini", gemini_api_key="test-key")
    ag, lang = _fake_local_estimators()
    gem = GeminiEstimator(
        transport=httpx.MockTransport(_mock_handler(captured=captured))
    )

    pred = Predictor(
        settings, Calibration(), estimators=[ag, lang], vad=_FakeVAD(), gemini=gem
    )
    pred.load()
    try:
        result = pred.analyze(b"fake-audio")
    finally:
        pred.close()

    assert captured == []
    assert ag.calls == 0 and lang.calls == 0
    assert result.quality is not None
    assert result.quality.label == "insufficient"
    assert pred.gemini_fallbacks == 0


# --- Real gateway round trip (needs GEMINI_API_KEY and network) -------------


@pytest.mark.gateway
@pytest.mark.models
def test_real_gemini_backend_on_sample() -> None:
    """Real Predictor in gemini mode on samples/sample.wav; prints the result.

    Needs GEMINI_API_KEY and network; the local weights must also be present
    because they are the fallback. Skips otherwise.
    """
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        pytest.skip("GEMINI_API_KEY not set")
    sample = Path("samples/sample.wav")
    if not sample.is_file():
        pytest.skip("samples/sample.wav not present (see scripts/make_samples.sh)")

    settings = Settings(inference_backend="gemini", gemini_api_key=api_key)
    pred = Predictor(settings)
    pred.load()
    if not pred.ready:
        pred.close()
        pytest.skip("local fallback weights not present in MODEL_DIR")
    try:
        assert pred.backend == "gemini"
        result, _ = pred.analyze_detailed(sample.read_bytes())
        print(f"backend={pred.backend} gemini_fallbacks={pred.gemini_fallbacks}")
        print(f"sample.wav -> {result}")
        print(f"gemini stage: {result.timings_ms.get('gemini')} ms")
        assert result.quality is not None
        assert "gemini" in result.timings_ms
    finally:
        pred.close()
