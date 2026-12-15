from __future__ import annotations

import numpy as np
import pytest

from app.audio import decode, preprocess
from app.config import Settings
from app.quality import SileroVAD, assess_quality
from app.types import Waveform

SR = 16000


def _wave(samples: np.ndarray, source_sr: int = SR) -> Waveform:
    samples = np.asarray(samples, dtype=np.float32)
    return Waveform(
        samples=samples,
        sr=SR,
        source_sr=source_sr,
        duration_s=float(samples.size) / float(SR),
    )


def _pink_noise(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n)
    freqs[0] = 1.0
    spec = spec / np.sqrt(freqs)
    spec[0] = 0.0
    noise = np.fft.irfft(spec, n=n).astype(np.float32)
    rms = float(np.sqrt(np.mean(noise * noise) + 1e-12))
    return (noise / rms).astype(np.float32)


def test_tc_q1_good_speech(synth_voice) -> None:
    voice = synth_voice(seconds=4.0, sr=SR)
    samples = np.concatenate([voice, np.zeros(SR, dtype=np.float32)])
    w = _wave(samples)
    x = preprocess(w)
    vad = lambda _x, _sr: [(0, 4 * SR)]

    report = assess_quality(w, x, vad, Settings())

    assert report.label == "good"
    assert report.reasons == ()
    assert report.duration_s == pytest.approx(5.0)
    assert report.voiced_s == pytest.approx(4.0)
    assert report.snr_db is not None and report.snr_db > 20.0
    assert report.bandwidth_hz == pytest.approx(8000.0)
    assert report.speech.size == 4 * SR


def test_tc_q2_too_short(synth_voice) -> None:
    samples = synth_voice(seconds=0.3, sr=SR)
    w = _wave(samples)
    x = preprocess(w)
    vad = lambda _x, _sr: [(0, samples.size)]

    report = assess_quality(w, x, vad, Settings())

    assert report.label == "insufficient"
    assert "too_short" in report.reasons


def test_tc_q3_silence() -> None:
    samples = np.zeros(3 * SR, dtype=np.float32)
    w = _wave(samples)
    x = preprocess(w)
    vad = lambda _x, _sr: []

    report = assess_quality(w, x, vad, Settings())

    assert report.label == "insufficient"
    assert "silence" in report.reasons
    assert report.level_dbfs < -55.0
    assert report.speech.size == 0


def test_tc_q4_no_speech_noise_only() -> None:
    noise = (_pink_noise(3 * SR) * 0.1).astype(np.float32)
    w = _wave(noise)
    x = preprocess(w)
    vad = lambda _x, _sr: []

    report = assess_quality(w, x, vad, Settings())

    assert report.label == "insufficient"
    assert "no_speech" in report.reasons
    assert report.voiced_s == 0.0
    assert report.snr_db is None
    assert report.speech.size == 0


def test_tc_q5_low_snr_degraded(synth_voice) -> None:
    voice = synth_voice(seconds=3.0, sr=SR)
    noise = _pink_noise(4 * SR)
    voice_rms = float(np.sqrt(np.mean(voice**2)))
    noise_rms = float(np.sqrt(np.mean(noise**2)))
    # 5 dB SNR between speech power and noise power
    scaled_noise = noise * (voice_rms / (10.0 ** (5.0 / 20.0)) / noise_rms)
    samples = scaled_noise.copy()
    samples[: 3 * SR] += voice
    samples = np.clip(samples, -1.0, 1.0).astype(np.float32)

    w = _wave(samples)
    x = preprocess(w)
    vad = lambda _x, _sr: [(0, 3 * SR)]

    report = assess_quality(w, x, vad, Settings())

    assert report.label == "degraded"
    assert "low_snr" in report.reasons
    assert report.snr_db is not None and 0.0 <= report.snr_db < 10.0


def test_tc_q6_very_low_snr_insufficient(synth_voice) -> None:
    # Quiet speech inside loud background bursts outside the VAD window -> negative SNR
    quiet_voice = (synth_voice(seconds=2.5, sr=SR) * 0.08).astype(np.float32)
    loud_noise = (_pink_noise(2 * SR, seed=1) * 0.35).astype(np.float32)
    samples = np.concatenate([quiet_voice, loud_noise])

    w = _wave(samples)
    x = preprocess(w)
    vad = lambda _x, _sr: [(0, int(2.5 * SR))]

    report = assess_quality(w, x, vad, Settings())

    assert report.label == "insufficient"
    assert "very_low_snr" in report.reasons
    assert report.snr_db is not None and report.snr_db < 0.0


def test_tc_q7_clipping_measured_before_normalisation(synth_voice) -> None:
    voice = synth_voice(seconds=3.0, sr=SR)
    samples = np.concatenate([voice, np.zeros(SR, dtype=np.float32)])
    # Force 3% of total samples to clip at >= 0.999
    n_clip = int(0.03 * samples.size)
    samples[:n_clip] = 1.0

    w = _wave(samples)
    x = preprocess(w)
    # After preprocess (-1 dBFS peak normalisation), max abs(x) < 0.999,
    # so clip_ratio MUST have been computed on w.samples.
    assert float(np.max(np.abs(x))) < 0.999

    vad = lambda _x, _sr: [(0, 3 * SR)]
    report = assess_quality(w, x, vad, Settings())

    assert report.label == "degraded"
    assert "clipping" in report.reasons
    assert report.clip_ratio >= 0.03


def test_tc_q8_narrowband_8k_and_disable_flag(synth_voice) -> None:
    voice = synth_voice(seconds=3.0, sr=SR)
    samples = np.concatenate([voice, np.zeros(SR, dtype=np.float32)])
    w = _wave(samples, source_sr=8000)
    x = preprocess(w)
    vad = lambda _x, _sr: [(0, 3 * SR)]

    report = assess_quality(w, x, vad, Settings())
    assert report.label == "degraded"
    assert "narrowband" in report.reasons
    assert report.bandwidth_hz == pytest.approx(4000.0)

    report_disabled = assess_quality(w, x, vad, Settings(narrowband_hz=0))
    assert report_disabled.label == "good"
    assert "narrowband" not in report_disabled.reasons


def test_tc_q9_short_speech(synth_voice) -> None:
    voice = synth_voice(seconds=1.5, sr=SR)
    samples = np.concatenate([voice, np.zeros(2 * SR, dtype=np.float32)])
    w = _wave(samples)
    x = preprocess(w)
    vad = lambda _x, _sr: [(0, int(1.5 * SR))]

    report = assess_quality(w, x, vad, Settings())

    assert report.label == "degraded"
    assert "short_speech" in report.reasons
    assert report.voiced_s == pytest.approx(1.5)


def test_tc_q10_speech_window_capped_at_analysis_window(synth_voice) -> None:
    samples = synth_voice(seconds=22.0, sr=SR)
    w = _wave(samples)
    x = preprocess(w)
    # Two disjoint speech segments totalling 20 s
    vad = lambda _x, _sr: [(0, 10 * SR), (11 * SR, 21 * SR)]
    settings = Settings()

    report = assess_quality(w, x, vad, settings)

    assert report.voiced_s == pytest.approx(20.0)
    assert report.speech.size == int(settings.analysis_window_s * SR)
    assert np.allclose(report.speech, x[: int(settings.analysis_window_s * SR)])


def test_tc_q11_multiple_reasons_collected(synth_voice) -> None:
    voice = synth_voice(seconds=1.5, sr=SR)
    noise = _pink_noise(3 * SR)
    voice_rms = float(np.sqrt(np.mean(voice**2)))
    noise_rms = float(np.sqrt(np.mean(noise**2)))
    scaled_noise = noise * (voice_rms / (10.0 ** (5.0 / 20.0)) / noise_rms)
    samples = scaled_noise.copy()
    samples[: int(1.5 * SR)] += voice
    samples = np.clip(samples, -1.0, 1.0).astype(np.float32)
    n_clip = int(0.03 * samples.size)
    samples[:n_clip] = 1.0

    w = _wave(samples, source_sr=8000)
    x = preprocess(w)
    vad = lambda _x, _sr: [(0, int(1.5 * SR))]

    report = assess_quality(w, x, vad, Settings())

    assert report.label == "degraded"
    assert set(report.reasons) >= {"short_speech", "low_snr", "clipping", "narrowband"}


def test_snr_p90_p10_fallback_when_little_non_speech(synth_voice) -> None:
    samples = synth_voice(seconds=3.0, sr=SR)
    w = _wave(samples)
    x = preprocess(w)
    # Only 0.1 s of non-speech (< 0.3 s threshold) -> uses P90 - P10 fallback
    vad = lambda _x, _sr: [(0, int(2.9 * SR))]

    report = assess_quality(w, x, vad, Settings())

    assert report.label == "good"
    assert report.snr_db is not None and report.snr_db > 10.0


@pytest.mark.models
def test_real_silero_vad_on_sample_wav() -> None:
    with open("samples/sample.wav", "rb") as fh:
        raw = fh.read()

    settings = Settings()
    w = decode(raw, target_sr=settings.target_sr, max_seconds=settings.max_audio_seconds)
    x = preprocess(w)

    vad = SileroVAD()
    vad.load()
    vad.load()  # idempotent second call

    report = assess_quality(w, x, vad, settings)

    assert report.label == "good"
    assert report.voiced_s > 3.0
    assert report.speech.size > 3 * settings.target_sr
