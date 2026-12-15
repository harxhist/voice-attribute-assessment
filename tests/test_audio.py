from __future__ import annotations

import io
import math

import av
import numpy as np
import pytest

from app.audio import decode, preprocess
from app.types import DecodeError, Waveform

TARGET_SR = 16000


def _make_video_only_mp4() -> bytes:
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp4") as container:
        stream = container.add_stream("mpeg4", rate=10)
        stream.width = 64
        stream.height = 64
        stream.pix_fmt = "yuv420p"
        frame = av.VideoFrame(64, 64, "yuv420p")
        for plane in frame.planes:
            plane.update(bytes(plane.buffer_size))
        for pkt in stream.encode(frame):
            container.mux(pkt)
        for pkt in stream.encode(None):
            container.mux(pkt)
    return buf.getvalue()


@pytest.mark.parametrize("fmt", ["wav", "mp3", "webm_opus", "flac", "ogg_opus"])
def test_tc_a1_round_trip_containers(synth_voice, encode, fmt: str) -> None:
    src_seconds = 2.0
    wave = synth_voice(f0=140.0, seconds=src_seconds, sr=TARGET_SR)
    raw = encode(wave, TARGET_SR, fmt)

    decoded = decode(raw, target_sr=TARGET_SR, max_seconds=60.0)

    assert isinstance(decoded, Waveform)
    assert decoded.samples.dtype == np.float32
    assert decoded.samples.ndim == 1
    assert decoded.sr == TARGET_SR
    assert abs(decoded.duration_s - src_seconds) <= 0.050


def test_tc_a2_8k_mulaw_sample() -> None:
    with open("samples/sample_8k_mulaw.wav", "rb") as fh:
        raw = fh.read()

    decoded = decode(raw, target_sr=TARGET_SR, max_seconds=60.0)

    assert decoded.source_sr == 8000
    assert decoded.sr == TARGET_SR
    assert decoded.samples.dtype == np.float32
    assert decoded.samples.ndim == 1
    assert decoded.duration_s > 5.0


def test_tc_a3_stereo_44k_downmixed_and_resampled() -> None:
    sr = 44100
    t = np.arange(sr, dtype=np.float32) / sr
    left = 0.5 * np.sin(2.0 * math.pi * 220.0 * t)
    right = 0.5 * np.sin(2.0 * math.pi * 440.0 * t)
    stereo = np.stack([left, right], axis=0)
    pcm_s16 = (np.clip(stereo, -1.0, 1.0) * 32767.0).astype(np.int16)

    buf = io.BytesIO()
    with av.open(buf, mode="w", format="wav") as out:
        stream = out.add_stream("pcm_s16le", rate=sr)
        stream.layout = "stereo"
        # Interleave stereo int16 for packed s16 frame
        interleaved = pcm_s16.T.reshape(1, -1)
        frame = av.AudioFrame.from_ndarray(interleaved, format="s16", layout="stereo")
        frame.sample_rate = sr
        for pkt in stream.encode(frame):
            out.mux(pkt)
        for pkt in stream.encode(None):
            out.mux(pkt)

    decoded = decode(buf.getvalue(), target_sr=TARGET_SR, max_seconds=60.0)

    assert decoded.source_sr == 44100
    assert decoded.sr == TARGET_SR
    assert decoded.samples.ndim == 1
    assert abs(decoded.duration_s - 1.0) <= 0.02


def test_tc_a4_empty_bytes_raises_empty() -> None:
    with pytest.raises(DecodeError) as exc_info:
        decode(b"", target_sr=TARGET_SR, max_seconds=60.0)
    assert exc_info.value.code == "empty"


def test_tc_a5_corrupt_bytes_and_truncated_mp3(synth_voice, encode) -> None:
    rng = np.random.default_rng(42)
    garbage = rng.integers(0, 256, size=4096, dtype=np.uint8).tobytes()
    with pytest.raises(DecodeError) as exc_garbage:
        decode(garbage, target_sr=TARGET_SR, max_seconds=60.0)
    assert exc_garbage.value.code == "decode_error"

    mp3 = encode(synth_voice(seconds=1.0, sr=TARGET_SR), TARGET_SR, "mp3")
    with pytest.raises(DecodeError) as exc_trunc:
        decode(mp3[:40], target_sr=TARGET_SR, max_seconds=60.0)
    assert exc_trunc.value.code == "decode_error"


def test_tc_a6_video_without_audio_stream() -> None:
    mp4 = _make_video_only_mp4()
    with pytest.raises(DecodeError) as exc_info:
        decode(mp4, target_sr=TARGET_SR, max_seconds=60.0)
    assert exc_info.value.code == "no_audio_stream"


def test_tc_a7_long_input_capped_at_max_seconds(synth_voice, encode) -> None:
    long_wave = synth_voice(seconds=120.0, sr=TARGET_SR)
    raw = encode(long_wave, TARGET_SR, "wav")

    decoded = decode(raw, target_sr=TARGET_SR, max_seconds=60.0)

    assert decoded.samples.size == 60 * TARGET_SR
    assert decoded.duration_s == pytest.approx(60.0)


def test_tc_a8_preprocess_highpass_dc_and_normalise() -> None:
    sr = TARGET_SR
    t = np.arange(sr * 2, dtype=np.float32) / sr
    # Combine 30 Hz rumble + 200 Hz tone + DC offset; keep 200 Hz dominant so
    # peak normalisation aligns near 0 dB change on 200 Hz.
    tone_30 = 0.25 * np.sin(2.0 * math.pi * 30.0 * t)
    tone_200 = 0.65 * np.sin(2.0 * math.pi * 200.0 * t)
    raw_sig = (0.15 + tone_30 + tone_200).astype(np.float32)

    w = Waveform(samples=raw_sig, sr=sr, source_sr=sr, duration_s=2.0)
    out = preprocess(w)

    assert out.dtype == np.float32
    assert abs(float(np.mean(out))) < 1e-3
    assert float(np.max(np.abs(out))) == pytest.approx(10.0 ** (-1.0 / 20.0), rel=1e-4)

    # Check attenuation on isolated tones (excluding normalisation scale shift by comparing
    # against a -1 dBFS reference amplitude).
    ref_peak = 10.0 ** (-1.0 / 20.0)
    w_30 = Waveform(samples=(ref_peak * np.sin(2.0 * math.pi * 30.0 * t)).astype(np.float32), sr=sr, source_sr=sr, duration_s=2.0)
    # Mix a tiny 200 Hz anchor? No — measure relative transfer in the combined spectrum:
    freqs = np.fft.rfftfreq(out.size, 1.0 / sr)
    spec_in = np.abs(np.fft.rfft(raw_sig - raw_sig.mean()))
    spec_out = np.abs(np.fft.rfft(out))
    idx_30 = int(np.argmin(np.abs(freqs - 30.0)))
    idx_200 = int(np.argmin(np.abs(freqs - 200.0)))

    # Relative to the 200 Hz bin, 30 Hz must drop by >= 12 dB
    in_ratio_db = 20.0 * math.log10(spec_in[idx_30] / spec_in[idx_200])
    out_ratio_db = 20.0 * math.log10(spec_out[idx_30] / spec_out[idx_200])
    assert (in_ratio_db - out_ratio_db) >= 12.0

    # Pure 200 Hz tone at -1 dBFS stays within +-1 dB after preprocess
    sig_200 = (ref_peak * np.sin(2.0 * math.pi * 200.0 * t)).astype(np.float32)
    out_200 = preprocess(Waveform(samples=sig_200, sr=sr, source_sr=sr, duration_s=2.0))
    rms_in = float(np.sqrt(np.mean(sig_200**2)))
    rms_out = float(np.sqrt(np.mean(out_200**2)))
    assert abs(20.0 * math.log10(rms_out / rms_in)) <= 1.0
    assert w_30.sr == sr


def test_preprocess_preserves_silence() -> None:
    silence = np.full(TARGET_SR, 1e-6, dtype=np.float32)
    w = Waveform(samples=silence, sr=TARGET_SR, source_sr=TARGET_SR, duration_s=1.0)
    out = preprocess(w)
    assert out.dtype == np.float32
    assert float(np.max(np.abs(out))) < 1e-4
