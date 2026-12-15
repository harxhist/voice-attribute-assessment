from __future__ import annotations

import io
import math

import av
import numpy as np
import pytest


def _pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Simple 1/f-ish noise via frequency-domain shaping."""
    white = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n)
    freqs[0] = 1.0
    spec = spec / np.sqrt(freqs)
    spec[0] = 0.0
    noise = np.fft.irfft(spec, n=n).astype(np.float32)
    rms = float(np.sqrt(np.mean(noise * noise) + 1e-12))
    if rms == 0:
        return noise
    return noise / rms


def _synth_voice(
    f0: float = 120.0,
    seconds: float = 5.0,
    sr: int = 16000,
    snr_db: float | None = None,
) -> np.ndarray:
    n = int(seconds * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    # Harmonic series up to 4 kHz.
    sig = np.zeros_like(t)
    k = 1
    while f0 * k < 4000.0:
        amp = 1.0 / k
        sig += amp * np.sin(2.0 * math.pi * f0 * k * t)
        k += 1
    # 4 Hz syllable envelope (0..1), keep a small floor so it's not fully silent.
    env = 0.5 * (1.0 + np.sin(2.0 * math.pi * 4.0 * t))
    env = 0.2 + 0.8 * env
    sig = (sig * env).astype(np.float32)
    # Normalize peak to 0.8.
    peak = float(np.max(np.abs(sig)) + 1e-12)
    sig = (sig / peak * 0.8).astype(np.float32)

    if snr_db is not None:
        rng = np.random.default_rng(0)
        noise = _pink_noise(len(sig), rng)
        sig_rms = float(np.sqrt(np.mean(sig * sig) + 1e-12))
        noise_rms = float(np.sqrt(np.mean(noise * noise) + 1e-12))
        target_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
        noise = noise * (target_noise_rms / (noise_rms + 1e-12))
        sig = (sig + noise).astype(np.float32)
        peak = float(np.max(np.abs(sig)) + 1e-12)
        if peak > 0.99:
            sig = (sig / peak * 0.99).astype(np.float32)
    return sig.astype(np.float32)


def _encode(wave: np.ndarray, sr: int, fmt: str) -> bytes:
    """Encode mono float32 wave to bytes in memory using PyAV."""
    wave = np.asarray(wave, dtype=np.float32).reshape(-1)
    wave = np.clip(wave, -1.0, 1.0)

    fmt_map = {
        "wav": ("wav", "pcm_s16le"),
        "mp3": ("mp3", "mp3"),
        "flac": ("flac", "flac"),
        "ogg_opus": ("ogg", "libopus"),
        "webm_opus": ("webm", "libopus"),
        "mp4_aac": ("mp4", "aac"),
    }
    if fmt not in fmt_map:
        raise ValueError(f"unsupported fmt: {fmt}")
    container_format, codec_name = fmt_map[fmt]

    buf = io.BytesIO()
    output = av.open(buf, mode="w", format=container_format)
    stream = output.add_stream(codec_name, rate=sr)
    stream.layout = "mono"

    # Pick an input sample format the encoder is likely to accept.
    if codec_name in {"pcm_s16le", "flac"}:
        sample_fmt = "s16"
        np_dtype = np.int16
    else:
        # Most compressed encoders accept fltp; we'll resample to the stream format.
        sample_fmt = "fltp"
        np_dtype = np.float32

    # Frame size handling.
    frame_size = getattr(stream.codec_context, "frame_size", None) or 0
    if not frame_size:
        if codec_name == "libopus":
            # 20ms at 48k is common; but we use sr=16000 so 320 is 20ms.
            frame_size = int(sr * 0.02) if sr in (8000, 12000, 16000, 24000, 48000) else 1024
        elif codec_name == "aac":
            frame_size = 1024
        elif codec_name == "mp3":
            frame_size = 1152
        else:
            frame_size = 1024
    frame_size = int(frame_size)

    resampler = av.AudioResampler(format=sample_fmt, layout="mono", rate=sr)

    def make_frame(chunk: np.ndarray) -> av.AudioFrame:
        if sample_fmt == "s16":
            data = (np.clip(chunk, -1.0, 1.0) * 32767.0).astype(np.int16).reshape(1, -1)
            frame = av.AudioFrame.from_ndarray(data, format="s16", layout="mono")
        else:
            data = np.clip(chunk, -1.0, 1.0).astype(np.float32).reshape(1, -1)
            frame = av.AudioFrame.from_ndarray(data, format="fltp", layout="mono")
        frame.sample_rate = sr
        return frame

    # Pad tail for fixed-frame encoders.
    fixed = codec_name in {"libopus", "aac", "mp3"}
    total = len(wave)
    pos = 0
    while pos < total:
        end = pos + frame_size
        chunk = wave[pos:end]
        if len(chunk) == 0:
            break
        if len(chunk) < frame_size:
            if fixed:
                padded = np.zeros(frame_size, dtype=np.float32)
                padded[: len(chunk)] = chunk
                chunk = padded
            # else keep short tail
        frame = make_frame(chunk)
        # Resample to encoder's expected format if needed.
        frames = resampler.resample(frame)
        if frames is None:
            frames = []
        elif isinstance(frames, av.AudioFrame):
            frames = [frames]
        for f in frames:
            for packet in stream.encode(f):
                output.mux(packet)
        pos = end

    # Flush resampler and encoder
    try:
        tail = resampler.resample(None)
    except Exception:
        tail = []
    if tail is None:
        tail = []
    elif isinstance(tail, av.AudioFrame):
        tail = [tail]
    for f in tail:
        for packet in stream.encode(f):
            output.mux(packet)
    for packet in stream.encode(None):
        output.mux(packet)

    output.close()
    return buf.getvalue()


@pytest.fixture
def synth_voice():
    """Factory fixture: synth_voice(f0=120.0, seconds=5.0, sr=16000, snr_db=None) -> float32 ndarray."""
    return _synth_voice


@pytest.fixture
def encode():
    """Factory fixture: encode(wave, sr, fmt) -> bytes (in-memory PyAV)."""
    return _encode
