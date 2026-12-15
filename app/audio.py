"""In-memory audio decoding and signal preprocessing.

See docs/LLD.md §5 and docs/adr/0004-in-memory-decoding-pyav.md.
"""

from __future__ import annotations

import functools
import io
import logging

import av
import numpy as np
from scipy.signal import butter, sosfilt

from app.types import DecodeError, Waveform

log = logging.getLogger(__name__)

_HIGHPASS_CUTOFF_HZ = 80.0
_HIGHPASS_ORDER = 2
_TARGET_PEAK_LINEAR = 10.0 ** (-1.0 / 20.0)  # -1 dBFS
_SILENCE_PEAK_THRESHOLD = 1e-4


def decode(raw: bytes, *, target_sr: int, max_seconds: float) -> Waveform:
    """Decode raw audio bytes in memory to a mono float32 Waveform at `target_sr`.

    Raises DecodeError with code in {"empty", "no_audio_stream", "no_samples", "decode_error"}.
    """
    if not raw:
        raise DecodeError("empty")

    max_samples = max(0, int(max_seconds * target_sr))
    if max_samples == 0:
        raise DecodeError("no_samples")

    chunks: list[np.ndarray] = []
    collected = 0

    try:
        with av.open(io.BytesIO(raw), mode="r") as container:
            audio_streams = container.streams.audio
            if not audio_streams:
                raise DecodeError("no_audio_stream")

            stream = audio_streams[0]
            source_sr = int(stream.codec_context.sample_rate or 0)
            if source_sr <= 0:
                raise DecodeError("decode_error", "missing source sample rate")

            resampler = av.AudioResampler(format="flt", layout="mono", rate=target_sr)

            for frame in container.decode(stream):
                for rf in _resample_list(resampler, frame):
                    arr = rf.to_ndarray().ravel().astype(np.float32, copy=False)
                    if arr.size > 0:
                        chunks.append(arr)
                        collected += arr.size
                if collected >= max_samples:
                    break

            if collected < max_samples:
                for rf in _resample_list(resampler, None):
                    arr = rf.to_ndarray().ravel().astype(np.float32, copy=False)
                    if arr.size > 0:
                        chunks.append(arr)
                        collected += arr.size
    except DecodeError:
        raise
    except (av.FFmpegError, StopIteration, ValueError) as exc:
        log.debug("audio.decode_failed", extra={"error_type": type(exc).__name__})
        raise DecodeError("decode_error") from exc

    if collected == 0 or not chunks:
        raise DecodeError("no_samples")

    samples = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
    if samples.size > max_samples:
        samples = samples[:max_samples]
    samples = np.ascontiguousarray(samples, dtype=np.float32)

    return Waveform(
        samples=samples,
        sr=target_sr,
        source_sr=source_sr,
        duration_s=float(samples.size) / float(target_sr),
    )


def _resample_list(
    resampler: av.AudioResampler,
    frame: av.AudioFrame | None,
) -> list[av.AudioFrame]:
    out = resampler.resample(frame)
    if out is None:
        return []
    if isinstance(out, av.AudioFrame):
        return [out]
    return list(out)


@functools.lru_cache(maxsize=16)
def _highpass_sos(sr: int, cutoff_hz: float = _HIGHPASS_CUTOFF_HZ) -> np.ndarray:
    return butter(_HIGHPASS_ORDER, cutoff_hz, btype="highpass", fs=sr, output="sos")


def preprocess(w: Waveform) -> np.ndarray:
    """Remove DC, apply 80 Hz 2nd-order Butterworth high-pass, and peak-normalise to -1 dBFS."""
    if w.samples.size == 0:
        return np.empty(0, dtype=np.float32)

    x = w.samples.astype(np.float32, copy=True)
    x -= np.mean(x, dtype=np.float64).astype(np.float32)

    if w.sr > 2.0 * _HIGHPASS_CUTOFF_HZ:
        sos = _highpass_sos(w.sr)
        x = sosfilt(sos, x).astype(np.float32, copy=False)

    peak = float(np.max(np.abs(x)))
    if peak > _SILENCE_PEAK_THRESHOLD:
        x = (x * (_TARGET_PEAK_LINEAR / peak)).astype(np.float32, copy=False)

    return x
