"""Voice activity detection, quality metrics, classification and speech windowing.

See docs/LLD.md §6 and docs/adr/0005-quality-gate-and-abstention.md.
"""

from __future__ import annotations

import importlib.util
import logging
import math
import threading
from typing import Callable, Literal

import numpy as np
import torch
from silero_vad import get_speech_timestamps, load_silero_vad

from app.config import Settings
from app.types import QualityReport, Waveform

log = logging.getLogger(__name__)

_FRAME_MS = 0.025
_HOP_MS = 0.010
_MIN_NON_SPEECH_FOR_SEGMENT_SNR_S = 0.3
_CLIP_THRESHOLD = 0.999
_EPS = 1e-12


class SileroVAD:
    """Thread-safe wrapper around Silero VAD."""

    def __init__(self) -> None:
        self._model: object | None = None
        self._lock = threading.Lock()

    def load(self) -> None:
        """Load the Silero VAD model once, preferring ONNX if onnxruntime is installed."""
        if self._model is not None:
            return
        use_onnx = importlib.util.find_spec("onnxruntime") is not None
        self._model = load_silero_vad(onnx=use_onnx) if use_onnx else load_silero_vad()
        log.info("vad.loaded", extra={"onnx": use_onnx})

    def __call__(self, x: np.ndarray, sr: int) -> list[tuple[int, int]]:
        """Return speech segments as (start_sample, end_sample) pairs."""
        if self._model is None:
            raise RuntimeError("SileroVAD is not loaded; call load() first")
        if x.size == 0:
            return []

        audio = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        # torch thread limits are per-thread under OpenMP: Silero is tiny, so run it on one
        # thread in whichever worker thread calls it (otherwise it spawns one thread per core).
        torch.set_num_threads(1)
        with self._lock:
            timestamps = get_speech_timestamps(
                audio,
                self._model,
                sampling_rate=sr,
                threshold=0.5,
                min_speech_duration_ms=250,
                min_silence_duration_ms=100,
                speech_pad_ms=50,
            )

        n_samples = int(x.size)
        segments: list[tuple[int, int]] = []
        for seg in timestamps:
            start = max(0, int(seg["start"]))
            end = min(n_samples, int(seg["end"]))
            if end > start:
                segments.append((start, end))
        return segments


def assess_quality(
    w: Waveform,
    x: np.ndarray,
    vad: Callable[[np.ndarray, int], list[tuple[int, int]]],
    settings: Settings,
) -> QualityReport:
    """Compute quality metrics, classify audio quality, and build the speech window."""
    n_raw = int(w.samples.size)
    duration_s = float(n_raw) / float(w.sr) if w.sr > 0 else 0.0

    if n_raw > 0:
        rms = float(np.sqrt(np.mean(np.square(w.samples, dtype=np.float64))))
        clip_ratio = float(np.mean(np.abs(w.samples) >= _CLIP_THRESHOLD))
    else:
        rms = 0.0
        clip_ratio = 0.0
    level_dbfs = 20.0 * math.log10(rms + _EPS)

    bandwidth_hz = float(w.source_sr) / 2.0 if w.source_sr > 0 else None

    segments = _sanitize_segments(vad(x, w.sr) if (x.size > 0 and w.sr > 0) else [], int(x.size))

    speech_mask = np.zeros(int(x.size), dtype=bool)
    for start, end in segments:
        speech_mask[start:end] = True

    voiced_samples = int(speech_mask.sum())
    voiced_s = float(voiced_samples) / float(w.sr) if w.sr > 0 else 0.0

    snr_db = _estimate_snr_db(x, w.sr, speech_mask, voiced_samples)

    speech = _extract_speech_window(x, segments, w.sr, settings.analysis_window_s)

    label, reasons = _classify(
        duration_s=duration_s,
        level_dbfs=level_dbfs,
        voiced_s=voiced_s,
        snr_db=snr_db,
        clip_ratio=clip_ratio,
        bandwidth_hz=bandwidth_hz,
        settings=settings,
    )

    return QualityReport(
        label=label,
        reasons=reasons,
        duration_s=duration_s,
        voiced_s=voiced_s,
        snr_db=snr_db,
        level_dbfs=level_dbfs,
        clip_ratio=clip_ratio,
        bandwidth_hz=bandwidth_hz,
        speech=speech,
    )


def _sanitize_segments(
    raw_segments: list[tuple[int, int]],
    n_samples: int,
) -> list[tuple[int, int]]:
    segments: list[tuple[int, int]] = []
    for start, end in raw_segments:
        s = max(0, int(start))
        e = min(n_samples, int(end))
        if e > s:
            segments.append((s, e))
    return segments


def _estimate_snr_db(
    x: np.ndarray,
    sr: int,
    speech_mask: np.ndarray,
    voiced_samples: int,
) -> float | None:
    if voiced_samples == 0 or sr <= 0:
        return None

    frame_len = int(round(_FRAME_MS * sr))
    hop_len = int(round(_HOP_MS * sr))
    if frame_len <= 0 or hop_len <= 0 or x.size < frame_len:
        return None

    frames = np.lib.stride_tricks.sliding_window_view(x, frame_len)[::hop_len]
    if frames.shape[0] == 0:
        return None

    frame_powers = np.mean(np.square(frames, dtype=np.float64), axis=1)
    frame_db = 10.0 * np.log10(frame_powers + _EPS)

    centers = np.arange(frame_db.size) * hop_len + (frame_len // 2)
    is_speech_frame = speech_mask[centers]
    speech_db = frame_db[is_speech_frame]
    nonspeech_db = frame_db[~is_speech_frame]

    non_speech_s = float(int(x.size) - voiced_samples) / float(sr)
    if (
        non_speech_s >= _MIN_NON_SPEECH_FOR_SEGMENT_SNR_S
        and speech_db.size > 0
        and nonspeech_db.size > 0
    ):
        return float(np.median(speech_db) - np.median(nonspeech_db))

    return float(np.percentile(frame_db, 90) - np.percentile(frame_db, 10))


def _extract_speech_window(
    x: np.ndarray,
    segments: list[tuple[int, int]],
    sr: int,
    analysis_window_s: float,
) -> np.ndarray:
    max_samples = max(0, int(analysis_window_s * sr))
    if not segments or max_samples == 0:
        return np.empty(0, dtype=np.float32)

    pieces = [x[start:end] for start, end in segments]
    speech = np.concatenate(pieces) if len(pieces) > 1 else pieces[0]
    if speech.size > max_samples:
        speech = speech[:max_samples]
    return np.ascontiguousarray(speech, dtype=np.float32)


def _classify(
    *,
    duration_s: float,
    level_dbfs: float,
    voiced_s: float,
    snr_db: float | None,
    clip_ratio: float,
    bandwidth_hz: float | None,
    settings: Settings,
) -> tuple[Literal["good", "degraded", "insufficient"], tuple[str, ...]]:
    reasons: list[str] = []

    is_insufficient = False
    is_degraded = False

    if duration_s < settings.min_duration_s:
        is_insufficient = True
        reasons.append("too_short")

    if level_dbfs < settings.silence_dbfs:
        is_insufficient = True
        reasons.append("silence")

    if voiced_s == 0.0:
        is_insufficient = True
        reasons.append("no_speech")
    elif voiced_s < settings.min_voiced_s:
        is_insufficient = True
        reasons.append("short_speech")
    elif voiced_s < settings.good_voiced_s:
        is_degraded = True
        reasons.append("short_speech")

    if snr_db is not None:
        if snr_db < settings.snr_insufficient_db:
            is_insufficient = True
            reasons.append("very_low_snr")
        elif snr_db < settings.snr_degraded_db:
            is_degraded = True
            reasons.append("low_snr")

    if clip_ratio > settings.clip_degraded_ratio:
        is_degraded = True
        reasons.append("clipping")

    if (
        settings.narrowband_hz > 0
        and bandwidth_hz is not None
        and bandwidth_hz <= settings.narrowband_hz
    ):
        is_degraded = True
        reasons.append("narrowband")

    if is_insufficient:
        label: Literal["good", "degraded", "insufficient"] = "insufficient"
    elif is_degraded:
        label = "degraded"
    else:
        label = "good"

    return label, tuple(reasons)
