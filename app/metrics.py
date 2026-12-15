"""Metrics registry: a rolling window of numeric records plus cumulative counters.

See docs/LLD.md §15.1 and docs/METRICS.md §5. `RequestRecord` carries
numbers and enums only — no audio, file names, labels or IDs (PRIVACY.md §3,
tested by TC-M3) — and `MetricsRegistry.snapshot()` returns a dict that
validates against the `Stats` schema in docs/contract/openapi.yaml. The
window lives in memory only; nothing is persisted.
"""

from __future__ import annotations

import math
import os
import resource
import sys
import threading
from collections import Counter, deque
from contextlib import contextmanager
from dataclasses import dataclass
from time import monotonic, time
from typing import Any, Iterator, Literal, Mapping

from app.models import AnalyzeResponse
from app.types import QualityReport

QualityLabel = Literal["good", "degraded", "insufficient"]

_QUALITY_LABELS: tuple[str, ...] = ("good", "degraded", "insufficient")
_ATTRIBUTES: tuple[str, ...] = ("gender", "age_bracket", "language")
#: Stage names the `StageLatencies` contract allows (openapi.yaml propertyNames).
_STAGE_ORDER: tuple[str, ...] = (
    "decode",
    "preprocess",
    "quality",
    "age_gender",
    "language",
    "gemini",
    "policy",
)
_STATUSES_SHOWN = frozenset(f"{code}" for code in range(100, 600))
_HIST_BINS = 10

#: Human-readable description per model name reported by `Predictor.load_ms`
#: (the `system.models` section of `Stats`). Names come from the predictor;
#: unknown names fall back to the name itself.
_MODEL_DESCRIPTIONS: Mapping[str, str] = {
    "vad": "silero-vad (bundled, ONNX)",
    "age_gender": "audeering/wav2vec2-large-robust-6-ft-age-gender",
    "language": "speechbrain/lang-id-voxlingua107-ecapa",
    "gemini": "gemini via the Dialflo gateway",
}


@dataclass(frozen=True, slots=True)
class RequestRecord:
    # Numbers and enums only: no audio, labels, or IDs.
    ts: float
    channel: Literal["rest", "ws"]
    status: int
    audio_ms: int
    processing_ms: int
    queue_wait_ms: int
    stages_ms: Mapping[str, int]  # decode, preprocess, quality, age_gender, language, policy
    quality: QualityLabel
    reasons: tuple[str, ...]
    snr_db: float | None
    voiced_s: float
    attrs: Mapping[str, tuple[bool, float]]  # attr -> (is_unknown, confidence)
    labels: Mapping[str, str] | None = None  # only when STATS_LABEL_COUNTS=true


def build_record(
    *,
    body: AnalyzeResponse,
    quality: QualityReport | None,
    queue_wait_ms: int,
    stages_ms: Mapping[str, int],
    label_counts: bool,
) -> RequestRecord:
    """One record from a completed analysis: numbers and enums only (§15.1).

    `audio_ms` comes from the decoded duration (0 when decode failed), and
    `labels` is filled only when `STATS_LABEL_COUNTS` is enabled.
    """
    labels = (
        {
            "gender": body.gender.prediction,
            "age_bracket": body.age_bracket.prediction,
            "language": body.language.prediction,
        }
        if label_counts
        else None
    )
    return RequestRecord(
        ts=time(),
        channel="rest",
        status=200,
        audio_ms=int(quality.duration_s * 1000) if quality is not None else 0,
        processing_ms=body.processing_ms,
        queue_wait_ms=queue_wait_ms,
        stages_ms=stages_ms,
        quality=body.audio_quality,
        reasons=tuple(quality.reasons) if quality is not None else (),
        snr_db=quality.snr_db if quality is not None else None,
        voiced_s=quality.voiced_s if quality is not None else 0.0,
        attrs={
            "gender": (body.gender.prediction == "unknown", body.gender.confidence),
            "age_bracket": (
                body.age_bracket.prediction == "unknown",
                body.age_bracket.confidence,
            ),
            "language": (
                body.language.prediction == "unknown",
                body.language.confidence,
            ),
        },
        labels=labels,
    )


def _percentiles(values: list[float]) -> dict[str, Any]:
    """Nearest-rank percentiles: sorted(xs)[ceil(q*n) - 1]; null when empty."""
    n = len(values)
    if n == 0:
        return {"n": 0, "p50": None, "p95": None, "p99": None, "max": None}
    ordered = sorted(values)

    def nearest(fraction: float) -> Any:
        return ordered[max(0, math.ceil(fraction * n) - 1)]

    return {
        "n": n,
        "p50": nearest(0.50),
        "p95": nearest(0.95),
        "p99": nearest(0.99),
        "max": ordered[-1],
    }


def _histogram(confidences: list[float]) -> list[int]:
    """Counts of confidences in bins [0, 0.1) … [0.9, 1.0]."""
    bins = [0] * _HIST_BINS
    for confidence in confidences:
        bins[min(_HIST_BINS - 1, int(confidence * _HIST_BINS))] += 1
    return bins


def _rss_mb() -> float:
    """Resident set size in MB from getrusage (macOS reports bytes, Linux KiB)."""
    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":  # bytes on macOS, KiB elsewhere
        return round(max_rss / (1024 * 1024), 1)
    return round(max_rss / 1024, 1)


class MetricsRegistry:
    """Thread-safe in-process metrics (LLD §15.1, ADR-0011).

    One `threading.Lock` guards the deque and the counters, because records
    arrive from worker threads. `snapshot()` copies state under the lock and
    computes every aggregate outside it.
    """

    def __init__(
        self,
        window: int = 1000,
        label_counts: bool = False,
        *,
        threads: int = 1,
        quantized: bool = False,
    ) -> None:
        # `threads` and `quantized` extend the LLD constructor with the
        # `system` section the Stats contract requires (openapi.yaml).
        self._records: deque[RequestRecord] = deque(maxlen=max(1, window))
        self._label_counts = bool(label_counts)
        self._threads = max(1, int(threads))
        self._quantized = bool(quantized)
        self._lock = threading.Lock()
        self._start = monotonic()
        self._requests_total = 0
        self._by_status: Counter[str] = Counter()
        self._rejected: Counter[str] = Counter()
        self._estimator_errors = 0
        self._estimator_timeouts = 0
        self._decode_errors = 0
        self._ws_sessions = 0
        self._inflight = 0
        self._model_load_ms: dict[str, int] = {}
        self._time_to_ready_ms: int | None = None
        self._models: dict[str, str] = {}
        # Last mirrored values of the predictor's cumulative counters.
        self._estimator_seen: tuple[int, int] = (0, 0)

    # ------------------------------------------------------------- recording

    def record(self, rec: RequestRecord) -> None:
        """O(1): deque append plus counter bumps, under the lock."""
        with self._lock:
            self._records.append(rec)
            if "decode_error" in rec.reasons:
                self._decode_errors += 1

    def record_status(self, status: int) -> None:
        """Called by the middleware for every HTTP response."""
        with self._lock:
            self._requests_total += 1
            self._by_status[str(status)] += 1

    def record_rejection(
        self, kind: Literal["overloaded", "model_loading", "payload_too_large"]
    ) -> None:
        with self._lock:
            self._rejected[kind] += 1

    def record_estimator_issue(self, kind: Literal["error", "timeout"]) -> None:
        with self._lock:
            if kind == "error":
                self._estimator_errors += 1
            else:
                self._estimator_timeouts += 1

    def sync_estimator_counters(self, errors: int, timeouts: int) -> None:
        """Mirror the predictor's cumulative estimator counters into the registry.

        The predictor counts since load, so only the delta since the last
        sync is applied; a later WS lane calling `record_estimator_issue`
        directly is unaffected (no double counting).
        """
        with self._lock:
            seen_errors, seen_timeouts = self._estimator_seen
            self._estimator_errors += max(0, int(errors) - seen_errors)
            self._estimator_timeouts += max(0, int(timeouts) - seen_timeouts)
            self._estimator_seen = (int(errors), int(timeouts))

    def record_ws_session(self) -> None:
        with self._lock:
            self._ws_sessions += 1

    def record_startup(self, model_load_ms: dict[str, int], time_to_ready_ms: int) -> None:
        """Called once after `Predictor.load()`; names the models from it."""
        models: dict[str, str] = {}
        for name in model_load_ms:
            description = _MODEL_DESCRIPTIONS.get(name, name)
            if name == "age_gender" and self._quantized:
                description += " (int8)"
            models[name] = description
        with self._lock:
            self._model_load_ms = dict(model_load_ms)
            self._time_to_ready_ms = int(time_to_ready_ms)
            self._models = models

    @contextmanager
    def inflight(self) -> Iterator[None]:
        """Gauge of requests currently inferring (LLD §15.1)."""
        with self._lock:
            self._inflight += 1
        try:
            yield
        finally:
            with self._lock:
                self._inflight -= 1

    # ------------------------------------------------------------- snapshot

    def snapshot(self, *, ready: bool) -> dict[str, Any]:
        """Aggregates that validate against the `Stats` schema (TC-M1)."""
        with self._lock:
            records = list(self._records)
            requests_total = self._requests_total
            by_status = dict(self._by_status)
            rejected = dict(self._rejected)
            estimator_errors = self._estimator_errors
            estimator_timeouts = self._estimator_timeouts
            decode_errors = self._decode_errors
            ws_sessions = self._ws_sessions
            inflight = self._inflight
            model_load_ms = dict(self._model_load_ms)
            time_to_ready_ms = self._time_to_ready_ms
            models = dict(self._models)

        quality = {label: 0 for label in _QUALITY_LABELS}
        reasons: Counter[str] = Counter()
        stages: dict[str, list[int]] = {}
        for rec in records:
            quality[rec.quality] += 1
            for reason in rec.reasons:
                reasons[reason] += 1
            for stage, ms in rec.stages_ms.items():
                if stage in _STAGE_ORDER:
                    stages.setdefault(stage, []).append(int(ms))

        latency: dict[str, Any] = {
            "total": _percentiles([rec.processing_ms for rec in records])
        }
        for stage in _STAGE_ORDER:
            if stage in stages:
                latency[stage] = _percentiles(stages[stage])

        inferred = [rec for rec in records if rec.quality != "insufficient"]
        attributes: dict[str, Any] = {}
        for attr in _ATTRIBUTES:
            known = [
                rec.attrs.get(attr, (True, 0.0))
                for rec in inferred
                if not rec.attrs.get(attr, (True, 0.0))[0]
            ]
            stats: dict[str, Any] = {
                "coverage": (len(known) / len(inferred)) if inferred else None,
                "confidence_hist": _histogram([pair[1] for pair in known]),
            }
            if self._label_counts:
                counts: Counter[str] = Counter()
                for rec in records:
                    if rec.labels and attr in rec.labels:
                        counts[str(rec.labels[attr])] += 1
                stats["label_counts"] = dict(counts)
            attributes[attr] = stats

        recent = sum(1 for rec in records if rec.ts >= time() - 60.0)
        return {
            "uptime_s": round(monotonic() - self._start, 1),
            "ready": bool(ready),
            "window": len(records),
            "counters": {
                "requests_total": requests_total,
                "by_status": {
                    code: count
                    for code, count in sorted(by_status.items())
                    if code in _STATUSES_SHOWN
                },
                "rejected": {
                    "overloaded": rejected.get("overloaded", 0),
                    "model_loading": rejected.get("model_loading", 0),
                    "payload_too_large": rejected.get("payload_too_large", 0),
                },
                "estimator_errors": estimator_errors,
                "estimator_timeouts": estimator_timeouts,
                "decode_errors": decode_errors,
                "ws_sessions": ws_sessions,
            },
            "latency_ms": latency,
            "queue_wait_ms": _percentiles([rec.queue_wait_ms for rec in records]),
            "rtf": _percentiles(
                [
                    rec.processing_ms / rec.audio_ms
                    for rec in records
                    if rec.audio_ms > 0
                ]
            ),
            "throughput_rps_1m": round(recent / 60.0, 3),
            "inflight": inflight,
            "quality": quality,
            "reasons": dict(sorted(reasons.items())),
            "attributes": attributes,
            "startup": {
                "model_load_ms": model_load_ms,
                "time_to_ready_ms": time_to_ready_ms,
            },
            "system": {
                "rss_mb": _rss_mb(),
                "cpu_count": os.cpu_count() or 1,
                "torch_threads": self._threads,
                "quantized": self._quantized,
                "models": models,
            },
        }
