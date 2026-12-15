"""WS /ws/analyze: the streaming session state machine (LLD §10, ADR-0009).

Contract: docs/contract/asyncapi.yaml (authoritative). `start` -> `ready` ->
PCM16 frames -> `partial` per hop (EMA, one inference in flight) -> `stop` ->
`final` + close 1000; failures send `error` then close. Audio lives only in
memory, is zeroed on close and never logged (ADR-0008).
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import uuid
from dataclasses import dataclass, field
from time import monotonic, perf_counter, time
from typing import Any

import anyio
import numpy as np
from scipy.signal import resample_poly
from starlette.websockets import WebSocket

from app.calibration import decide
from app.config import Settings
from app.inference import Details, Predictor
from app.metrics import MetricsRegistry, RequestRecord
from app.models import AgeBracketAttribute, AnalyzeResponse, GenderAttribute, LanguageAttribute
from app.observability import bind_request_id
from app.types import AttributeProbs, QualityReport, Waveform

log = logging.getLogger(__name__)

_ALLOWED_SAMPLE_RATES = (8_000, 16_000, 44_100, 48_000)  # asyncapi StartPayload
_SUPPORTED_ENCODING = "pcm_s16le"
_PCM16 = np.dtype("<i2")
_INT16_SCALE = 32768.0
_WINDOW_MARGIN_S = 2.0  # the window analysed is ANALYSIS_WINDOW_S + 2 s
_MIN_FINAL_AUDIO_S = 0.5  # new audio that runs one last inference (§10.3)
_QUALITY_RANK = {"insufficient": 0, "degraded": 1, "good": 2}
_ATTRS = ("gender", "age_bracket", "language")
_UNKNOWN_ATTRS: dict[str, type] = {"gender": GenderAttribute, "age_bracket": AgeBracketAttribute,
                                  "language": LanguageAttribute}


class WsSessionError(Exception):
    """Terminal protocol error: one `error` frame, then close(close_code)."""

    def __init__(self, code: str, message: str, close_code: int) -> None:
        self.code, self.message, self.close_code = code, message, close_code
        super().__init__(message)


class RingBuffer:
    """Fixed-capacity int16 ring; `latest(n)` is the newest n samples in order."""

    def __init__(self, capacity: int) -> None:
        self._data = np.zeros(max(1, int(capacity)), dtype=np.int16)
        self._head = self._count = 0  # _head: index of the oldest sample

    def __len__(self) -> int:
        return self._count

    def extend(self, samples: np.ndarray) -> None:
        """Append samples, overwriting the oldest once full."""
        arr = np.asarray(samples, dtype=np.int16).reshape(-1)
        cap = self._data.size
        if arr.size > cap:
            arr = arr[-cap:]  # only the newest samples can fit
        end = (self._head + self._count) % cap
        first = min(arr.size, cap - end)
        self._data[end : end + first] = arr[:first]
        if arr.size > first:
            self._data[: arr.size - first] = arr[first:]
        kept = self._count + arr.size
        self._count, self._head = min(kept, cap), (self._head + max(0, kept - cap)) % cap

    def latest(self, n: int) -> np.ndarray:
        """The newest `n` samples, oldest first (a copy)."""
        count = min(max(0, int(n)), self._count)
        if count == 0:
            return np.empty(0, dtype=np.int16)
        cap = self._data.size
        start = (self._head + self._count - count) % cap
        if start + count <= cap:
            return self._data[start : start + count].copy()
        split = cap - start
        return np.concatenate((self._data[start:], self._data[: count - split]))

    def clear(self) -> None:
        """Zero and reset: nothing survives the session (PRIVACY §3)."""
        self._data.fill(0)
        self._head = self._count = 0


def split_pcm16_le(data: bytes, pending: bytes = b"") -> tuple[np.ndarray, bytes]:
    """Decode PCM16 LE bytes to samples; an odd trailing byte carries over (§10.3)."""
    buf = bytes(pending) + bytes(data)
    usable, carry = (buf[:-1], buf[-1:]) if len(buf) % 2 else (buf, b"")
    return np.frombuffer(usable, dtype=_PCM16), carry


@dataclass
class StreamSession:
    """Per-connection state (LLD §10.2)."""

    session_id: str
    contact_id: str
    source_sr: int  # from start: one of 8000, 16000, 44100, 48000
    buf: RingBuffer  # int16 at source_sr, capacity WS_BUFFER_S
    total_samples: int = 0
    samples_at_last_infer: int = 0
    pending_byte: bytes = b""  # carries an odd byte between frames
    inflight: bool = False
    seq: int = 0
    ema: dict[str, np.ndarray] = field(default_factory=dict)
    best_quality: str = "insufficient"
    # decide() needs the vector metadata too; a `final` without a new
    # inference reuses the last decisions and window reasons.
    ema_meta: dict[str, AttributeProbs] = field(default_factory=dict)
    last_decisions: tuple[GenderAttribute, AgeBracketAttribute, LanguageAttribute] | None = None
    last_reasons: tuple[str, ...] = ()

    def release(self) -> None:
        """Clear the buffers and drop result references (LLD §10.3 cleanup)."""
        self.buf.clear()
        self.pending_byte = b""
        self.ema.clear()
        self.ema_meta.clear()
        self.last_decisions = None
        self.last_reasons = ()


def parse_start(payload: Any) -> tuple[int, str | None]:
    """Validate a decoded first frame; returns (sample_rate, contact_id)."""
    if not isinstance(payload, dict) or payload.get("type") != "start":
        raise WsSessionError("bad_start", "The first message must be a `start` object.", 1008)
    if "encoding" not in payload:
        raise WsSessionError("bad_start", "start requires an encoding field.", 1008)
    if payload["encoding"] != _SUPPORTED_ENCODING:
        raise WsSessionError("unsupported_encoding",
                             f"encoding {payload['encoding']!r} is not supported; use pcm_s16le.",
                             1003)
    if payload.get("sample_rate") not in _ALLOWED_SAMPLE_RATES:
        raise WsSessionError("bad_start", "sample_rate must be 8000, 16000, 44100 or 48000.", 1008)
    if payload.get("channels", 1) != 1:
        raise WsSessionError("bad_start", "channels must be 1 (mono).", 1008)
    contact_id = payload.get("contact_id")
    if isinstance(contact_id, str):
        try:
            uuid.UUID(contact_id)
        except ValueError:
            raise WsSessionError("bad_start", "contact_id must be a UUID.", 1008) from None
    elif contact_id is not None:
        raise WsSessionError("bad_start", "contact_id must be a UUID string.", 1008)
    if set(payload) - {"type", "sample_rate", "encoding", "channels", "contact_id"}:
        raise WsSessionError("bad_start", "start carries unknown field(s).", 1008)
    return int(payload["sample_rate"]), contact_id


def ingest_frame(session: StreamSession, data: bytes, *, max_samples: int) -> None:
    """Append one binary PCM16 frame; enforce the hard session cap (§10.3)."""
    samples, session.pending_byte = split_pcm16_le(data, session.pending_byte)
    if samples.size:
        session.buf.extend(samples)
        session.total_samples += int(samples.size)
    if session.total_samples > max_samples:
        raise WsSessionError("session_too_long", "The session exceeded its maximum duration.", 1008)


def build_window(session: StreamSession, settings: Settings) -> Waveform:
    """The latest ANALYSIS_WINDOW_S + 2 s of audio, resampled to 16 kHz (§10.3)."""
    window = int((settings.analysis_window_s + _WINDOW_MARGIN_S) * session.source_sr)
    samples = session.buf.latest(min(len(session.buf), window)).astype(np.float32) / _INT16_SCALE
    divisor = math.gcd(settings.target_sr, session.source_sr)
    up, down = settings.target_sr // divisor, session.source_sr // divisor
    if up != 1 or down != 1:
        samples = resample_poly(samples, up, down).astype(np.float32)
    return Waveform(samples=samples, sr=settings.target_sr, source_sr=session.source_sr,
                    duration_s=float(samples.size) / settings.target_sr)


def absorb_window(
    session: StreamSession, details: Details, quality: QualityReport, settings: Settings
) -> tuple[GenderAttribute, AgeBracketAttribute, LanguageAttribute]:
    """EMA aggregation (§10.3): `ema = a*p + (1-a)*ema` per attribute (a =
    WS_EMA_ALPHA, halved when degraded), then decide() on the EMA vector."""
    alpha = float(settings.ws_ema_alpha) * (0.5 if quality.label == "degraded" else 1.0)
    decided: dict[str, Any] = {}
    for attr in _ATTRS:
        probs = getattr(details, attr)
        if probs is not None and quality.label != "insufficient" and len(probs.probs):
            p = np.asarray(probs.probs, dtype=np.float64)
            session.ema[attr] = (alpha * p + (1.0 - alpha) * session.ema[attr]
                                 if attr in session.ema else p)
            session.ema_meta[attr] = probs
        meta = session.ema_meta.get(attr)
        if meta is None or quality.label == "insufficient":
            decided[attr] = _UNKNOWN_ATTRS[attr]()
            continue
        ema = AttributeProbs(meta.labels, session.ema[attr], meta.abstain_labels, meta.max_conf)
        min_conf = {"gender": settings.gender_min_conf, "age_bracket": settings.age_min_conf,
                    "language": settings.language_min_conf}[attr]
        decided[attr] = decide(ema, quality.label, min_conf, settings)
    if _QUALITY_RANK[quality.label] > _QUALITY_RANK[session.best_quality]:
        session.best_quality = quality.label
    return decided["gender"], decided["age_bracket"], decided["language"]


@dataclass(slots=True)
class _Runtime:
    """What every phase of one session needs (built by handle_analyze)."""

    websocket: WebSocket
    session: StreamSession
    predictor: Predictor
    settings: Settings
    limiter: Any
    registry: MetricsRegistry | None


async def _try_send_json(websocket: WebSocket, payload: dict[str, Any]) -> bool:
    """Send one JSON text frame; False when the client is already gone."""
    try:
        await websocket.send_text(json.dumps(payload, separators=(",", ":")))
    except Exception:
        return False
    return True


async def _close_with_error(websocket: WebSocket, code: str, message: str, close_code: int) -> None:
    """One `error` frame, then the contract close code (asyncapi sendError)."""
    await _try_send_json(websocket, {"type": "error", "code": code, "message": message,
                                     "close_code": close_code})
    await websocket.close(code=close_code, reason=code)


async def _receive_or_idle(websocket: WebSocket, settings: Settings) -> Any:
    """The next ASGI message, or WsSessionError(idle_timeout) after the timeout."""
    try:
        with anyio.fail_after(settings.ws_idle_timeout_s):
            return await websocket.receive()
    except TimeoutError:
        raise WsSessionError("idle_timeout", "No message within the idle timeout.", 1008) from None


async def _infer_and_emit(rt: _Runtime, *, kind: str) -> str:
    """Analyse the latest window, aggregate, record and send one frame: "sent",
    "skipped" (limiter busy: the hop is dropped, never queued) or "gone"."""
    try:
        if rt.limiter is not None:
            rt.limiter.acquire_nowait()
    except anyio.WouldBlock:
        return "skipped"
    rt.session.inflight = True
    started = perf_counter()
    try:
        wave = build_window(rt.session, rt.settings)
        result, details = await anyio.to_thread.run_sync(rt.predictor.analyze_wave_detailed, wave)
    finally:
        rt.session.inflight = False
        if rt.limiter is not None:
            rt.limiter.release()
    quality = result.quality or QualityReport("insufficient", (), 0, 0, None, -120, 0, None,
                                              np.empty(0, dtype=np.float32))
    session = rt.session
    attrs = absorb_window(session, details, quality, rt.settings)
    session.last_decisions, session.last_reasons = attrs, tuple(quality.reasons)
    session.seq += 1
    label = quality.label if kind == "partial" else session.best_quality
    processing_ms = int((perf_counter() - started) * 1000)
    body = AnalyzeResponse(contact_id=session.contact_id, gender=attrs[0], age_bracket=attrs[1],
                           language=attrs[2], processing_ms=processing_ms,
                           audio_quality=label)  # type: ignore[arg-type]
    if rt.registry is not None:  # numbers only, channel="ws" (LLD §15.1)
        rt.registry.record(RequestRecord(
            ts=time(), channel="ws", status=200, audio_ms=int(wave.duration_s * 1000),
            processing_ms=processing_ms, queue_wait_ms=0, stages_ms=dict(result.timings_ms),
            quality=quality.label,  # type: ignore[arg-type]
            reasons=tuple(quality.reasons), snr_db=quality.snr_db, voiced_s=quality.voiced_s,
            attrs={n: (a.prediction == "unknown", a.confidence) for n, a in zip(_ATTRS, attrs)},
            labels=({n: a.prediction for n, a in zip(_ATTRS, attrs)}
                    if rt.settings.stats_label_counts else None),
        ))
    payload = {"type": kind, "seq": session.seq,
               "audio_ms": int(round(session.total_samples * 1000.0 / session.source_sr)),
               "quality_reasons": list(quality.reasons), "result": body.model_dump()}
    log.debug("ws.%s", kind, extra={"duration_s": wave.duration_s, "audio_quality": label})
    return "sent" if await _try_send_json(rt.websocket, payload) else "gone"


async def _finish(rt: _Runtime) -> None:
    """The Finalizing state: one last inference, then `final` and close 1000 (§10.3)."""
    session = rt.session
    new_audio_s = (session.total_samples - session.samples_at_last_infer) / session.source_sr
    status = ("skipped" if new_audio_s < _MIN_FINAL_AUDIO_S or session.inflight
              else await _infer_and_emit(rt, kind="final"))
    if status != "sent":  # no new audio, the limiter is busy, or the client is gone
        session.seq += 1
        last = session.last_decisions or (GenderAttribute(), AgeBracketAttribute(),
                                          LanguageAttribute())
        body = AnalyzeResponse(contact_id=session.contact_id, gender=last[0], age_bracket=last[1],
                              language=last[2], processing_ms=0,
                              audio_quality=session.best_quality)
        payload = {"type": "final", "seq": session.seq,
                   "audio_ms": int(round(session.total_samples * 1000.0 / session.source_sr)),
                   "quality_reasons": list(session.last_reasons), "result": body.model_dump()}
        await _try_send_json(rt.websocket, payload)
    await rt.websocket.close(code=1000)


async def _stream(rt: _Runtime, *, hop_samples: float, max_samples: int) -> str:
    """The Streaming state: intake frames, hop inferences, end on stop/disconnect."""
    session = rt.session
    while True:
        message = await _receive_or_idle(rt.websocket, rt.settings)
        if message["type"] == "websocket.disconnect":
            await _finish(rt)
            return "client_gone"
        if message["type"] != "websocket.receive":
            continue  # unknown control message
        if message.get("bytes") is None:
            text = message.get("text")
            try:
                stop = isinstance(text, str) and json.loads(text) == {"type": "stop"}
            except json.JSONDecodeError:
                stop = False
            if not stop:
                raise WsSessionError("bad_message", "Only `stop` is valid during streaming.", 1008)
            await _finish(rt)
            return "stopped"
        ingest_frame(session, message["bytes"], max_samples=max_samples)
        new_samples = session.total_samples - session.samples_at_last_infer
        if session.inflight or new_samples < hop_samples:
            continue
        status = await _infer_and_emit(rt, kind="partial")
        if status == "skipped":
            continue
        session.samples_at_last_infer = session.total_samples
        if status == "gone":
            await _finish(rt)  # the client vanished mid-hop
            return "client_gone"


async def handle_analyze(
    websocket: WebSocket, *, predictor: Predictor, settings: Settings,
    limiter: Any | None = None, registry: MetricsRegistry | None = None,
) -> None:
    """WS /ws/analyze: the state machine (LLD §10.1–§10.3). `limiter` is the
    shared CapacityLimiter; `registry` counts sessions and ws records."""
    await websocket.accept()
    session: StreamSession | None = None
    reason = "client_gone"
    opened = monotonic()
    with bind_request_id(uuid.uuid4().hex):
        try:
            message = await _receive_or_idle(websocket, settings)
            if message["type"] == "websocket.disconnect":
                return  # disconnected before start: nothing to report
            text = message.get("text")
            if message["type"] != "websocket.receive" or text is None:
                raise WsSessionError("bad_start", "Expected a JSON `start` text frame.", 1008)
            try:
                source_sr, contact_id = parse_start(json.loads(text))
            except json.JSONDecodeError:
                raise WsSessionError("bad_start", "Not valid JSON.", 1008) from None
            if not predictor.ready:
                raise WsSessionError("model_loading", "Models still loading.", 1013)
            session = StreamSession(session_id=str(uuid.uuid4()),
                                    contact_id=str(contact_id or uuid.uuid4()), source_sr=source_sr,
                                    buf=RingBuffer(int(settings.ws_buffer_s * source_sr)))
            if registry is not None:
                registry.record_ws_session()
            log.info("ws.open", extra={"source_sr": source_sr})
            ready = {"type": "ready", "session_id": session.session_id,
                     "contact_id": session.contact_id, "sample_rate": source_sr,
                     "hop_ms": int(round(settings.ws_hop_s * 1000)),
                     "max_session_s": max(1, int(round(settings.ws_max_session_s)))}
            if not await _try_send_json(websocket, ready):
                return
            rt = _Runtime(websocket, session, predictor, settings, limiter, registry)
            reason = await _stream(rt, hop_samples=settings.ws_hop_s * source_sr,
                                   max_samples=int(settings.ws_max_session_s * source_sr))
        except WsSessionError as exc:
            reason = exc.code
            log.info("ws.error", extra={"reason": exc.code})
            with contextlib.suppress(Exception):
                await _close_with_error(websocket, exc.code, exc.message, exc.close_code)
        except Exception:
            reason = "internal"
            log.exception("ws.error", extra={"reason": "internal"})
            with contextlib.suppress(Exception):
                await _close_with_error(websocket, "internal", "Unexpected server error.", 1011)
        finally:
            if session is not None:
                session.release()
            log.info("ws.close", extra={"reason": reason,
                                        "duration_s": round(monotonic() - opened, 3)})
