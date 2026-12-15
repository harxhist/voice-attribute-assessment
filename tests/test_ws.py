"""WS /ws/analyze tests (TC-W1..TC-W6) with a fake predictor — no weights.

Every server message validates against docs/contract/asyncapi.yaml, and
each `result` inside a `partial`/`final` also validates against the
openapi.yaml AnalyzeResponse schema. Close codes follow the contract:
1000 after `final`, 1008 for policy violations (bad_start, bad_message,
session_too_long, idle_timeout), 1003 unsupported_encoding, 1013
model_loading, 1011 internal.
"""

from __future__ import annotations

import threading
import time
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any

import anyio
import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012
from starlette.websockets import WebSocketDisconnect

from app.config import Settings
from app.inference import Details
from app.main import create_app
from app.models import AgeBracketAttribute, GenderAttribute, LanguageAttribute
from app.streaming import (
    RingBuffer,
    StreamSession,
    WsSessionError,
    absorb_window,
    build_window,
    ingest_frame,
    parse_start,
    split_pcm16_le,
)
from app.types import AnalysisResult, AttributeProbs, QualityReport
from tests.contract import CONTRACT_URI, contract_document, validate_component

SR = 16_000
START = {"type": "start", "sample_rate": SR, "encoding": "pcm_s16le", "channels": 1}
GENDER_LABELS = ("female", "male", "child")
AGE_LABELS = ("18-30", "31-45", "46-60", "60+", "child")
LANG_LABELS = ("en", "hi", "fr")
ANALYZE_RESPONSE = "#/components/schemas/AnalyzeResponse"

# ------------------------------------------------------------ asyncapi validation

_ASYNC_PATH = Path(__file__).resolve().parent.parent / "docs" / "contract" / "asyncapi.yaml"
_ASYNC_URI = "urn:vai:asyncapi"


def _rewrite_refs(node: Any) -> None:
    """Point './openapi.yaml#...' refs at the registered OpenAPI document."""
    if isinstance(node, dict):
        for key, value in node.items():
            if isinstance(value, str) and value.startswith("./openapi.yaml#"):
                node[key] = CONTRACT_URI + value[len("./openapi.yaml") :]
            else:
                _rewrite_refs(value)
    elif isinstance(node, list):
        for item in node:
            _rewrite_refs(item)


@lru_cache(maxsize=1)
def _validators() -> dict[str, Draft202012Validator]:
    with _ASYNC_PATH.open("r", encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    _rewrite_refs(doc)
    registry = (
        Registry()
        .with_resource(_ASYNC_URI, Resource.from_contents(doc, default_specification=DRAFT202012))
        .with_resource(
            CONTRACT_URI,
            Resource.from_contents(contract_document(), default_specification=DRAFT202012),
        )
    )
    names = ("StartPayload", "ReadyPayload", "ResultPayload", "ErrorPayload")
    return {
        name: Draft202012Validator(
            {"$ref": f"{_ASYNC_URI}#/components/schemas/{name}"}, registry=registry
        )
        for name in names
    }


def assert_asyncapi(name: str, payload: Any) -> None:
    _validators()[name].validate(payload)


def assert_result_payload(payload: Any) -> None:
    assert_asyncapi("ResultPayload", payload)
    validate_component(ANALYZE_RESPONSE, payload["result"])


# ------------------------------------------------------------ fakes and helpers


def _quality(
    label: str = "good",
    reasons: tuple[str, ...] = (),
    *,
    duration_s: float = 1.0,
    voiced_s: float = 1.0,
    snr_db: float | None = 20.0,
) -> QualityReport:
    return QualityReport(
        label=label,  # type: ignore[arg-type]
        reasons=reasons,
        duration_s=duration_s,
        voiced_s=voiced_s,
        snr_db=snr_db,
        level_dbfs=-18.0,
        clip_ratio=0.0,
        bandwidth_hz=8000.0,
        speech=np.zeros(1600, dtype=np.float32),
    )


def _probs(
    labels: tuple[str, ...], values: list[float], abstain: set[str] = frozenset()
) -> AttributeProbs:
    return AttributeProbs(
        labels=labels,
        probs=np.asarray(values, dtype=np.float64),
        abstain_labels=frozenset(abstain),
    )


class FakeStreamPredictor:
    """The Predictor surface streaming needs (LLD §9.1); no model weights.

    Window 1 comes back `insufficient` (the "listening…" phase); later
    windows are `good` with slowly-varying gender probabilities so the
    EMA has something to blend. Thread-safe: inferences run in workers.
    """

    def __init__(self, *, delay_s: float = 0.0, auto_ready: bool = True) -> None:
        self.ready = False
        self.auto_ready = auto_ready
        self.delay_s = delay_s
        self.calls = 0
        self.inflight = 0
        self.max_inflight = 0
        self.windows: list[float] = []
        self._lock = threading.Lock()

    def load(self) -> None:
        if self.auto_ready:
            self.ready = True

    def close(self) -> None:
        pass

    def analyze_wave_detailed(self, w: Any) -> tuple[AnalysisResult, Details]:
        with self._lock:
            self.calls += 1
            self.inflight += 1
            self.max_inflight = max(self.max_inflight, self.inflight)
            self.windows.append(w.duration_s)
        try:
            if self.delay_s:
                time.sleep(self.delay_s)
            if self.calls == 1:
                quality = _quality(
                    "insufficient", ("short_speech",), duration_s=w.duration_s, voiced_s=0.2
                )
                details = Details()
            else:
                female = 0.55 + min(0.40, 0.05 * self.calls)
                quality = _quality("good", duration_s=w.duration_s, voiced_s=w.duration_s)
                details = Details(
                    gender=_probs(GENDER_LABELS, [female, 0.99 - female, 0.01], {"child"}),
                    age_bracket=_probs(AGE_LABELS, [0.1, 0.8, 0.08, 0.01, 0.01], {"child"}),
                    language=_probs(LANG_LABELS, [0.9, 0.08, 0.02]),
                    age_years=38.0,
                )
            result = AnalysisResult(
                gender=GenderAttribute(),
                age_bracket=AgeBracketAttribute(),
                language=LanguageAttribute(),
                quality=quality,
                timings_ms={
                    "preprocess": 1,
                    "quality": 2,
                    "age_gender": 3,
                    "language": 2,
                    "policy": 1,
                },
            )
            return result, details
        finally:
            with self._lock:
                self.inflight -= 1


def _pcm(seconds: float, *, sr: int = SR) -> bytes:
    n = int(round(seconds * sr))
    return (np.arange(n, dtype=np.int16) % 1000).tobytes()


def _frames(data: bytes, *, frame_ms: int = 100, sr: int = SR) -> list[bytes]:
    size = int(sr * frame_ms / 1000) * 2
    return [data[offset : offset + size] for offset in range(0, len(data), size)]


def _session(sr: int = SR) -> StreamSession:
    return StreamSession(
        session_id=str(uuid.uuid4()),
        contact_id=str(uuid.uuid4()),
        source_sr=sr,
        buf=RingBuffer(sr * 15),
    )


# ------------------------------------------------------------ TC-W1 happy path


def test_tc_w1_happy_path() -> None:
    fake = FakeStreamPredictor()
    with TestClient(create_app(Settings(), fake)) as client:
        with client.websocket_connect("/ws/analyze") as ws:
            ws.send_json(START)
            assert_asyncapi("StartPayload", START)
            ready = ws.receive_json()
            assert_asyncapi("ReadyPayload", ready)
            assert ready["type"] == "ready"
            assert ready["sample_rate"] == SR
            assert ready["hop_ms"] == 1000
            assert ready["max_session_s"] == 120
            uuid.UUID(ready["session_id"])
            uuid.UUID(ready["contact_id"])

            for frame in _frames(_pcm(4.0)):
                ws.send_bytes(frame)
            ws.send_json({"type": "stop"})

            partials = [ws.receive_json() for _ in range(4)]
            for index, partial in enumerate(partials, start=1):
                assert_result_payload(partial)
                assert partial["type"] == "partial"
                assert partial["seq"] == index
                assert partial["audio_ms"] == 1000 * index
            first = partials[0]
            assert first["quality_reasons"] == ["short_speech"]
            assert first["result"]["audio_quality"] == "insufficient"
            for name in ("gender", "age_bracket", "language"):
                assert first["result"][name] == {"prediction": "unknown", "confidence": 0.0}
            for partial in partials[1:]:
                assert partial["result"]["audio_quality"] == "good"
                assert partial["result"]["gender"]["prediction"] == "female"

            final = ws.receive_json()
            assert_result_payload(final)
            assert final["type"] == "final"
            assert final["seq"] == partials[-1]["seq"] + 1
            assert final["audio_ms"] == 4000
            assert final["result"]["audio_quality"] == "good"  # best seen
            assert final["result"]["gender"]["prediction"] == "female"

            with pytest.raises(WebSocketDisconnect) as exc:
                ws.receive_json()
            assert exc.value.code == 1000

        limiter = client.app.state.limiter
        assert limiter.available_tokens == limiter.total_tokens  # always released
        stats = client.get("/stats").json()
        assert stats["counters"]["ws_sessions"] == 1
        assert stats["window"] == 4  # one numbers-only record per inference
    assert fake.calls == 4  # 4 hops; the stop carried no new audio


# ------------------------------------------------------------ TC-W2 bad start


def test_tc_w2_bad_start() -> None:
    fake = FakeStreamPredictor()
    with TestClient(create_app(Settings(), fake)) as client:
        with client.websocket_connect("/ws/analyze") as ws:
            ws.send_json({"type": "start", "sample_rate": 11025, "encoding": "pcm_s16le"})
            error = ws.receive_json()
            assert_asyncapi("ErrorPayload", error)
            assert error["code"] == "bad_start"
            assert error["close_code"] == 1008
            with pytest.raises(WebSocketDisconnect) as exc:
                ws.receive_json()
            assert exc.value.code == 1008
            assert exc.value.reason == "bad_start"
    assert fake.calls == 0


def test_first_frame_binary_is_bad_start() -> None:
    fake = FakeStreamPredictor()
    with TestClient(create_app(Settings(), fake)) as client:
        with client.websocket_connect("/ws/analyze") as ws:
            ws.send_bytes(_pcm(0.1))
            error = ws.receive_json()
            assert_asyncapi("ErrorPayload", error)
            assert error["code"] == "bad_start"
            with pytest.raises(WebSocketDisconnect) as exc:
                ws.receive_json()
            assert exc.value.code == 1008


def test_unsupported_encoding_closes_1003() -> None:
    with TestClient(create_app(Settings(), FakeStreamPredictor())) as client:
        with client.websocket_connect("/ws/analyze") as ws:
            ws.send_json({"type": "start", "sample_rate": 48000, "encoding": "opus"})
            error = ws.receive_json()
            assert_asyncapi("ErrorPayload", error)
            assert error["code"] == "unsupported_encoding"
            assert error["close_code"] == 1003
            with pytest.raises(WebSocketDisconnect) as exc:
                ws.receive_json()
            assert exc.value.code == 1003
            assert exc.value.reason == "unsupported_encoding"


@pytest.mark.parametrize(
    ("payload", "code", "close_code"),
    [
        ({"type": "start", "sample_rate": 44100, "encoding": "pcm_s16le", "channels": 2}, "bad_start", 1008),
        ({"type": "start", "encoding": "pcm_s16le"}, "bad_start", 1008),
        ({"type": "stop"}, "bad_start", 1008),
        ({"type": "start", "sample_rate": 16000, "encoding": "pcm_s16le", "extra": 1}, "bad_start", 1008),
        ({"type": "start", "sample_rate": 16000, "encoding": "pcm_s16le", "contact_id": "nope"}, "bad_start", 1008),
        ({"type": "start", "sample_rate": 16000, "encoding": "webm_opus"}, "unsupported_encoding", 1003),
    ],
)
def test_parse_start_matrix(payload: dict[str, Any], code: str, close_code: int) -> None:
    with pytest.raises(WsSessionError) as exc:
        parse_start(payload)
    assert exc.value.code == code
    assert exc.value.close_code == close_code


def test_parse_start_accepts_contract_example() -> None:
    assert parse_start(START) == (SR, None)
    contact_id = str(uuid.uuid4())
    started = {**START, "sample_rate": 48000, "contact_id": contact_id}
    assert parse_start(started) == (48000, contact_id)


# ------------------------------------------------------------ TC-W3 idle timeout


def test_tc_w3_idle_timeout() -> None:
    settings = Settings(ws_idle_timeout_s=0.25)
    with TestClient(create_app(settings, FakeStreamPredictor())) as client:
        with client.websocket_connect("/ws/analyze") as ws:
            error = ws.receive_json()  # nothing sent: the server times out
            assert_asyncapi("ErrorPayload", error)
            assert error["code"] == "idle_timeout"
            assert error["close_code"] == 1008
            with pytest.raises(WebSocketDisconnect) as exc:
                ws.receive_json()
            assert exc.value.code == 1008
            assert exc.value.reason == "idle_timeout"


# ------------------------------------------------------------ TC-W4 session cap


def test_tc_w4_session_too_long() -> None:
    settings = Settings(ws_max_session_s=1.0)
    fake = FakeStreamPredictor()
    with TestClient(create_app(settings, fake)) as client:
        with client.websocket_connect("/ws/analyze") as ws:
            ws.send_json(START)
            assert ws.receive_json()["type"] == "ready"
            for frame in _frames(_pcm(1.3)):
                ws.send_bytes(frame)
            error = None
            while error is None:  # any number of partials, then the error
                message = ws.receive_json()
                if message["type"] == "error":
                    error = message
            assert_asyncapi("ErrorPayload", error)
            assert error["code"] == "session_too_long"
            assert error["close_code"] == 1008
            with pytest.raises(WebSocketDisconnect) as exc:
                ws.receive_json()
            assert exc.value.code == 1008


# ------------------------------------------------------------ TC-W5 odd frames


def test_tc_w5_odd_frames_reassemble_exactly() -> None:
    data = (np.arange(3000, dtype=np.int16) * 251 % 7).tobytes()
    collected: list[np.ndarray] = []
    pending = b""
    for offset in range(0, len(data), 333):  # odd byte counts per frame
        samples, pending = split_pcm16_le(data[offset : offset + 333], pending)
        collected.append(samples)
    assert pending == b""
    assert b"".join(s.tobytes() for s in collected) == data

    session = _session()
    for offset in range(0, len(data), 999):
        ingest_frame(session, data[offset : offset + 999], max_samples=SR * 120)
    assert session.pending_byte == b""
    assert session.total_samples == 3000
    assert np.array_equal(session.buf.latest(3000), np.frombuffer(data, dtype="<i2"))


def test_ring_buffer_wraps_and_keeps_order() -> None:
    buf = RingBuffer(10)
    assert len(buf) == 0
    buf.extend(np.arange(7, dtype=np.int16))
    assert np.array_equal(buf.latest(7), np.arange(7, dtype=np.int16))
    buf.extend(np.arange(7, 13, dtype=np.int16))  # 13 total: keeps the last 10
    assert len(buf) == 10
    assert np.array_equal(buf.latest(10), np.arange(3, 13, dtype=np.int16))
    assert np.array_equal(buf.latest(4), np.arange(9, 13, dtype=np.int16))
    buf.extend(np.arange(20, 40, dtype=np.int16))  # one frame larger than capacity
    assert len(buf) == 10
    assert np.array_equal(buf.latest(10), np.arange(30, 40, dtype=np.int16))
    buf.clear()
    assert len(buf) == 0


def test_build_window_resamples_to_16k() -> None:
    session = _session(sr=48_000)
    session.buf.extend(np.arange(48_000, dtype=np.int16))  # 1 s at 48 kHz
    wave = build_window(session, Settings())
    assert wave.sr == SR
    assert wave.source_sr == 48_000
    assert abs(wave.duration_s - 1.0) < 0.01


# ------------------------------------------------------------ TC-W6 slow predictor


def test_tc_w6_slow_predictor_never_two_inflight() -> None:
    fake = FakeStreamPredictor(delay_s=0.15)
    with TestClient(create_app(Settings(), fake)) as client:
        with client.websocket_connect("/ws/analyze") as ws:
            ws.send_json(START)
            assert ws.receive_json()["type"] == "ready"
            for frame in _frames(_pcm(3.5)):
                ws.send_bytes(frame)
            ws.send_json({"type": "stop"})
            partials = 0
            while True:
                message = ws.receive_json()
                if message["type"] == "partial":
                    partials += 1
                    assert_result_payload(message)
                else:
                    assert_result_payload(message)
                    assert message["type"] == "final"
                    assert message["seq"] == partials + 1
                    break
            with pytest.raises(WebSocketDisconnect) as exc:
                ws.receive_json()
            assert exc.value.code == 1000
    assert fake.max_inflight == 1  # never more than one inference in flight
    assert fake.calls == 4  # 3 hops + the final inference; hops coalesced
    assert partials == 3  # 35 frames did not produce 35 inferences


# ------------------------------------------------------------ other contract paths


def test_model_loading_closes_1013() -> None:
    fake = FakeStreamPredictor(auto_ready=False)
    with TestClient(create_app(Settings(), fake)) as client:
        with client.websocket_connect("/ws/analyze") as ws:
            ws.send_json(START)
            error = ws.receive_json()
            assert_asyncapi("ErrorPayload", error)
            assert error["code"] == "model_loading"
            assert error["close_code"] == 1013
            with pytest.raises(WebSocketDisconnect) as exc:
                ws.receive_json()
            assert exc.value.code == 1013


def test_bad_message_closes_1008() -> None:
    with TestClient(create_app(Settings(), FakeStreamPredictor())) as client:
        with client.websocket_connect("/ws/analyze") as ws:
            ws.send_json(START)
            assert ws.receive_json()["type"] == "ready"
            ws.send_text('{"type": "pause"}')
            error = ws.receive_json()
            assert_asyncapi("ErrorPayload", error)
            assert error["code"] == "bad_message"
            assert error["close_code"] == 1008
            with pytest.raises(WebSocketDisconnect) as exc:
                ws.receive_json()
            assert exc.value.code == 1008
            assert exc.value.reason == "bad_message"


def test_stop_with_no_audio_sends_unknown_final() -> None:
    fake = FakeStreamPredictor()
    with TestClient(create_app(Settings(), fake)) as client:
        with client.websocket_connect("/ws/analyze") as ws:
            ws.send_json(START)
            assert ws.receive_json()["type"] == "ready"
            ws.send_json({"type": "stop"})
            final = ws.receive_json()
            assert_result_payload(final)
            assert final["type"] == "final"
            assert final["seq"] == 1
            assert final["audio_ms"] == 0
            assert final["quality_reasons"] == []
            assert final["result"]["audio_quality"] == "insufficient"
            for name in ("gender", "age_bracket", "language"):
                assert final["result"][name] == {"prediction": "unknown", "confidence": 0.0}
            with pytest.raises(WebSocketDisconnect) as exc:
                ws.receive_json()
            assert exc.value.code == 1000
    assert fake.calls == 0


def test_final_inference_after_client_disconnect() -> None:
    fake = FakeStreamPredictor()
    with TestClient(create_app(Settings(), fake)) as client:
        with client.websocket_connect("/ws/analyze") as ws:
            ws.send_json(START)
            assert ws.receive_json()["type"] == "ready"
            for frame in _frames(_pcm(1.5)):
                ws.send_bytes(frame)
            ws.close(1000)  # hang up mid-call
            partials = 0
            while True:  # the hop partial was queued before the server saw it
                message = ws.receive_json()
                if message["type"] == "partial":
                    partials += 1
                else:
                    final = message
                    break
            assert_result_payload(final)
            assert final["type"] == "final"
            assert partials == 1
            assert final["seq"] == 2  # partial 1 (hop) + 1
            assert final["audio_ms"] == 1500
            assert final["result"]["audio_quality"] == "good"
            with pytest.raises(WebSocketDisconnect) as exc:
                ws.receive_json()
            assert exc.value.code == 1000
    assert fake.calls == 2  # the 1.0 s hop plus the 0.5 s tail final


class BusyLimiter:
    """Duck-typed CapacityLimiter that is always busy."""

    def acquire_nowait(self) -> None:
        raise anyio.WouldBlock()

    def release(self) -> None:
        pass  # never acquired


def test_hops_skipped_when_shared_limiter_busy() -> None:
    fake = FakeStreamPredictor()
    with TestClient(create_app(Settings(), fake)) as client:
        client.app.state.limiter = BusyLimiter()  # pretend REST holds it all
        with client.websocket_connect("/ws/analyze") as ws:
            ws.send_json(START)
            assert ws.receive_json()["type"] == "ready"
            for frame in _frames(_pcm(4.0)):
                ws.send_bytes(frame)
            ws.send_json({"type": "stop"})
            final = ws.receive_json()  # no partials were ever emitted
            assert_result_payload(final)
            assert final["type"] == "final"
            assert final["seq"] == 1
            assert final["result"]["audio_quality"] == "insufficient"
            for name in ("gender", "age_bracket", "language"):
                assert final["result"][name] == {"prediction": "unknown", "confidence": 0.0}
            with pytest.raises(WebSocketDisconnect) as exc:
                ws.receive_json()
            assert exc.value.code == 1000
    assert fake.calls == 0  # every hop was skipped, never queued


# ------------------------------------------------------------ EMA unit tests


def test_absorb_window_ema_math() -> None:
    settings = Settings()
    session = _session()
    good = _quality("good", duration_s=2.0)
    d1 = Details(gender=_probs(GENDER_LABELS, [0.80, 0.19, 0.01], {"child"}))
    g1, a1, l1 = absorb_window(session, d1, good, settings)
    assert (g1.prediction, g1.confidence) == ("female", 0.8)
    assert a1.prediction == "unknown" and l1.prediction == "unknown"

    d2 = Details(gender=_probs(GENDER_LABELS, [0.60, 0.39, 0.01], {"child"}))
    g2, _, _ = absorb_window(session, d2, good, settings)
    assert abs(session.ema["gender"][0] - 0.70) < 1e-9  # 0.5*0.60 + 0.5*0.80
    assert (g2.prediction, g2.confidence) == ("female", 0.7)

    degraded = _quality("degraded", duration_s=1.5, voiced_s=1.5)
    d3 = Details(gender=_probs(GENDER_LABELS, [0.40, 0.59, 0.01], {"child"}))
    g3, _, _ = absorb_window(session, d3, degraded, settings)
    assert abs(session.ema["gender"][0] - 0.625) < 1e-9  # alpha halved: 0.25*0.40 + 0.75*0.70
    assert (g3.prediction, g3.confidence) == ("unknown", 0.0)  # 0.625*0.8 < 0.60

    before = session.ema["gender"].copy()
    insufficient = _quality("insufficient", ("silence",), duration_s=1.0, voiced_s=0.0)
    g4, _, _ = absorb_window(session, Details(), insufficient, settings)
    assert np.array_equal(session.ema["gender"], before)  # untouched
    assert (g4.prediction, g4.confidence) == ("unknown", 0.0)
    assert session.best_quality == "good"  # best label seen, degraded did not lower it
