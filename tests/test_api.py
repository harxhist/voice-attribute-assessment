"""API tests with a fake predictor — no model weights needed.

TC-API1..TC-API11 and TC-PR1 in docs/TEST_PLAN.md, plus `analyze.done`
(LLD §14) and the 404 problem mapping (LLD §9.4).
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from starlette.requests import Request

from app.config import Settings
from app.errors import ProblemError
from app.main import create_app, read_capped
from app.models import AgeBracketAttribute, GenderAttribute, LanguageAttribute
from app.observability import JsonLogFormatter, bind_request_id
from app.types import AnalysisResult, QualityReport
from tests.contract import validate_component

REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
PROBLEM = "#/components/schemas/Problem"
ANALYZE = "#/components/schemas/AnalyzeResponse"
READINESS = "#/components/schemas/Readiness"


def make_quality(
    label: str = "good",
    reasons: tuple[str, ...] = (),
    duration_s: float = 5.0,
    voiced_s: float = 4.0,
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
        speech=np.zeros(16000, dtype=np.float32),
    )


def make_result(
    quality: QualityReport,
    *,
    gender: tuple[str, float] = ("female", 0.94),
    age: tuple[str, float] = ("31-45", 0.56),
    language: tuple[str, float] = ("en", 0.88),
    timings: dict[str, int] | None = None,
) -> AnalysisResult:
    return AnalysisResult(
        gender=GenderAttribute(prediction=gender[0], confidence=gender[1]),  # type: ignore[arg-type]
        age_bracket=AgeBracketAttribute(prediction=age[0], confidence=age[1]),  # type: ignore[arg-type]
        language=LanguageAttribute(prediction=language[0], confidence=language[1]),
        quality=quality,
        timings_ms=dict(
            timings or {"decode": 5, "preprocess": 1, "quality": 2, "age_gender": 10, "language": 8}
        ),
    )


def all_unknown_result(reasons: tuple[str, ...] = ("decode_error",)) -> AnalysisResult:
    """What Predictor.analyze returns for undecodable bytes (LLD §9.1)."""
    return AnalysisResult.all_unknown(
        make_quality("insufficient", reasons, duration_s=0.0, voiced_s=0.0, snr_db=None),
        {"decode": 1},
    )


class FakePredictor:
    """Same surface as Predictor (LLD §9.1); never touches model weights."""

    def __init__(
        self,
        result: AnalysisResult | None = None,
        *,
        delay_s: float = 0.0,
        raises: bool = False,
        auto_ready: bool = True,
    ) -> None:
        self.result = result or make_result(make_quality())
        self.delay_s = delay_s
        self.raises = raises
        self.auto_ready = auto_ready
        self.ready = False
        self.load_ms: dict[str, int] = {}
        self.estimator_errors = 0
        self.estimator_timeouts = 0
        self.closed = False
        self.calls = 0

    def load(self) -> None:
        if self.auto_ready:
            self.ready = True
            self.load_ms = {"vad": 40, "age_gender": 6200, "language": 2100}

    def analyze(self, raw: bytes) -> AnalysisResult:
        self.calls += 1
        if self.raises:
            raise RuntimeError("boom: simulated predictor failure")
        if self.delay_s:
            time.sleep(self.delay_s)
        return self.result

    def close(self) -> None:
        self.closed = True


def _post_audio(client: TestClient, data: bytes = b"fake-audio-bytes",
                headers: dict[str, str] | None = None, **form: Any) -> Any:
    return client.post(
        "/analyze",
        files={"audio": ("clip.wav", data, "audio/wav")},
        data=form or None,
        headers=headers,
    )


def test_tc_api1_healthz() -> None:
    with TestClient(create_app(Settings(), FakePredictor())) as client:
        res = client.get("/healthz")
    assert res.status_code == 200
    assert res.json() == {"ok": True}


def test_tc_api2_readyz_before_and_after_ready() -> None:
    fake = FakePredictor(auto_ready=False)
    with TestClient(create_app(Settings(), fake)) as client:
        res = client.get("/readyz")
        assert res.status_code == 503
        body = res.json()
        assert body["type"] == "urn:vai:problem:model-loading"
        assert res.headers["Retry-After"] == "5"
        assert res.headers["content-type"].startswith("application/problem+json")
        validate_component(PROBLEM, body)

        fake.ready = True
        fake.load_ms = {"vad": 40, "age_gender": 6200, "language": 2100}
        res = client.get("/readyz")
        assert res.status_code == 200
        body = res.json()
        assert body["ready"] is True
        assert set(body["models"]) == {"vad", "age_gender", "language"}
        validate_component(READINESS, body)


def test_tc_api3_valid_upload_returns_contract_with_headers() -> None:
    with TestClient(create_app(Settings(), FakePredictor())) as client:
        res = _post_audio(
            client, contact_id="3f1d2c9e-8a4b-4f61-9c2e-7d5b0a1e6f42"
        )
    assert res.status_code == 200
    body = res.json()
    assert body["contact_id"] == "3f1d2c9e-8a4b-4f61-9c2e-7d5b0a1e6f42"
    assert body["gender"]["prediction"] == "female"
    assert body["audio_quality"] == "good"
    assert REQUEST_ID_RE.fullmatch(res.headers["x-request-id"])
    server_timing = res.headers["server-timing"]
    assert "decode;dur=" in server_timing
    assert server_timing.split(", ")[-1].startswith("total;dur=")
    validate_component(ANALYZE, body)


def test_tc_api4_corrupt_upload_is_200_insufficient_all_unknown() -> None:
    fake = FakePredictor(result=all_unknown_result())
    with TestClient(create_app(Settings(), fake)) as client:
        res = _post_audio(client, data=b"\x00\x01\xffnot-really-audio")
    assert res.status_code == 200
    body = res.json()
    assert body["audio_quality"] == "insufficient"
    for attr in ("gender", "age_bracket", "language"):
        assert body[attr]["prediction"] == "unknown"
        assert body[attr]["confidence"] == 0.0
    validate_component(ANALYZE, body)


def test_tc_api5_missing_audio_is_422_problem() -> None:
    with TestClient(create_app(Settings(), FakePredictor())) as client:
        res = client.post("/analyze", data={"contact_id": str(uuid.uuid4())})
    assert res.status_code == 422
    body = res.json()
    assert body["type"] == "urn:vai:problem:validation-error"
    assert body["status"] == 422
    assert body["request_id"]
    assert {"loc", "msg"} <= set(body["errors"][0])
    assert "audio" in body["errors"][0]["loc"]
    assert res.headers["content-type"].startswith("application/problem+json")
    validate_component(PROBLEM, body)


def test_tc_api6_oversize_body_is_413_problem() -> None:
    fake = FakePredictor()
    settings = Settings(max_upload_mb=1)
    with TestClient(create_app(settings, fake)) as client:
        res = _post_audio(client, data=b"x" * (1024 * 1024 + 64))
    assert res.status_code == 413
    body = res.json()
    assert body["type"] == "urn:vai:problem:payload-too-large"
    assert body["detail"] == "Upload exceeds 1 MB."
    assert fake.calls == 0  # rejected before decode
    validate_component(PROBLEM, body)


def test_tc_api7_contact_id_echoed_invalid_and_generated() -> None:
    with TestClient(create_app(Settings(), FakePredictor())) as client:
        given = "3f1d2c9e-8a4b-4f61-9c2e-7d5b0a1e6f42"
        assert _post_audio(client, contact_id=given).json()["contact_id"] == given

        res = _post_audio(client, contact_id="not-a-uuid")
        assert res.status_code == 422
        body = res.json()
        assert body["type"] == "urn:vai:problem:validation-error"
        assert "contact_id" in body["errors"][0]["loc"]
        validate_component(PROBLEM, body)

        generated = _post_audio(client).json()["contact_id"]
    assert uuid.UUID(generated).version == 4


def test_tc_api8_limiter_saturated_returns_503_overloaded() -> None:
    fake = FakePredictor(delay_s=1.0)
    settings = Settings(max_concurrency=1, queue_timeout_ms=100)
    slow_status: list[int] = []
    with TestClient(create_app(settings, fake)) as client:
        worker = threading.Thread(
            target=lambda: slow_status.append(
                client.post(
                    "/analyze",
                    files={"audio": ("a.wav", b"slow-audio", "audio/wav")},
                ).status_code
            )
        )
        worker.start()
        time.sleep(0.3)  # the first request now holds the only permit
        res = _post_audio(client)
        worker.join(timeout=10)
    assert res.status_code == 503
    body = res.json()
    assert body["type"] == "urn:vai:problem:overloaded"
    assert res.headers["Retry-After"] == "1"
    validate_component(PROBLEM, body)
    assert slow_status == [200]  # the first request finished normally


def test_tc_api9_request_id_echoed_or_replaced() -> None:
    with TestClient(create_app(Settings(), FakePredictor())) as client:
        res = _post_audio(client, headers={"X-Request-ID": "req-abc.01_2"})
        assert res.headers["x-request-id"] == "req-abc.01_2"

        malicious = "bad id <script>alert(1)</script>!!"
        res = _post_audio(client, headers={"X-Request-ID": malicious})
        assert res.headers["x-request-id"] != malicious
        assert REQUEST_ID_RE.fullmatch(res.headers["x-request-id"])

        too_long = "a" * 100
        res = _post_audio(client, headers={"X-Request-ID": too_long})
        assert res.headers["x-request-id"] != too_long
        assert REQUEST_ID_RE.fullmatch(res.headers["x-request-id"])


def test_tc_api10_not_ready_returns_503_model_loading() -> None:
    fake = FakePredictor(auto_ready=False)
    with TestClient(create_app(Settings(), fake)) as client:
        res = _post_audio(client)
    assert res.status_code == 503
    body = res.json()
    assert body["type"] == "urn:vai:problem:model-loading"
    assert res.headers["Retry-After"] == "5"
    assert fake.calls == 0
    validate_component(PROBLEM, body)


def test_tc_api11_pipeline_exception_is_500_internal_problem() -> None:
    fake = FakePredictor(raises=True)
    with TestClient(
        create_app(Settings(), fake), raise_server_exceptions=False
    ) as client:
        res = _post_audio(client)
    assert res.status_code == 500
    body = res.json()
    assert body["type"] == "urn:vai:problem:internal"
    assert body["status"] == 500
    assert res.headers["x-request-id"] == body["request_id"]
    text = json.dumps(body)
    assert "Traceback" not in text
    assert "boom" not in text  # the exception never reaches the client
    validate_component(PROBLEM, body)


def test_unknown_route_is_problem_not_found() -> None:
    with TestClient(create_app(Settings(), FakePredictor())) as client:
        res = client.get("/no-such-route")
    assert res.status_code == 404
    body = res.json()
    assert body["type"] == "urn:vai:problem:not-found"
    assert body["status"] == 404
    validate_component(PROBLEM, body)


def test_analyze_done_log_event_and_no_pii(caplog: Any) -> None:
    payload = b"fake-audio-bytes"
    with TestClient(create_app(Settings(), FakePredictor())) as client:
        with caplog.at_level(logging.INFO):
            res = _post_audio(client, data=payload)
    assert res.status_code == 200
    record = next(r for r in caplog.records if r.getMessage() == "analyze.done")
    extra = record.__dict__
    assert extra["status"] == 200
    assert extra["bytes"] == len(payload)
    assert extra["audio_quality"] == "good"
    assert extra["voiced_s"] == 4.0
    assert "total" in extra["timings_ms"]

    with bind_request_id(res.headers["x-request-id"]):
        line = JsonLogFormatter().format(record)
    data = json.loads(line)
    assert data["event"] == "analyze.done"
    assert data["request_id"] == res.headers["x-request-id"]
    assert data["level"] == "INFO"
    assert data["ts"].endswith("Z")
    # Privacy (PRIVACY §4): no audio, no file names, no labels by default,
    # and nothing outside the documented field allow-list.
    assert "clip.wav" not in line
    assert "fake-audio-bytes" not in line
    assert "predictions" not in data
    assert set(data) <= {
        "ts", "level", "event", "request_id", "status", "bytes",
        "duration_s", "voiced_s", "snr_db", "audio_quality", "timings_ms",
    }


def test_read_capped_chunk_path_enforces_cap_without_content_length() -> None:
    """A lying (absent) Content-Length is still capped chunk by chunk."""

    class FakeUpload:
        closed = False

        def __init__(self, chunks: list[bytes]) -> None:
            self._chunks = list(chunks)

        async def read(self, n: int = -1) -> bytes:
            return self._chunks.pop(0) if self._chunks else b""

        async def close(self) -> None:
            self.closed = True

    async def scenario() -> ProblemError | None:
        upload = FakeUpload([b"x" * 65536, b"y" * 65536])  # 128 KiB in 64 KiB chunks
        scope = {"type": "http", "method": "POST", "headers": [],
                 "path": "/analyze", "query_string": b""}
        try:
            await read_capped(Request(scope), upload, cap=65537)  # type: ignore[arg-type]
        except ProblemError as exc:
            assert upload.closed is True
            return exc
        return None

    problem = asyncio.run(scenario())
    assert problem is not None
    assert problem.status == 413
    assert problem.type_suffix == "payload-too-large"


def test_tc_pr1_3mb_upload_writes_no_files(synth_voice: Any, encode: Any) -> None:
    """Uploads stay in RAM: nothing new in the temp dir or the CWD."""

    def snapshot() -> set[Path]:
        seen: set[Path] = set()
        for root in (Path(tempfile.gettempdir()), Path.cwd()):
            seen.update(p for p in root.iterdir() if p.is_file())
        return seen

    before = snapshot()
    wave = synth_voice(seconds=32.8, sr=48000)
    payload = encode(wave, 48000, "wav")
    assert len(payload) >= 3 * 1024 * 1024  # ~3 MB, under the 10 MB cap
    with TestClient(create_app(Settings(), FakePredictor())) as client:
        res = client.post(
            "/analyze", files={"audio": ("clip.wav", payload, "audio/wav")}
        )
    assert res.status_code == 200
    assert snapshot() == before
