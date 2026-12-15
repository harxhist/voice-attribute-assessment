"""Metrics registry and routes (LLD §15, ADR-0011): TC-M1, TC-M2, TC-M3,
the route part of TC-M5, TC-M7, TC-M8 and TC-PR2.

Runs without model weights: a fake predictor with the LLD §9.1 surface
drives the app, and every snapshot is validated against the `Stats`
component of docs/contract/openapi.yaml.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.metrics import MetricsRegistry, RequestRecord
from app.observability import JsonLogFormatter
from tests.contract import validate_component
from tests.test_api import (
    FakePredictor,
    _post_audio,
    all_unknown_result,
    make_quality,
    make_result,
)

STATS = "#/components/schemas/Stats"
PROBLEM = "#/components/schemas/Problem"
BENCH = "#/components/schemas/BenchReport"

# PRIVACY.md §4 logging allow-list (ts/level/event/request_id plus extras).
_LOG_FIELDS = {
    "ts",
    "level",
    "event",
    "request_id",
    "status",
    "bytes",
    "container",
    "source_sr",
    "duration_s",
    "voiced_s",
    "snr_db",
    "audio_quality",
    "quality_reasons",
    "timings_ms",
    "estimator",
    "error_type",
    "load_ms",
    "reason",
}

EMPTY_PERCENTILES = {"n": 0, "p50": None, "p95": None, "p99": None, "max": None}


def _good_result() -> Any:
    return make_result(make_quality("good"))


def _degraded_result() -> Any:
    return make_result(
        make_quality("degraded", reasons=("low_snr",), snr_db=7.0, voiced_s=1.5),
        gender=("male", 0.71),
        age=("unknown", 0.0),
        language=("hi", 0.52),
    )


class CyclingFakePredictor(FakePredictor):
    """Returns the given results in a fixed cycle (mixed-quality traffic)."""

    def __init__(self, results: list[Any]) -> None:
        super().__init__(result=results[0])
        self._results = list(results)
        self._next = 0

    def analyze(self, raw: bytes) -> Any:
        self.calls += 1
        result = self._results[self._next % len(self._results)]
        self._next += 1
        return result


def _record(processing_ms: int, audio_ms: int = 0) -> RequestRecord:
    return RequestRecord(
        ts=time.time(),
        channel="rest",
        status=200,
        audio_ms=audio_ms,
        processing_ms=processing_ms,
        queue_wait_ms=0,
        stages_ms={},
        quality="good",
        reasons=(),
        snr_db=None,
        voiced_s=0.0,
        attrs={"gender": (False, 0.9)},
    )


# --------------------------------------------------------------------- TC-M1


def test_tc_m1_stats_validate_before_any_request() -> None:
    fake = FakePredictor(auto_ready=False)
    with TestClient(create_app(Settings(), fake)) as client:
        res = client.get("/stats")
        assert res.status_code == 200
        body = res.json()
        validate_component(STATS, body)
        assert body["ready"] is False
        assert body["window"] == 0
        assert body["latency_ms"] == {"total": EMPTY_PERCENTILES}
        assert body["queue_wait_ms"] == EMPTY_PERCENTILES
        assert body["rtf"] == EMPTY_PERCENTILES
        assert body["quality"] == {"good": 0, "degraded": 0, "insufficient": 0}
        assert body["counters"]["rejected"] == {
            "overloaded": 0,
            "model_loading": 0,
            "payload_too_large": 0,
        }
        # The middleware counts every response at http.response.start, which
        # happens after this snapshot is built — so /stats itself is not
        # included yet. It is visible from any later request.
        assert body["counters"]["requests_total"] == 0
        assert body["counters"]["by_status"] == {}
        # Startup not recorded yet (the fake never loads).
        assert body["startup"] == {"model_load_ms": {}, "time_to_ready_ms": None}


def test_tc_m1_stats_after_20_mixed_requests() -> None:
    fake = CyclingFakePredictor(
        [_good_result()] * 12 + [_degraded_result()] * 5 + [all_unknown_result()] * 3
    )
    with TestClient(create_app(Settings(), fake)) as client:
        for _ in range(20):
            res = _post_audio(client)
            assert res.status_code == 200
        body = client.get("/stats").json()

    validate_component(STATS, body)
    assert body["ready"] is True
    assert body["window"] == 20
    assert body["quality"] == {"good": 12, "degraded": 5, "insufficient": 3}
    # Coverage is computed over the 17 non-insufficient records only.
    assert body["attributes"]["gender"]["coverage"] == pytest.approx(1.0)
    assert body["attributes"]["age_bracket"]["coverage"] == pytest.approx(12 / 17)
    assert body["attributes"]["language"]["coverage"] == pytest.approx(1.0)
    assert sum(body["attributes"]["gender"]["confidence_hist"]) == 17
    assert body["reasons"] == {"decode_error": 3, "low_snr": 5}
    assert body["counters"]["decode_errors"] == 3
    assert body["counters"]["by_status"]["200"] >= 20
    assert body["latency_ms"]["total"]["n"] == 20
    assert body["queue_wait_ms"]["n"] == 20
    # The 3 decode-error records carry no audio duration, so RTF covers 17.
    assert body["rtf"]["n"] == 17


# --------------------------------------------------------------------- TC-M2


def test_tc_m2_nearest_rank_percentiles_on_1_to_100() -> None:
    registry = MetricsRegistry()
    empty = registry.snapshot(ready=True)
    validate_component(STATS, empty)
    assert empty["latency_ms"]["total"] == EMPTY_PERCENTILES

    for ms in range(1, 101):
        registry.record(_record(processing_ms=ms, audio_ms=1000))
    snap = registry.snapshot(ready=True)
    assert snap["latency_ms"]["total"] == {
        "n": 100,
        "p50": 50,
        "p95": 95,
        "p99": 99,
        "max": 100,
    }
    assert snap["rtf"] == {
        "n": 100,
        "p50": pytest.approx(0.05),
        "p95": pytest.approx(0.095),
        "p99": pytest.approx(0.099),
        "max": pytest.approx(0.1),
    }


# --------------------------------------------------------------------- TC-M3


def test_tc_m3_no_pii_and_label_counts_only_when_enabled() -> None:
    with TestClient(create_app(Settings(), FakePredictor())) as client:
        _post_audio(client, contact_id=str(uuid.uuid4()))
        body = client.get("/stats").json()

    validate_component(STATS, body)
    text = json.dumps(body)
    assert "contact_id" not in text
    for label in ("female", "31-45", '"en"'):
        assert label not in text, f"predicted label {label!r} leaked into /stats"
    assert "label_counts" not in text
    # Aggregates only: the window is a count, never per-request records.
    assert body["window"] == 1

    with TestClient(
        create_app(Settings(stats_label_counts=True), FakePredictor())
    ) as client:
        _post_audio(client)
        body = client.get("/stats").json()

    validate_component(STATS, body)
    assert body["attributes"]["gender"]["label_counts"] == {"female": 1}
    assert body["attributes"]["age_bracket"]["label_counts"] == {"31-45": 1}
    assert body["attributes"]["language"]["label_counts"] == {"en": 1}


# ------------------------------------------------------- TC-M5 (route part)


def _bench_report() -> dict[str, Any]:
    percentiles = {"n": 2, "p50": 200, "p95": 240, "p99": 240, "max": 240}
    return {
        "kind": "bench",
        "created": "2026-12-15T12:00:00Z",
        "config": {"clip_s": 5.0, "runs": 2},
        "clip_s": 5.0,
        "results": [
            {
                "name": "fp32-parallel",
                "quantized": False,
                "parallel": True,
                "runs": 2,
                "latency_ms": {"total": percentiles},
                "rtf": {"n": 2, "p50": 0.04, "p95": 0.05, "p99": 0.05, "max": 0.05},
            }
        ],
        "chosen": "fp32-parallel",
    }


def test_tc_m5_reports_route(tmp_path: Path) -> None:
    report = _bench_report()
    (tmp_path / "bench-latest.json").write_text(json.dumps(report))
    settings = Settings(reports_dir=str(tmp_path))
    with TestClient(create_app(settings, FakePredictor())) as client:
        served = client.get("/reports/bench-latest.json")
        assert served.status_code == 200
        assert served.headers["content-type"].startswith("application/json")
        assert served.json() == report
        validate_component(BENCH, served.json())

        missing = client.get("/reports/eval-latest.json")
        assert missing.status_code == 404
        body = missing.json()
        assert body["type"] == "urn:vai:problem:not-found"
        assert "scripts.eval" in body["detail"]
        assert missing.headers["content-type"].startswith("application/problem+json")
        validate_component(PROBLEM, body)

        gemini = client.get("/reports/eval-gemini-latest.json")
        assert gemini.status_code == 404
        assert "scripts.eval --backend gemini" in gemini.json()["detail"]

        unknown = client.get("/reports/other-latest.json")
        assert unknown.status_code == 422
        body = unknown.json()
        assert body["type"] == "urn:vai:problem:validation-error"
        validate_component(PROBLEM, body)


# --------------------------------------------------------------------- TC-M7


def test_tc_m7_rejections_and_estimator_timeouts_increment() -> None:
    with TestClient(
        create_app(Settings(max_upload_mb=1), FakePredictor())
    ) as client:
        res = _post_audio(client, data=b"x" * (1024 * 1024 + 64))
        assert res.status_code == 413
        body = client.get("/stats").json()
    assert body["counters"]["rejected"]["payload_too_large"] == 1
    assert body["counters"]["by_status"]["413"] == 1

    with TestClient(create_app(Settings(), FakePredictor(auto_ready=False))) as client:
        assert _post_audio(client).status_code == 503
        body = client.get("/stats").json()
    assert body["counters"]["rejected"]["model_loading"] == 1
    assert body["counters"]["by_status"]["503"] == 1

    fake = FakePredictor(delay_s=1.0)
    settings = Settings(max_concurrency=1, queue_timeout_ms=100)
    statuses: list[int] = []
    with TestClient(create_app(settings, fake)) as client:
        worker = threading.Thread(
            target=lambda: statuses.append(_post_audio(client).status_code)
        )
        worker.start()
        time.sleep(0.3)  # the first request now holds the only permit
        rejected = _post_audio(client).status_code
        worker.join(timeout=10)
        body = client.get("/stats").json()
    assert rejected == 503
    assert statuses == [200]
    assert body["counters"]["rejected"]["overloaded"] == 1

    class TimeoutFake(FakePredictor):
        def analyze(self, raw: bytes) -> Any:
            self.calls += 1
            self.estimator_timeouts += 1
            return self.result

    with TestClient(create_app(Settings(), TimeoutFake())) as client:
        assert _post_audio(client).status_code == 200
        body = client.get("/stats").json()
    assert body["counters"]["estimator_timeouts"] == 1
    assert body["counters"]["estimator_errors"] == 0


# --------------------------------------------------------------------- TC-M8


def test_tc_m8_portal_disabled_is_404_problems_but_analyze_works() -> None:
    settings = Settings(portal_enabled=False)
    with TestClient(create_app(settings, FakePredictor())) as client:
        for path in ("/stats", "/reports/eval-latest.json", "/portal"):
            res = client.get(path)
            assert res.status_code == 404, path
            assert res.headers["content-type"].startswith("application/problem+json")
            body = res.json()
            assert body["type"] == "urn:vai:problem:not-found"
            validate_component(PROBLEM, body)

        res = _post_audio(client)
        assert res.status_code == 200
        assert res.json()["audio_quality"] == "good"


# -------------------------------------------------------------------- TC-PR2


def test_tc_pr2_logs_carry_no_audio_file_names_or_labels(caplog: Any) -> None:
    payload = b"fake-audio-bytes-for-pr2"
    with TestClient(create_app(Settings(), FakePredictor())) as client:
        with caplog.at_level(logging.DEBUG):
            res = client.post(
                "/analyze",
                files={"audio": ("clip.wav", payload, "audio/wav")},
                data={"contact_id": "3f1d2c9e-4b4f-4f61-9c2e-7d5b0a1e6f42"},
            )
    assert res.status_code == 200
    assert caplog.records, "the request logged nothing"
    lines = [JsonLogFormatter().format(record) for record in caplog.records]
    text = "\n".join(lines)
    assert "fake-audio-bytes-for-pr2" not in text  # audio bytes
    assert "clip.wav" not in text  # the upload file name
    assert "3f1d2c9e" not in text  # contact_id
    for label in ("female", "31-45", '"en"'):  # predicted labels
        assert label not in text
    for line in lines:
        data = json.loads(line)  # every line is one JSON object
        assert set(data) <= _LOG_FIELDS, f"unexpected log fields: {data!r}"
