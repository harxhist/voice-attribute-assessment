"""End-to-end test against the real models and samples/sample.wav.

Marked `models`: it needs the weights under MODEL_DIR and starts the real
Predictor through the app lifespan. The rest of the suite runs without
weights by injecting fakes (tests/test_api.py).

Keeps the original starter assertions (healthz; the /analyze contract on
samples/sample.wav) and adds readiness polling plus contract validation.
"""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from app.main import app
from tests.contract import validate_component

READY_TIMEOUT_S = 120.0


def test_healthz() -> None:
    # No lifespan entered: liveness must answer without the models loaded.
    client = TestClient(app)
    assert client.get("/healthz").json()["ok"] is True


@pytest.mark.models
def test_analyze_returns_contract() -> None:
    with TestClient(app) as client:
        deadline = time.monotonic() + READY_TIMEOUT_S
        while time.monotonic() < deadline:
            if client.get("/readyz").status_code == 200:
                break
            time.sleep(0.5)
        else:
            pytest.fail(f"service did not become ready within {READY_TIMEOUT_S:.0f} s")

        with open("samples/sample.wav", "rb") as fh:
            res = client.post(
                "/analyze", files={"audio": ("sample.wav", fh, "audio/wav")}
            )
        assert res.status_code == 200
        body = res.json()
        assert {
            "contact_id",
            "gender",
            "age_bracket",
            "language",
            "processing_ms",
            "audio_quality",
        } <= body.keys()
        assert body["audio_quality"] in {"good", "degraded", "insufficient"}
        validate_component("#/components/schemas/AnalyzeResponse", body)

        server_timing = res.headers["server-timing"]
        assert server_timing.split(", ")[-1].startswith("total;dur=")
        request_id = res.headers["x-request-id"]
        assert 1 <= len(request_id) <= 64
        print(f"\nAnalyzeResponse: {body}")
        print(f"Server-Timing: {server_timing}")
        print(f"X-Request-ID: {request_id}")
