"""Contract tests: API responses validate against docs/contract/openapi.yaml.

Covers TC-C1..TC-C7 and TC-C9 in docs/TEST_PLAN.md. TC-C8 (generated
OpenAPI vs the authoritative schema) belongs to the ticket that finalises
the generated spec.
"""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from tests.contract import iter_examples, schema_validator, validate_component
from tests.test_api import (
    FakePredictor,
    _post_audio,
    all_unknown_result,
    make_quality,
    make_result,
)

ANALYZE = "#/components/schemas/AnalyzeResponse"
PROBLEM = "#/components/schemas/Problem"


def test_tc_c1_good_response_matches_contract(synth_voice: Any, encode: Any) -> None:
    fake = FakePredictor(result=make_result(make_quality("good")))
    with TestClient(create_app(Settings(), fake)) as client:
        res = _post_audio(client, data=encode(synth_voice(seconds=5.0), 16000, "wav"))
    assert res.status_code == 200
    body = res.json()
    assert body["audio_quality"] == "good"
    validate_component(ANALYZE, body)


def test_tc_c2_degraded_response_matches_contract(synth_voice: Any, encode: Any) -> None:
    fake = FakePredictor(
        result=make_result(
            make_quality("degraded", reasons=("low_snr",), snr_db=7.0, voiced_s=1.5),
            gender=("male", 0.71),
            age=("unknown", 0.0),
            language=("hi", 0.52),
        )
    )
    with TestClient(create_app(Settings(), fake)) as client:
        res = _post_audio(client, data=encode(synth_voice(seconds=5.0), 16000, "wav"))
    assert res.status_code == 200
    body = res.json()
    assert body["audio_quality"] == "degraded"
    assert body["age_bracket"]["prediction"] == "unknown"
    validate_component(ANALYZE, body)


def test_tc_c3_insufficient_response_matches_contract() -> None:
    fake = FakePredictor(
        result=make_result(
            make_quality(
                "insufficient",
                reasons=("silence",),
                duration_s=2.0,
                voiced_s=0.0,
                snr_db=None,
            ),
            gender=("unknown", 0.0),
            age=("unknown", 0.0),
            language=("unknown", 0.0),
        )
    )
    with TestClient(create_app(Settings(), fake)) as client:
        res = _post_audio(client, data=b"\x00" * 65536)
    assert res.status_code == 200
    body = res.json()
    assert body["audio_quality"] == "insufficient"
    for attr in ("gender", "age_bracket", "language"):
        assert body[attr]["prediction"] == "unknown"
    validate_component(ANALYZE, body)


def test_tc_c4_corrupt_response_matches_contract() -> None:
    fake = FakePredictor(result=all_unknown_result())
    with TestClient(create_app(Settings(), fake)) as client:
        res = _post_audio(client, data=b"\xff\xd8\xff\xe0 truncated garbage")
    assert res.status_code == 200
    body = res.json()
    assert body["audio_quality"] == "insufficient"
    validate_component(ANALYZE, body)


def test_tc_c5_413_body_matches_problem() -> None:
    settings = Settings(max_upload_mb=1)
    with TestClient(create_app(settings, FakePredictor())) as client:
        res = _post_audio(client, data=b"x" * (1024 * 1024 + 64))
    assert res.status_code == 413
    assert res.headers["content-type"].startswith("application/problem+json")
    validate_component(PROBLEM, res.json())


def test_tc_c6_422_body_matches_problem() -> None:
    with TestClient(create_app(Settings(), FakePredictor())) as client:
        res = client.post("/analyze", data={"contact_id": "irrelevant"})
    assert res.status_code == 422
    assert res.headers["content-type"].startswith("application/problem+json")
    validate_component(PROBLEM, res.json())


def test_tc_c7_503_body_matches_problem() -> None:
    with TestClient(create_app(Settings(), FakePredictor(auto_ready=False))) as client:
        res = _post_audio(client)
    assert res.status_code == 503
    assert res.headers["Retry-After"] == "5"
    assert res.headers["content-type"].startswith("application/problem+json")
    validate_component(PROBLEM, res.json())


def test_tc_c9_every_contract_example_validates() -> None:
    pairs = list(iter_examples())
    # 3 /analyze examples + /stats + 4 problem examples + 7 language codes.
    assert len(pairs) >= 15
    for where, schema, value in pairs:
        error = next(schema_validator(schema).iter_errors(value), None)
        assert error is None, f"{where}: {error.message} for {value!r}"
