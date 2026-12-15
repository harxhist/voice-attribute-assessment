from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.models import AgeBracketAttribute, AnalyzeResponse, GenderAttribute, LanguageAttribute


def test_unknown_with_nonzero_confidence_rejected() -> None:
    with pytest.raises(ValidationError):
        GenderAttribute(prediction="unknown", confidence=0.4)


def test_known_with_confidence_accepted() -> None:
    attr = GenderAttribute(prediction="female", confidence=0.9)
    assert attr.prediction == "female"
    assert attr.confidence == 0.9


def test_extra_field_rejected() -> None:
    with pytest.raises(ValidationError):
        GenderAttribute(prediction="male", confidence=0.9, extra_field="nope")  # type: ignore[call-arg]


def test_bad_age_bracket_rejected() -> None:
    with pytest.raises(ValidationError):
        AgeBracketAttribute(prediction="0-17", confidence=0.5)


def test_language_uppercase_rejected() -> None:
    with pytest.raises(ValidationError):
        LanguageAttribute(prediction="EN", confidence=0.5)


def test_analyze_response_round_trips_readme_shape() -> None:
    payload = {
        "contact_id": "uuid",
        "gender": {"prediction": "male", "confidence": 0.87},
        "age_bracket": {"prediction": "18-30", "confidence": 0.63},
        "language": {"prediction": "en", "confidence": 0.5},
        "processing_ms": 142,
        "audio_quality": "good",
    }
    resp = AnalyzeResponse.model_validate(payload)
    dumped = resp.model_dump()
    assert dumped == payload


def test_encode_works_for_every_fmt(synth_voice, encode) -> None:
    wave = synth_voice(f0=120.0, seconds=1.0, sr=16000)
    fmts = ["wav", "mp3", "flac", "ogg_opus", "webm_opus", "mp4_aac"]
    for fmt in fmts:
        data = encode(wave, 16000, fmt)
        assert isinstance(data, (bytes, bytearray))
        assert len(data) > 0, f"{fmt} produced empty bytes"
