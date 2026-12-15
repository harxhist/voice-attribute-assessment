"""Unit tests for calibration and abstention decision policy.

Covers TC-P1..TC-P6 and TC-P9 in docs/TEST_PLAN.md.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pytest

from app.calibration import (
    Calibration,
    age_to_probs,
    decide,
    gender_to_probs,
    language_to_probs,
    load_calibration,
    to_probs,
)
from app.config import Settings
from app.models import AgeBracketAttribute, GenderAttribute, LanguageAttribute
from app.types import AgeGenderRaw, LanguageRaw


def test_tc_p1_age_worked_example() -> None:
    """TC-P1: mu=38, sigma=10 -> 31-45 with confidence 0.56 +- 0.01."""
    settings = Settings()
    cal = Calibration(age_sigma_years=10.0)
    raw = AgeGenderRaw(p_female=0.95, p_male=0.05, p_child=0.0, age_years=38.0)

    probs = age_to_probs(raw, cal, settings)
    attr = decide(probs, "good", settings.age_min_conf, settings)

    assert isinstance(attr, AgeBracketAttribute)
    assert attr.prediction == "31-45"
    assert attr.confidence == pytest.approx(0.56, abs=0.01)

    degraded_attr = decide(probs, "degraded", settings.age_min_conf, settings)
    assert degraded_attr.prediction == "31-45"
    assert degraded_attr.confidence == pytest.approx(0.45, abs=0.01)


def test_tc_p2_age_vector_sums_to_one_and_60_belongs_to_46_60() -> None:
    """TC-P2: 5-entry age vector sums to 1; age 60 belongs to 46-60 ([46, 61))."""
    settings = Settings()
    for mu in (0.0, 18.0, 22.0, 38.0, 60.0, 75.0, 100.0):
        for p_child in (0.0, 0.25, 0.7):
            raw = AgeGenderRaw(p_female=0.5, p_male=0.5, p_child=p_child, age_years=mu)
            probs = age_to_probs(raw, Calibration(age_sigma_years=10.0), settings)
            assert len(probs.probs) == 5
            assert probs.labels == ("18-30", "31-45", "46-60", "60+", "child")
            assert float(np.sum(probs.probs)) == pytest.approx(1.0, abs=1e-9)
            assert float(np.sum(probs.probs[:4])) == pytest.approx(1.0 - p_child, abs=1e-9)

    # With a concentrated Gaussian (sigma=2.0), age 60 lands in [46, 61) -> 46-60
    # and age 61 lands in [61, 100] -> 60+.
    cal_tight = Calibration(age_sigma_years=2.0)
    raw_60 = AgeGenderRaw(p_female=0.9, p_male=0.1, p_child=0.0, age_years=60.0)
    raw_61 = AgeGenderRaw(p_female=0.9, p_male=0.1, p_child=0.0, age_years=61.0)
    assert decide(age_to_probs(raw_60, cal_tight, settings), "good", settings.age_min_conf, settings).prediction == "46-60"
    assert decide(age_to_probs(raw_61, cal_tight, settings), "good", settings.age_min_conf, settings).prediction == "60+"


def test_tc_p3_child_abstains_to_unknown() -> None:
    """TC-P3: p_child=0.6 makes gender and age unknown with confidence 0.0."""
    settings = Settings()
    cal = Calibration()
    raw = AgeGenderRaw(p_female=0.25, p_male=0.15, p_child=0.60, age_years=25.0)

    g_attr = decide(gender_to_probs(raw, cal, settings), "good", settings.gender_min_conf, settings)
    a_attr = decide(age_to_probs(raw, cal, settings), "good", settings.age_min_conf, settings)

    assert g_attr == GenderAttribute(prediction="unknown", confidence=0.0)
    assert a_attr == AgeBracketAttribute(prediction="unknown", confidence=0.0)


def test_tc_p4_gender_degraded_penalty() -> None:
    """TC-P4: gender (0.05, 0.90, 0.05) on degraded audio -> male 0.72."""
    settings = Settings()
    cal = Calibration()
    raw = AgeGenderRaw(p_female=0.05, p_male=0.90, p_child=0.05, age_years=35.0)

    probs = gender_to_probs(raw, cal, settings)
    attr = decide(probs, "degraded", settings.gender_min_conf, settings)

    assert attr == GenderAttribute(prediction="male", confidence=0.72)


def test_tc_p5_below_threshold_abstains() -> None:
    """TC-P5: confidence below min_conf or insufficient quality -> unknown 0.0."""
    settings = Settings()
    cal = Calibration()

    raw_g = AgeGenderRaw(p_female=0.55, p_male=0.45, p_child=0.0, age_years=35.0)
    g_attr = decide(gender_to_probs(raw_g, cal, settings), "good", settings.gender_min_conf, settings)
    assert g_attr == GenderAttribute(prediction="unknown", confidence=0.0)

    raw_l = LanguageRaw(codes=("en", "hi", "es"), log_probs=np.log([0.35, 0.33, 0.32]))
    l_attr = decide(language_to_probs(raw_l, cal, settings), "good", settings.language_min_conf, settings)
    assert l_attr == LanguageAttribute(prediction="unknown", confidence=0.0)

    raw_good = AgeGenderRaw(p_female=0.95, p_male=0.05, p_child=0.0, age_years=35.0)
    insuff = decide(gender_to_probs(raw_good, cal, settings), "insufficient", settings.gender_min_conf, settings)
    assert insuff == GenderAttribute(prediction="unknown", confidence=0.0)


def test_tc_p6_temperature_scaling_lowers_top1_preserves_argmax() -> None:
    """TC-P6: T=2 lowers top-1 confidence without changing argmax."""
    settings = Settings()
    raw_g = AgeGenderRaw(p_female=0.80, p_male=0.15, p_child=0.05, age_years=30.0)
    p1 = gender_to_probs(raw_g, Calibration(gender_temperature=1.0), settings)
    p2 = gender_to_probs(raw_g, Calibration(gender_temperature=2.0), settings)

    assert int(np.argmax(p1.probs)) == int(np.argmax(p2.probs)) == 0
    assert float(np.max(p2.probs)) < float(np.max(p1.probs))

    raw_l = LanguageRaw(codes=("en", "hi", "fr"), log_probs=np.log([0.75, 0.15, 0.10]))
    l1 = language_to_probs(raw_l, Calibration(language_temperature=1.0), settings)
    l2 = language_to_probs(raw_l, Calibration(language_temperature=2.0), settings)

    assert int(np.argmax(l1.probs)) == int(np.argmax(l2.probs)) == 0
    assert float(np.max(l2.probs)) < float(np.max(l1.probs))


def test_tc_p9_missing_or_invalid_calibration_uses_defaults_and_warns(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """TC-P9: missing or invalid calibration.json warns and falls back to T=1, sigma=10."""
    with caplog.at_level(logging.WARNING):
        missing = load_calibration(tmp_path / "does_not_exist.json")
    assert missing == Calibration(gender_temperature=1.0, language_temperature=1.0, age_sigma_years=10.0)
    assert any("calibration.missing" in r.message for r in caplog.records)

    caplog.clear()
    bad_file = tmp_path / "bad.json"
    bad_file.write_text("{not valid json", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        invalid = load_calibration(bad_file)
    assert invalid == Calibration(gender_temperature=1.0, language_temperature=1.0, age_sigma_years=10.0)
    assert any("calibration.invalid" in r.message for r in caplog.records)

    caplog.clear()
    bad_vals = tmp_path / "bad_vals.json"
    bad_vals.write_text(
        json.dumps({"version": 1, "gender": {"temperature": -1}, "language": {"temperature": 1}, "age": {"sigma_years": 10}}),
        encoding="utf-8",
    )
    with caplog.at_level(logging.WARNING):
        invalid2 = load_calibration(bad_vals)
    assert invalid2 == Calibration(gender_temperature=1.0, language_temperature=1.0, age_sigma_years=10.0)
    assert any("calibration.invalid" in r.message for r in caplog.records)

    good_file = tmp_path / "good.json"
    good_file.write_text(
        json.dumps({"version": 1, "gender": {"temperature": 1.4}, "language": {"temperature": 1.8}, "age": {"sigma_years": 8.5}}),
        encoding="utf-8",
    )
    loaded = load_calibration(good_file)
    assert loaded == Calibration(gender_temperature=1.4, language_temperature=1.8, age_sigma_years=8.5)


def test_to_probs_dispatcher() -> None:
    cal = Calibration()
    settings = Settings()
    ag = AgeGenderRaw(p_female=0.8, p_male=0.15, p_child=0.05, age_years=35.0)
    lang = LanguageRaw(codes=("en", "hi"), log_probs=np.log([0.9, 0.1]))

    assert to_probs(ag, cal, settings, attr="gender").labels == ("female", "male", "child")
    assert to_probs(ag, cal, settings, attr="age_bracket").labels == ("18-30", "31-45", "46-60", "60+", "child")
    assert to_probs(lang, cal, settings).labels == ("en", "hi")
    with pytest.raises(ValueError):
        to_probs(ag, cal, settings)


def test_tc_p7_language_candidates_prior_restricts_and_renormalises() -> None:
    """TC-P7: LANGUAGE_CANDIDATES keeps only the listed codes and renormalises."""
    import numpy as np
    from app.calibration import Calibration, language_to_probs
    from app.config import Settings
    from app.types import LanguageRaw

    raw = LanguageRaw(codes=("en", "hi", "sq", "fr"), log_probs=np.log(np.array([0.30, 0.10, 0.40, 0.20])))
    cal = Calibration()
    open_probs = language_to_probs(raw, cal, Settings(language_candidates=""))
    assert open_probs.labels[int(np.argmax(open_probs.probs))] == "sq"

    prior = language_to_probs(raw, cal, Settings(language_candidates="en, hi ,FR"))
    assert set(prior.labels) == {"en", "hi", "fr"}
    assert abs(float(prior.probs.sum()) - 1.0) < 1e-9
    assert prior.labels[int(np.argmax(prior.probs))] == "en"
    assert abs(float(prior.probs[prior.labels.index("en")]) - 0.5) < 1e-9

    no_match = language_to_probs(raw, cal, Settings(language_candidates="xx,yy"))
    assert no_match.labels == raw.codes
