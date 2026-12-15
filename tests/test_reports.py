"""Offline report producers: report_io, payload builders, label mapping.

Runs without model weights: the bench/eval/load payload builders work on
tiny synthetic samples, and every report validates against
docs/contract/openapi.yaml through tests/contract.py (the `referencing`
registry resolves #/components refs offline). Covers the T8 "done when"
command: .venv/bin/python -m pytest -q tests/test_reports.py.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.types import AttributeProbs
from scripts.bench import ConfigSamples, build_bench_report, chosen_name
from scripts.eval import (
    EvalClip,
    build_eval_report,
    ece_and_bins,
    map_gender,
    map_locale,
    per_file_quota,
    primary_subtag,
    resolve_age,
)
from scripts.loadgen import build_load_report, max_rps_at_slo
from scripts.report_io import percentiles, write_report
from tests.contract import validate_component

BENCH = "#/components/schemas/BenchReport"
EVAL = "#/components/schemas/EvalReport"
EVAL_SLICE = "#/components/schemas/EvalSlice"
EVAL_ATTR = "#/components/schemas/EvalAttribute"
LOAD = "#/components/schemas/LoadReport"


# ---------- report_io ----------

def test_percentiles_empty_is_all_null() -> None:
    assert percentiles([]) == {"n": 0, "p50": None, "p95": None, "p99": None, "max": None}


def test_percentiles_single_sample() -> None:
    assert percentiles([7.5]) == {"n": 1, "p50": 7.5, "p95": 7.5, "p99": 7.5, "max": 7.5}


def test_percentiles_nearest_rank() -> None:
    assert percentiles(range(100, 0, -1)) == {"n": 100, "p50": 50, "p95": 95, "p99": 99, "max": 100}


def test_write_report_envelope_and_atomicity(tmp_path: Path) -> None:
    payload = {"dataset": "d", "n": 0, "attributes": {}, "latency_ms": {}, "config": {"limit": 1}}
    report = write_report("eval", payload, tmp_path, name="eval-gemini")
    path = tmp_path / "eval-gemini-latest.json"
    assert path.is_file()
    assert json.loads(path.read_text(encoding="utf-8")) == report
    assert list(tmp_path.iterdir()) == [path]  # no temp files left behind
    assert report["kind"] == "eval" and report["config"] == {"limit": 1}
    created = datetime.fromisoformat(report["created"].replace("Z", "+00:00"))
    assert created.utcoffset() == timedelta(0)  # UTC ISO-8601
    # a second write atomically replaces the first
    write_report("eval", {"dataset": "d", "n": 1, "config": {"limit": 2}}, tmp_path, name="eval-gemini")
    assert json.loads(path.read_text(encoding="utf-8"))["config"] == {"limit": 2}
    assert list(tmp_path.iterdir()) == [path]


def test_write_report_defaults_to_kind_name_and_empty_config(tmp_path: Path) -> None:
    report = write_report("bench", {"clip_s": 1.0, "results": [], "chosen": "x"}, tmp_path)
    assert (tmp_path / "bench-latest.json").is_file()
    assert report["config"] == {}


def test_write_report_rejects_bad_kind_and_name(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        write_report("portal", {}, tmp_path)
    with pytest.raises(ValueError):
        write_report("bench", {}, tmp_path, name="../evil")


# ---------- bench ----------

def _bench_samples() -> list[ConfigSamples]:
    out: list[ConfigSamples] = []
    for name, quantized, parallel in (
        ("fp32-parallel", False, True),
        ("int8-parallel", True, True),
        ("int8-sequential", True, False),
    ):
        s = ConfigSamples(name=name, quantized=quantized, parallel=parallel)
        for i in range(3):
            s.add(200.0 + 10 * i, 7000.0, {"decode": 13.0 + i, "preprocess": 2.0, "quality": 11.0, "age_gender": 150.0 + i, "language": 55.0, "policy": 1.0})
        out.append(s)
    return out


def test_bench_report_validates_against_contract(tmp_path: Path) -> None:
    samples = _bench_samples()
    payload = build_bench_report(clip_s=7.136, samples=samples, chosen="int8-parallel", config={"runs": 3})
    report = write_report("bench", payload, tmp_path)
    validate_component(BENCH, report)
    assert [r["name"] for r in report["results"]] == ["fp32-parallel", "int8-parallel", "int8-sequential"]
    assert report["chosen"] == "int8-parallel"
    assert all(r["latency_ms"]["total"]["n"] == 3 for r in report["results"])
    assert report["results"][0]["latency_ms"]["total"]["p50"] == 210.0
    assert report["results"][0]["rtf"]["p50"] == pytest.approx(210.0 / 7000.0)
    assert report["clip_s"] == 7.136


def test_bench_report_rejects_empty_configuration() -> None:
    with pytest.raises(ValueError):
        build_bench_report(clip_s=1.0, samples=[], chosen="x", config={})
    with pytest.raises(ValueError):
        build_bench_report(clip_s=1.0, samples=[ConfigSamples(name="empty", quantized=False, parallel=True)], chosen="x", config={})


def test_chosen_name_follows_quantize_setting() -> None:
    assert chosen_name(False) == "fp32-parallel"
    assert chosen_name(True) == "int8-parallel"


# ---------- eval ----------

def _probs(labels: tuple[str, ...], probs: tuple[float, ...], abstain: frozenset[str] = frozenset()) -> AttributeProbs:
    return AttributeProbs(labels=labels, probs=np.asarray(probs, dtype=np.float64), abstain_labels=abstain)


def _eval_clips() -> list[EvalClip]:
    gender_labels = ("female", "male", "child")
    child = frozenset({"child"})
    clips = [
        EvalClip(quality="good", gender_true="male", gender_pred="male", gender_conf=0.9,
                 gender_probs=_probs(gender_labels, (0.05, 0.9, 0.05), child), wall_ms=240.0),
        EvalClip(quality="good", gender_true="female", gender_pred="male", gender_conf=0.7,
                 gender_probs=_probs(gender_labels, (0.3, 0.7, 0.0), child), wall_ms=250.0),
        EvalClip(quality="degraded", gender_true="male", gender_pred="unknown",
                 gender_probs=_probs(gender_labels, (0.45, 0.55, 0.0), child), wall_ms=260.0),
        EvalClip(quality="insufficient", gender_true="female", gender_pred="unknown", wall_ms=270.0),
        EvalClip(quality="good", age_true="18-30", age_ref_years=24.5, age_years=26.0,
                 age_pred="18-30", age_conf=0.55,
                 age_probs=_probs(("18-30", "31-45", "46-60", "60+", "child"), (0.6, 0.2, 0.1, 0.05, 0.05), child),
                 timings_ms={"decode": 14, "preprocess": 2, "quality": 11, "age_gender": 160, "language": 60, "policy": 1},
                 wall_ms=250.0),
        EvalClip(quality="degraded", age_true="46-60", age_ref_years=54.5, age_years=51.0,
                 age_pred="unknown",
                 age_probs=_probs(("18-30", "31-45", "46-60", "60+", "child"), (0.05, 0.3, 0.5, 0.1, 0.05), child),
                 timings_ms={"decode": 15, "preprocess": 2, "quality": 12, "age_gender": 170, "language": 65, "policy": 1},
                 wall_ms=280.0),
        EvalClip(quality="good", lang_true="en", lang_pred="en", lang_conf=0.9,
                 lang_probs=_probs(("en", "fr", "de"), (0.9, 0.07, 0.03)), wall_ms=245.0),
        EvalClip(quality="good", lang_true="fr", lang_pred="fr", lang_conf=0.8,
                 lang_probs=_probs(("en", "fr", "de"), (0.05, 0.8, 0.15)), wall_ms=255.0),
    ]
    return clips


def test_eval_report_metrics_and_contract(tmp_path: Path) -> None:
    clips = _eval_clips()
    payload = build_eval_report(dataset="common_voice_17_0 en+fr test", clips=clips,
                                config={"backend": "local", "limit": 8}, degraded_factor=0.8)
    report = write_report("eval", payload, tmp_path)
    validate_component(EVAL, report)

    gender = report["attributes"]["gender"]
    validate_component(EVAL_ATTR, gender)
    assert set(gender["slices"]) == {"all", "quality:good", "quality:degraded"}

    top = gender["slices"]["all"]
    validate_component(EVAL_SLICE, top)
    assert top["n"] == 4
    assert top["coverage"] == pytest.approx(0.5)
    assert top["selective_acc"] == pytest.approx(0.5)
    assert top["overall_acc"] == pytest.approx(0.25)  # unknown counted as wrong
    assert top["balanced_acc"] == pytest.approx(0.5)
    assert top["macro_f1"] == pytest.approx(1 / 3)
    # ECE pairs: (0.9, correct), (0.7, wrong), (0.44 = 0.55 * degraded 0.8, correct)
    assert top["ece"] == pytest.approx((0.1 + 0.7 + 0.56) / 3)
    assert top["brier"] == pytest.approx((0.015 + 0.98 + 0.405) / 3)
    assert top["confusion"]["labels"] == ["female", "male", "unknown"]
    assert top["confusion"]["matrix"] == [[0, 1, 1], [0, 1, 1], [0, 0, 0]]
    assert len(top["reliability"]) == 15
    assert top["reliability"][13]["n"] == 1 and top["reliability"][13]["acc"] == 1.0
    assert top["reliability"][0]["n"] == 0 and top["reliability"][0]["mean_conf"] is None

    degraded = gender["slices"]["quality:degraded"]
    validate_component(EVAL_SLICE, degraded)
    assert degraded["n"] == 1 and degraded["coverage"] == 0.0
    assert degraded["selective_acc"] is None
    assert degraded["ece"] == pytest.approx(0.56)

    age = report["attributes"]["age_bracket"]
    assert age["slices"]["all"]["n"] == 2
    assert age["age_mae_years"] == pytest.approx((1.5 + 3.5) / 2)
    assert report["attributes"]["language"]["slices"]["all"]["selective_acc"] == pytest.approx(1.0)
    assert report["n"] == 8
    assert report["latency_ms"]["age_gender"]["n"] == 2
    assert report["latency_ms"]["total"]["n"] == 8


def test_eval_report_with_no_clips_still_validates(tmp_path: Path) -> None:
    payload = build_eval_report(dataset="common_voice_17_0 en test", clips=[], config={"backend": "local"})
    report = write_report("eval", payload, tmp_path)
    validate_component(EVAL, report)
    assert report["n"] == 0
    empty = report["attributes"]["language"]["slices"]["all"]
    validate_component(EVAL_SLICE, empty)
    for key in ("coverage", "selective_acc", "overall_acc", "balanced_acc", "macro_f1", "ece", "brier"):
        assert empty[key] is None


def test_ece_and_bins_hand_computed() -> None:
    ece, table = ece_and_bins([(0.9, True), (0.7, False), (0.44, True)])
    assert ece == pytest.approx((0.1 + 0.7 + 0.56) / 3)
    assert len(table) == 15
    assert table[13]["n"] == 1 and table[13]["mean_conf"] == pytest.approx(0.9)
    assert table[6]["n"] == 1 and table[6]["acc"] == 1.0


# ---------- load ----------

def _step(concurrency: int, rps: float, samples: list[float], rejected: float) -> dict[str, Any]:
    return {
        "concurrency": concurrency,
        "requests": 50,
        "achieved_rps": rps,
        "latency_ms": percentiles(samples),
        "rejected_rate": rejected,
        "status_counts": {"200": 50},
        "transport_errors": 0,
    }


def test_load_report_validates_and_slo_rule(tmp_path: Path) -> None:
    steps = [
        _step(1, 1.8, [100.0] * 20, 0.0),
        _step(2, 3.4, [200.0] * 20, 0.0),
        _step(4, 5.0, [600.0] * 20, 0.0),  # p95 over the SLO
        _step(8, 6.0, [100.0] * 20, 0.04),  # 503s
    ]
    payload = build_load_report(steps=steps, config={"url": "http://127.0.0.1:8000", "requests": 50})
    report = write_report("load", payload, tmp_path)
    validate_component(LOAD, report)
    assert report["max_rps_at_slo"] == pytest.approx(3.4)
    assert report["steps"][2]["latency_ms"]["p95"] == 600.0


def test_max_rps_at_slo_null_when_no_step_qualifies() -> None:
    assert max_rps_at_slo([_step(4, 5.0, [600.0] * 20, 0.0), _step(8, 6.0, [100.0] * 20, 0.02)]) is None
    assert max_rps_at_slo([]) is None


# ---------- label mapping (EVALUATION §3) ----------

def test_gender_mapping() -> None:
    assert map_gender("male") == "male"
    assert map_gender("male_masculine") == "male"
    assert map_gender("female") == "female"
    assert map_gender("female_feminine") == "female"
    for excluded in ("", "other", "intersex", "transgender", "non-binary", "do_not_wish_to_say"):
        assert map_gender(excluded) is None


def test_age_decade_mapping_strict_only() -> None:
    assert resolve_age("twenties") == ("18-30", 24.5)
    assert resolve_age("fifties") == ("46-60", 54.5)
    assert resolve_age("seventies") == ("60+", 74.5)
    assert resolve_age("eighties") == ("60+", 84.5)
    assert resolve_age("nineties") == ("60+", 94.5)
    for ambiguous in ("thirties", "fourties", "forties", "sixties"):
        strict, midpoint = resolve_age(ambiguous)
        assert strict is None and midpoint is not None
    assert resolve_age("teens") == (None, None)  # excluded: possible minors
    assert resolve_age("") == (None, None)
    assert resolve_age("46-60") == (None, None)  # not a CV decade
    assert resolve_age("46-60", bracket_values=True) == ("46-60", None)  # manifest bracket


def test_locale_mapping() -> None:
    codes = ("en", "fr", "de", "es", "zh")
    assert map_locale("en", codes) == "en"
    assert map_locale("zh-CN", codes) == "zh"
    assert map_locale("sv_SE", None) == "sv"  # no label set: trust the subtag
    assert map_locale("pa-IN", codes) is None  # no matching model label
    assert map_locale("", codes) is None
    assert primary_subtag("PA-in") == "pa"


def test_per_file_quota_matches_the_documented_split() -> None:
    assert per_file_quota(400, ["en", "fr", "de", "es"]) == [250, 50, 50, 50]
    assert per_file_quota(400, ["fr"]) == [400]
    assert sum(per_file_quota(60, ["en", "fr", "de", "es"])) == 60
    assert per_file_quota(400, ["fr", "de", "es"]) == [400 // 3 + 1, 400 // 3, 400 // 3]
