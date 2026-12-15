"""Offline latency benchmark for the local pipeline (LLD §15.2, METRICS §2.A).

Usage:
    python -m scripts.bench --clip samples/sample.wav --runs 30

Times three configurations — fp32-parallel, int8-parallel and
int8-sequential — recording per-stage `StageLatencies` and RTF, prints a
table and writes ``reports/bench-latest.json`` (`BenchReport`). ``chosen`` is
the configuration the service runs: QUANTIZE_INT8 picks int8 vs fp32, and the
estimators always run in parallel. The Predictor API has no sequential mode
(LLD §9.1 submits its estimators to a thread pool), so for int8-sequential
the estimators are timed directly in this script — per the ticket — reusing
the loaded int8 models through the predictor's private components.
"""

from __future__ import annotations

import argparse
import logging
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

from scripts.report_io import percentiles, write_report

log = logging.getLogger(__name__)

STAGE_ORDER = ("decode", "preprocess", "quality", "age_gender", "language", "gemini", "policy")
FP32 = "fp32-parallel"
INT8_PARALLEL = "int8-parallel"
INT8_SEQUENTIAL = "int8-sequential"


@dataclass(slots=True)
class ConfigSamples:
    """Per-run samples for one configuration, filled by the timing loops."""

    name: str
    quantized: bool
    parallel: bool
    total_ms: list[float] = field(default_factory=list)
    rtf: list[float] = field(default_factory=list)
    stages_ms: dict[str, list[float]] = field(default_factory=dict)

    def add(self, total_ms: float, audio_ms: float, stages: Mapping[str, float]) -> None:
        self.total_ms.append(float(total_ms))
        if audio_ms > 0.0:
            self.rtf.append(total_ms / audio_ms)
        for stage in STAGE_ORDER:
            if stage in stages:
                self.stages_ms.setdefault(stage, []).append(float(stages[stage]))


def chosen_name(quantize_int8: bool) -> str:
    """The configuration the service runs; its estimators are always parallel."""
    return INT8_PARALLEL if quantize_int8 else FP32


def build_bench_report(
    *,
    clip_s: float,
    samples: Sequence[ConfigSamples],
    chosen: str,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Assemble the `BenchReport` payload (validated in tests/test_reports.py)."""
    if not samples:
        raise ValueError("no configurations measured")
    results = []
    for s in samples:
        if not s.total_ms:
            raise ValueError(f"configuration {s.name!r} has no runs")
        latency: dict[str, Any] = {"total": percentiles(s.total_ms)}
        for stage in STAGE_ORDER:
            xs = s.stages_ms.get(stage)
            if xs:
                latency[stage] = percentiles(xs)
        results.append(
            {
                "name": s.name,
                "quantized": s.quantized,
                "parallel": s.parallel,
                "runs": len(s.total_ms),
                "latency_ms": latency,
                "rtf": percentiles(s.rtf),
            }
        )
    return {
        "clip_s": round(float(clip_s), 3),
        "results": results,
        "chosen": chosen,
        "config": dict(config),
    }


def _timed(stages: dict[str, float], stage: str, fn: Callable[[], Any]) -> Any:
    t0 = perf_counter()
    out = fn()
    stages[stage] = (perf_counter() - t0) * 1000.0
    return out


def _run_parallel(
    predictor: Any, raw: bytes, runs: int, audio_ms: float, name: str, quantized: bool
) -> ConfigSamples:
    """Time `runs` full passes through Predictor.analyze (parallel estimators)."""
    samples = ConfigSamples(name=name, quantized=quantized, parallel=True)
    for _ in range(runs):
        t0 = perf_counter()
        result = predictor.analyze(raw)
        stages = {k: float(v) for k, v in result.timings_ms.items() if k != "total"}
        samples.add((perf_counter() - t0) * 1000.0, audio_ms, stages)
    return samples


def _run_sequential(predictor: Any, raw: bytes, runs: int, audio_ms: float) -> ConfigSamples:
    """Time the estimators one after another (int8-sequential).

    Drives the same public decode/preprocess/quality/decide functions the
    Predictor uses, but calls each loaded estimator in this thread instead of
    submitting it to the pool. Reuses the predictor's private components
    (settings, VAD, calibration, estimators) so the int8 models are not
    loaded twice.
    """
    from app.audio import decode, preprocess
    from app.calibration import age_to_probs, decide, gender_to_probs, language_to_probs
    from app.quality import assess_quality
    from app.types import AgeGenderRaw, LanguageRaw

    settings = predictor._settings  # noqa: SLF001 - see docstring
    samples = ConfigSamples(name=INT8_SEQUENTIAL, quantized=True, parallel=False)
    for _ in range(runs):
        t0 = perf_counter()
        stages: dict[str, float] = {}
        w = _timed(
            stages, "decode",
            lambda: decode(raw, target_sr=settings.target_sr, max_seconds=settings.max_audio_seconds),
        )
        x = _timed(stages, "preprocess", lambda: preprocess(w))
        q = _timed(stages, "quality", lambda: assess_quality(w, x, predictor._vad, settings))
        if q.label != "insufficient":
            raws: dict[str, Any] = {}
            for est in predictor._estimators:
                t1 = perf_counter()
                raws[est.name] = est.estimate(q.speech, settings.target_sr)
                stages[est.name] = (perf_counter() - t1) * 1000.0
            t2 = perf_counter()
            ag = raws.get("age_gender")
            if isinstance(ag, AgeGenderRaw):
                decide(gender_to_probs(ag, predictor._calibration, settings), q.label, settings.gender_min_conf, settings)
                decide(age_to_probs(ag, predictor._calibration, settings), q.label, settings.age_min_conf, settings)
            lang = raws.get("language")
            if isinstance(lang, LanguageRaw):
                decide(language_to_probs(lang, predictor._calibration, settings), q.label, settings.language_min_conf, settings)
            stages["policy"] = (perf_counter() - t2) * 1000.0
        samples.add((perf_counter() - t0) * 1000.0, audio_ms, stages)
    return samples


def _pv(p: Mapping[str, Any] | None, key: str, spec: str) -> str:
    if p is None or p.get(key) is None:
        return "-"
    return spec.format(float(p[key]))


def _print_table(report: Mapping[str, Any]) -> None:
    stages = ("decode", "preprocess", "quality", "age_gender", "language", "policy")
    print(f"\nbench: clip {report['clip_s']} s, chosen configuration: {report['chosen']}")
    print(f"{'configuration':<16} {'runs':>4}  " + "  ".join(f"{s + ' p50/p95':>13}" for s in stages) + f"  {'total p50/p95':>13}  {'rtf p50/p95':>13}")
    for res in report["results"]:
        cells = "  ".join(f"{_pv(res['latency_ms'].get(stage), 'p50', '{:.0f}') + '/' + _pv(res['latency_ms'].get(stage), 'p95', '{:.0f}'):>13}" for stage in stages)
        total = res["latency_ms"]["total"]
        rtf = res["rtf"]
        mark = "  <-- chosen" if res["name"] == report["chosen"] else ""
        print(
            f"{res['name']:<16} {res['runs']:>4}  {cells}  "
            f"{_pv(total, 'p50', '{:.0f}') + '/' + _pv(total, 'p95', '{:.0f}'):>13}  "
            f"{_pv(rtf, 'p50', '{:.3f}') + '/' + _pv(rtf, 'p95', '{:.3f}'):>13}{mark}"
        )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline latency benchmark for the local pipeline.")
    parser.add_argument("--clip", default="samples/sample.wav", help="audio clip to benchmark (read only, never written)")
    parser.add_argument("--runs", type=int, default=30, help="passes per configuration")
    parser.add_argument("--reports-dir", default=os.environ.get("REPORTS_DIR", "reports"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    from app.audio import decode
    from app.config import Settings, get_settings
    from app.inference import Predictor

    base = get_settings()
    raw = Path(args.clip).read_bytes()
    clip = decode(raw, target_sr=base.target_sr, max_seconds=base.max_audio_seconds)
    audio_ms = clip.duration_s * 1000.0

    runs: list[ConfigSamples] = []
    predictors: list[Any] = []
    try:
        for name, quantized in ((FP32, False), (INT8_PARALLEL, True)):
            # Bench always measures the local pipeline, even when the service
            # is configured with the gemini backend.
            settings = Settings(quantize_int8=quantized, inference_backend="local")
            predictor = Predictor(settings)
            predictor.load()
            if not predictor.ready:
                log.error("bench.load_failed", extra={"configuration": name})
                return 1
            predictors.append(predictor)
            runs.append(_run_parallel(predictor, raw, args.runs, audio_ms, name, quantized))
            if quantized:
                runs.append(_run_sequential(predictor, raw, args.runs, audio_ms))
    finally:
        for p in predictors:
            p.close()

    config = {
        "runs": args.runs,
        "quantize_int8": base.quantize_int8,
        "torch_threads": base.torch_threads,
        "max_concurrency": base.max_concurrency,
        "inference_timeout_ms": base.inference_timeout_ms,
        "backend": "local",
        "configurations": [s.name for s in runs],
        "sequential_mode": "estimators timed directly in the script (Predictor always uses its thread pool)",
    }
    payload = build_bench_report(
        clip_s=clip.duration_s, samples=runs, chosen=chosen_name(base.quantize_int8), config=config
    )
    report = write_report("bench", payload, args.reports_dir)
    _print_table(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
