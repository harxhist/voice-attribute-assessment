"""Offline accuracy and calibration eval on labelled speech (LLD §15.2).

    python -m scripts.eval --cv-parquet data/cv17/en/test-*.parquet [...] --limit 400 --seed 13
    python -m scripts.eval --manifest clips.csv --limit 100
    python -m scripts.eval --cv-parquet [...] --backend gemini --limit 60   (eval-gemini-latest.json)
Lite harness per docs/EVALUATION.md §1: label mapping (§3), coverage,
accuracies, macro-F1, confusion (with an `unknown` column), 15-bin ECE +
reliability bins, Brier, age MAE and latency by predicted quality; §5 and §7
deferred. Privacy: audio stays in memory; reports/logs hold aggregates only.
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import random
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

from app.types import AttributeProbs
from scripts.report_io import percentiles, write_report

log = logging.getLogger(__name__)

# ---------- Label mapping (EVALUATION §3) ----------
# Gender values outside the map (other, intersex, transgender, non-binary,
# do_not_wish_to_say, empty) have no binary ground truth and are excluded. CV
# decades: strict labels only for twenties/fifties/seventies+; teens never.
GENDER_MAP = {"male": "male", "male_masculine": "male", "female": "female", "female_feminine": "female"}
AGE_DECADES: dict[str, tuple[str | None, float | None]] = {  # decade -> (strict bracket, midpoint)
    "teens": (None, None), "twenties": ("18-30", 24.5), "thirties": (None, 34.5),
    "fourties": (None, 44.5), "forties": (None, 44.5), "fifties": ("46-60", 54.5),
    "sixties": (None, 64.5), "seventies": ("60+", 74.5), "eighties": ("60+", 84.5),
    "nineties": ("60+", 94.5),
}


def map_gender(value: str) -> str | None:
    """CV `gender` -> binary ground truth; excluded values -> None."""
    return GENDER_MAP.get((value or "").strip().lower())


def resolve_age(value: str, *, bracket_values: bool = False) -> tuple[str | None, float | None]:
    """Age label -> (strict bracket, decade midpoint); manifests may carry brackets."""
    v = (value or "").strip().lower()
    if v in AGE_DECADES:
        return AGE_DECADES[v]
    return (v, None) if bracket_values and v in {"18-30", "31-45", "46-60", "60+"} else (None, None)


def primary_subtag(locale: str) -> str:
    """`zh-CN` -> `zh`: lowercase primary language subtag."""
    v = (locale or "").strip().lower()
    return v.replace("_", "-").split("-")[0] if v else ""


def map_locale(locale: str, model_codes: Sequence[str] | None) -> str | None:
    """Locale -> the model's language code; None when no label matches."""
    sub = primary_subtag(locale)
    return sub if sub and (model_codes is None or sub in model_codes) else None


def per_file_quota(limit: int, locales: Sequence[str]) -> list[int]:
    """Per-file clip budget; English (the gender/age shard) weighs 5, others 1."""
    weights = [5 if loc == "en" else 1 for loc in locales] or [1]
    total = sum(weights)
    quotas = [limit * w // total for w in weights]
    for i in sorted(range(len(quotas)), key=lambda j: (-weights[j], j)):
        if sum(quotas) < limit:
            quotas[i] += 1
    return quotas


# ---------- Records and metrics ----------
ECE_BINS = 15
STAGES = ("decode", "preprocess", "quality", "age_gender", "language", "gemini", "policy")
SLICES: dict[str, str | None] = {"all": None, "quality:good": "good", "quality:degraded": "degraded"}
_ATTR_FIELDS = {
    "gender": ("gender_true", "gender_pred", "gender_conf", "gender_probs"),
    "age_bracket": ("age_true", "age_pred", "age_conf", "age_probs"),
    "language": ("lang_true", "lang_pred", "lang_conf", "lang_probs"),
}


@dataclass(slots=True)
class EvalClip:
    """One analysed clip: ground truth (where labelled) plus predictions."""

    quality: str
    gender_true: str | None = None
    age_true: str | None = None
    age_ref_years: float | None = None  # decade midpoint (CV) or exact age (manifest)
    lang_true: str | None = None
    gender_pred: str = "unknown"; gender_conf: float = 0.0
    age_pred: str = "unknown"; age_conf: float = 0.0
    lang_pred: str = "unknown"; lang_conf: float = 0.0
    gender_probs: AttributeProbs | None = None; age_probs: AttributeProbs | None = None
    lang_probs: AttributeProbs | None = None
    age_years: float | None = None
    timings_ms: dict[str, int] = field(default_factory=dict)
    wall_ms: float = 0.0


def _mean(xs: Sequence[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def _calibration_pair(clip: EvalClip, attr: str, degraded_factor: float) -> tuple[float, bool] | None:
    """(confidence, top-1 correct) per clip for ECE/reliability; None without
    probs/labels. Non-unknown uses the *decided* confidence (the ticket's
    choice); unknown keeps its pre-abstention top-1 (max_conf cap, degraded
    factor), so calibration is judged on every clip (EVALUATION §6).
    """
    true_f, pred_f, conf_f, probs_f = _ATTR_FIELDS[attr]
    probs: AttributeProbs | None = getattr(clip, probs_f)
    true: str | None = getattr(clip, true_f)
    if probs is None or true is None:
        return None
    k = int(max(range(len(probs.probs)), key=lambda i: probs.probs[i]))
    conf = min(float(probs.probs[k]), probs.max_conf)
    if clip.quality == "degraded":
        conf *= degraded_factor
    if getattr(clip, pred_f) != "unknown":
        conf = float(getattr(clip, conf_f))
    return conf, probs.labels[k] == true


def _brier(probs: AttributeProbs, true: str) -> float:
    return sum((p - (1.0 if lab == true else 0.0)) ** 2 for lab, p in zip(probs.labels, probs.probs))


def ece_and_bins(
    pairs: Sequence[tuple[float, bool]], bins: int = ECE_BINS
) -> tuple[float | None, list[dict[str, Any]]]:
    """ECE = sum(|acc_bin - conf_bin| * n_bin / N) over equal-width bins."""
    counts, confs, hits = [0] * bins, [0.0] * bins, [0] * bins
    for conf, ok in pairs:
        b = min(int(conf * bins), bins - 1)
        counts[b] += 1; confs[b] += conf; hits[b] += int(ok)
    n = sum(counts)
    ece = None if not n else sum(
        abs(hits[i] / counts[i] - confs[i] / counts[i]) * counts[i] / n
        for i in range(bins) if counts[i]
    )
    table = [
        {"bin_lo": i / bins, "bin_hi": (i + 1) / bins, "n": counts[i],
         "mean_conf": confs[i] / counts[i] if counts[i] else None, "acc": hits[i] / counts[i] if counts[i] else None}
        for i in range(bins)
    ]
    return ece, table


def confusion(rows: Sequence[tuple[str, str]]) -> dict[str, Any]:
    """Square matrix, rows = true labels, columns = predicted (`unknown` last)."""
    labels = sorted(({t for t, _ in rows} | {p for _, p in rows}) - {"unknown"}) + ["unknown"]
    index = {lab: i for i, lab in enumerate(labels)}
    matrix = [[0] * len(labels) for _ in labels]
    for true, pred in rows:
        matrix[index[true]][index[pred]] += 1
    return {"labels": labels, "matrix": matrix}


def _balanced_acc(rows: Sequence[tuple[str, str]]) -> float | None:
    if not rows:
        return None
    recalls = [sum(p == c for t, p in rows if t == c) / sum(t == c for t, _ in rows) for c in sorted({t for t, _ in rows})]
    return sum(recalls) / len(recalls)


def _macro_f1(rows: Sequence[tuple[str, str]]) -> float | None:
    if not rows:
        return None
    scores = []
    for c in sorted({t for t, _ in rows} | {p for _, p in rows}):
        tp = sum(t == c and p == c for t, p in rows)
        denom = 2 * tp + sum(t != c and p == c for t, p in rows) + sum(t == c and p != c for t, p in rows)
        scores.append(2 * tp / denom if denom else 0.0)
    return sum(scores) / len(scores)


def slice_metrics(clips: Sequence[EvalClip], attr: str, degraded_factor: float) -> dict[str, Any]:
    """`EvalSlice` over clips that all carry ground truth for `attr`."""
    true_f, pred_f, _conf_f, probs_f = _ATTR_FIELDS[attr]
    rows = [(getattr(c, true_f), getattr(c, pred_f)) for c in clips]
    covered = [(t, p) for t, p in rows if p != "unknown"]
    pairs = [pair for c in clips if (pair := _calibration_pair(c, attr, degraded_factor)) is not None]
    briers = [_brier(p, t) for c in clips
              if (p := getattr(c, probs_f)) is not None and (t := getattr(c, true_f)) is not None]
    ece, reliability = ece_and_bins(pairs)
    n = len(clips)
    return {
        "n": n, "coverage": len(covered) / n if n else None,
        "selective_acc": _mean([t == p for t, p in covered]),
        "overall_acc": _mean([t == p for t, p in rows]),
        "balanced_acc": _balanced_acc(covered), "macro_f1": _macro_f1(covered),
        "ece": ece, "brier": _mean(briers),
        "confusion": confusion(rows), "reliability": reliability,
    }


def build_eval_report(*, dataset: str, clips: Sequence[EvalClip], config: Mapping[str, Any],
                      degraded_factor: float = 0.8) -> dict[str, Any]:
    """Assemble the `EvalReport` payload (validated in tests/test_reports.py)."""
    latency: dict[str, Any] = {"total": percentiles([c.wall_ms for c in clips])}
    for stage in STAGES:
        if xs := [float(c.timings_ms[stage]) for c in clips if stage in c.timings_ms]:
            latency[stage] = percentiles(xs)
    attributes: dict[str, Any] = {}
    for attr in ("gender", "age_bracket", "language"):
        scored = [c for c in clips if getattr(c, _ATTR_FIELDS[attr][0]) is not None]
        slices = {name: slice_metrics([c for c in scored if quality is None or c.quality == quality], attr, degraded_factor)
                  for name, quality in SLICES.items()}
        entry: dict[str, Any] = {"slices": slices}
        if attr == "age_bracket":
            errs = [abs(c.age_years - c.age_ref_years) for c in clips if c.age_years is not None and c.age_ref_years is not None]
            entry["age_mae_years"] = _mean(errs)
        attributes[attr] = entry
    return {"dataset": dataset, "n": len(clips), "attributes": attributes, "latency_ms": latency, "config": dict(config)}


# ---------- Data loading ----------
def _load_cv_sources(files: Sequence[Path], limit: int, rng: random.Random) -> tuple[list[dict[str, Any]], str]:
    """Sample `limit` clips across CV17 shards (per_file_quota), teens never sampled."""
    import pyarrow.parquet as pq  # requirements-eval.txt

    locales_of = lambda f: next((v for v in pq.read_table(str(f), columns=["locale"]).column("locale").to_pylist() if v), "")
    file_locales = [locales_of(f) for f in files]
    sources: list[dict[str, Any]] = []
    for path, file_locale, quota in zip(files, file_locales, per_file_quota(limit, file_locales)):
        sources += _read_parquet_rows(path, quota, prefer_labelled=file_locale == "en", rng=rng)
    return sources, "common_voice_17_0 " + "+".join(sorted({r["locale"] for r in sources})) + " test"


def _read_parquet_rows(path: Path, quota: int, *, prefer_labelled: bool,
                       rng: random.Random) -> list[dict[str, Any]]:
    """Read one shard; `prefer_labelled` keeps rows with binary gender + adult
    age labels (the English shard carries the gender/age sample). The parquet
    `path` column (clip file names) is never read; audio stays in memory.
    """
    import pyarrow.parquet as pq  # requirements-eval.txt

    table = pq.read_table(str(path), columns=["audio", "age", "gender", "locale"])
    ages, genders, locales = (table.column(c).to_pylist() for c in ("age", "gender", "locale"))
    labelled = lambda i: map_gender(genders[i]) is not None and resolve_age(ages[i])[1] is not None
    candidates = [i for i in range(table.num_rows) if ages[i] != "teens" and (not prefer_labelled or labelled(i))]
    if quota <= 0 or not candidates:
        return []
    picked = rng.sample(candidates, min(quota, len(candidates)))
    audios = table.take(picked).column("audio").to_pylist()
    file_locale = next((v for v in locales if v), "")
    return [{"audio": a["bytes"], "gender": genders[i], "age": ages[i], "locale": locales[i] or file_locale}
            for i, a in zip(picked, audios)]


def _read_manifest_rows(path: Path, limit: int, rng: random.Random) -> tuple[list[dict[str, Any]], str]:
    """CSV manifest: `path` plus optional gender, age_bracket, age_years, language."""
    with path.open(newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("path")]
    out = []
    for r in (rng.sample(rows, min(limit, len(rows))) if limit > 0 else []):
        years = (r.get("age_years") or "").strip()
        out.append({
            "audio": Path(r["path"]).read_bytes(), "gender": r.get("gender", ""),
            "age": r.get("age_bracket", ""), "locale": r.get("language", ""), "manifest": True,
            "age_years": float(years) if years else None,
        })
    return out, f"manifest {path.name}"


def _language_codes(model_dir: Path) -> tuple[str, ...] | None:
    """The VoxLingua107 label set parsed from the label encoder text file."""
    path = Path(model_dir) / "voxlingua107" / "label_encoder.txt"
    if not path.is_file():
        log.warning("eval.language_labels_missing")
        return None
    codes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if "'" in line and (code := line.split("'")[1].split(":")[0].strip()):  # "'ab: Abkhazian' => 0"
            codes.append(code)
    return tuple(codes)


# ---------- Pipeline driver ----------
def _to_clip(src: Mapping[str, Any], result: Any, details: Any, codes: Sequence[str] | None, wall_ms: float) -> EvalClip:
    age_true, age_ref = resolve_age(src["age"], bracket_values=bool(src.get("manifest")))
    if src.get("age_years") is not None:
        age_ref = float(src["age_years"])  # manifest: exact age beats the decade midpoint
    return EvalClip(
        quality=result.quality.label if result.quality is not None else "insufficient",
        gender_true=map_gender(src["gender"]), age_true=age_true, age_ref_years=age_ref,
        lang_true=map_locale(src.get("locale", ""), codes), gender_pred=result.gender.prediction,
        gender_conf=result.gender.confidence, age_pred=result.age_bracket.prediction,
        age_conf=result.age_bracket.confidence, lang_pred=result.language.prediction,
        lang_conf=result.language.confidence, gender_probs=details.gender,
        age_probs=details.age_bracket, lang_probs=details.language,
        age_years=details.age_years, timings_ms=dict(result.timings_ms), wall_ms=wall_ms,
    )


def _analyze_sources(sources: Sequence[dict[str, Any]], predictor: Any,
                     codes: Sequence[str] | None) -> list[EvalClip]:
    """Analyze every clip through Predictor.analyze_detailed; one failure never stops the run."""
    clips = []
    for i, src in enumerate(sources):
        t0 = perf_counter()
        try:
            result, details = predictor.analyze_detailed(src["audio"])
        except Exception:
            log.exception("eval.clip_failed", extra={"index": i})
            continue
        finally:
            src["audio"] = b""  # drop the only reference to the audio bytes
        clips.append(_to_clip(src, result, details, codes, (perf_counter() - t0) * 1000.0))
        if (i + 1) % 50 == 0: log.info("eval.progress", extra={"done": i + 1, "total": len(sources)})
    return clips


def _print_summary(report: Mapping[str, Any], unmapped: Sequence[str]) -> None:
    """Console table: metrics per attribute and slice, then latency and notes."""
    num = lambda v: "-" if v is None else f"{v:.3f}"
    cols = ("coverage", "selective_acc", "overall_acc", "balanced_acc", "macro_f1", "ece", "brier")
    print(f"\neval: {report['dataset']}  n={report['n']}  backend={report['config'].get('backend')}")
    print(f"{'attribute':<12} {'slice':<16} {'n':>4}  " + "  ".join(f"{c:>10}" for c in cols))
    for attr, entry in report["attributes"].items():
        for name, m in entry["slices"].items():
            print(f"{attr:<12} {name:<16} {m['n']:>4}  " + "  ".join(f"{num(m[c]):>10}" for c in cols))
        if attr == "age_bracket" and entry.get("age_mae_years") is not None:
            print(f"age_mae_years (regressed age vs decade midpoint): {entry['age_mae_years']:.2f}")
    print("latency (ms): " + "  ".join(f"{s} p50={p['p50']:.0f} p95={p['p95']:.0f}" for s, p in report["latency_ms"].items() if p["p50"] is not None))
    if unmapped:
        print("locales without a model label (skipped for language): " + " ".join(unmapped))


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline accuracy and calibration eval.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cv-parquet", nargs="+", metavar="PARQUET", help="Common Voice 17 test shard(s)")
    source.add_argument("--manifest", metavar="CSV", help="manifest: path + optional gender,age_bracket,age_years,language")
    parser.add_argument("--limit", type=int, default=400, help="total clips (default 400: ~250 en + ~50 each other locale)")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--backend", choices=("local", "gemini"), default="local", help="gemini: keep --limit small (~5-9 s per clip)")
    parser.add_argument("--reports-dir", default=os.environ.get("REPORTS_DIR", "reports"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    from app.config import Settings, get_settings
    from app.inference import Predictor

    base = get_settings()
    settings = Settings(inference_backend="gemini") if args.backend == "gemini" else base
    try:
        if args.cv_parquet:
            sources, dataset = _load_cv_sources([Path(p) for p in args.cv_parquet], args.limit, random.Random(args.seed))
        else:
            sources, dataset = _read_manifest_rows(Path(args.manifest), args.limit, random.Random(args.seed))
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    codes = _language_codes(base.model_dir)
    predictor = Predictor(settings)
    predictor.load()
    if not predictor.ready:
        log.error("eval.models_not_ready")
        return 1
    try:
        clips = _analyze_sources(sources, predictor, codes)
    finally:
        predictor.close()
    unmapped = sorted({s["locale"] for s in sources if s.get("locale") and map_locale(s["locale"], codes) is None})
    config = {
        "backend": args.backend, "backend_effective": predictor.backend,
        "gemini_fallbacks": predictor.gemini_fallbacks, "limit": args.limit, "seed": args.seed,
        "clips_analyzed": len(clips), "clips_per_locale": dict(sorted(Counter(r["locale"] for r in sources if r.get("locale")).items())),
        "quantize_int8": settings.quantize_int8, "torch_threads": settings.torch_threads,
        "thresholds": {"gender_min_conf": settings.gender_min_conf, "age_min_conf": settings.age_min_conf,
                       "language_min_conf": settings.language_min_conf, "degraded_conf_factor": settings.degraded_conf_factor},
        "ece_confidence": "decided for non-unknown; pre-abstention top-1 (cap + degraded factor) otherwise",
        "age_mae": "regressed age vs CV decade midpoint over all adult decades",
    }
    payload = build_eval_report(dataset=dataset, clips=clips, config=config, degraded_factor=settings.degraded_conf_factor)
    name = "eval-gemini" if args.backend == "gemini" else "eval"
    report = write_report("eval", payload, args.reports_dir, name=name)
    _print_summary(report, unmapped)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
