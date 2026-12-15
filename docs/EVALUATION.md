# Evaluation Harness Design (bonus)

> **Status:** accepted · **Date:** 2026-12-15 · Implements PLAN phase P6 · Related: [ADR-0006](adr/0006-confidence-calibration.md)
>
> **3-hour build: lite harness only.** It ships §2–§4 data loading and label mapping, plus these §6 metrics: coverage, selective and overall accuracy, confusion matrix, ECE, Brier score, reliability bins and latency. Slices are `all`, `quality:good` and `quality:degraded`. Results are written to **`reports/eval-latest.json`** (`EvalReport` in `openapi.yaml`), and the metrics portal renders them ([METRICS.md](METRICS.md)). **Deferred:** §5 augmentation slices, §7 calibration fitting, PNG plots, risk–coverage sweep.

## 1. Goals

1. Report **accuracy** and **confidence calibration** for gender, age bracket and language on a public dataset (README bonus).
2. Measure **robustness** under call-like degradations: noise, telephony bandwidth, Opus compression, short clips.
3. **Fit calibration**: per-attribute temperature and age σ, written to the `calibration.json` that the service loads.
4. Give evidence for tuning the quality and abstention thresholds (the risk/coverage trade-off).

## 2. Datasets

| Source | Use | How it is obtained |
|---|---|---|
| **Mozilla Common Voice** (CC0) | gender, age decade, locale | Download a locale or release manually from Mozilla (terms must be accepted). The harness reads the extracted folder: `<split>.tsv` + `clips/*.mp3`. |
| **Common Voice 17 parquet mirror** (`fixie-ai/common_voice_17_0`, CC0, ungated) | gender, age decade, locale | **Used for this build** ([PLAN §12 A-002](PLAN.md#a-002-evaluation-data)): the `test-00000` shard for English (863 clips) and for French, German and Spanish (~2,000 each), under `data/cv17/`, read with `--cv-parquet`; MP3 bytes are decoded in memory |
| Generic CSV manifest | any labelled audio (for example FLEURS for more languages, or in-house call samples) | `path,gender,age_bracket,age_years,language,accent,speaker_id` with every label column optional |
| Noise corpus (optional, e.g. MUSAN, CC BY 4.0) | realistic babble and street noise | `--noise-dir`; without it, synthetic pink and brown noise is used |

The harness never downloads data itself, which avoids gated-dataset and terms-of-use problems. The dataset path is always passed in explicitly.

## 3. Label mapping

### Gender (CV `gender` column)

| CV value | Mapped |
|---|---|
| `male`, `male_masculine` | `male` |
| `female`, `female_feminine` | `female` |
| `other`, `intersex`, `transgender`, `non-binary`, `do_not_wish_to_say`, empty | excluded from gender scoring (no binary ground truth) |

### Age (CV `age` column: decades, not brackets)

CV decades (`teens`, `twenties`, `thirties`, `fourties` (CV's spelling), `fifties`, `sixties`, `seventies`, `eighties`, `nineties`) do not line up with the contract brackets, so we report three age metrics:

| Decade | Range | Strict label (unambiguous only) | Lenient accept set |
|---|---|---|---|
| teens | 10–19 | excluded (may include minors) | excluded |
| twenties | 20–29 | `18-30` | {`18-30`} |
| thirties | 30–39 | n/a | {`18-30`, `31-45`} |
| fourties | 40–49 | n/a | {`31-45`, `46-60`} |
| fifties | 50–59 | `46-60` | {`46-60`} |
| sixties | 60–69 | n/a | {`46-60`, `60+`} |
| seventies+ | 70+ | `60+` | {`60+`} |

1. **Strict bracket accuracy** on the unambiguous decades only (twenties, fifties, seventies+).
2. **Lenient bracket accuracy** on all adult decades.
3. **Decade accuracy and MAE** of the raw regressed age against the decade midpoint. This measures the model itself, before the bracket policy.

### Language (CV `locale`, or the manifest's `language`)

Lowercase the primary subtag (`zh-CN` → `zh`, `pa-IN` → `pa`, `sv-SE` → `sv`), then map it to the model's label set. The harness prints any locale with **no** matching model label and leaves it out of the language accuracy.

## 4. Sampling

- `--limit N` total clips with a fixed `--seed`.
- `--balance gender|age|language` stratifies, so the majority class cannot inflate accuracy.
- Splits are **by speaker** (`client_id`): the fit/eval halves for calibration never share a speaker.

## 5. Augmentations (`--augment`, comma-separated)

| Name | Transform |
|---|---|
| `none` | as recorded |
| `snr20`, `snr10`, `snr5`, `snr0` | add noise (corpus or synthetic pink/brown) scaled to the target SNR, measured over VAD-voiced samples |
| `telephony` | 300–3400 Hz band-pass, resample to 8 kHz, μ-law encode and decode (NumPy), back to 16 kHz |
| `opus` | encode and decode through PyAV at 16 kbps Opus |
| `short2s` | crop to the first 2 s of speech |

Every augmentation is a separate slice in the report.

## 6. Metrics

| Metric | Definition |
|---|---|
| **Coverage** | Share of clips where the attribute is not `unknown` |
| **Selective accuracy** | Accuracy on the covered clips |
| **Overall accuracy** | Accuracy with `unknown` counted as wrong |
| Balanced accuracy, macro-F1 | Per attribute, on covered clips |
| Confusion matrix | Including an `unknown` column |
| **ECE** | 15 equal-width bins: `Σ |acc_bin − conf_bin| · n_bin / N`, computed on the top-1 confidence **before** abstention (so calibration is judged on every clip) and after the quality cap |
| **Brier score** | Multiclass, on the probability vectors from `to_probs()` |
| Reliability table | Per bin: count, mean confidence, accuracy (optional PNG with `--plots`) |
| Risk–coverage | Selective accuracy and coverage at thresholds 0.3…0.9; used to pick `*_MIN_CONF` |
| Quality distribution | Share of `good`/`degraded`/`insufficient` per augmentation |
| Latency | p50/p95 of `processing_ms` and of each stage |
| Slices | By true gender, age decade, CV `accents`, augmentation |

## 7. Calibration fitting (`--fit-calibration PATH`)

1. Split the loaded clips 50/50 by speaker into fit and eval halves.
2. **Temperature** per classifier (gender, language): grid search over `T ∈ [0.5, 5.0]` in steps of 0.05, minimising the NLL of the true label on the fit half.
3. **Age σ**: grid search over `σ ∈ [4, 20]` years, maximising `Σ log(Φ((hi−μ)/σ) − Φ((lo−μ)/σ))` over the true decade intervals.
4. Report ECE and Brier score **before vs after** on the eval half.
5. Write `calibration.json` (format in [LLD §8.1](LLD.md#81-temperature-scaling)) with `fitted_on`, `n` and `created`.

## 8. CLI

```bash
python -m scripts.eval \
  --cv-parquet data/cv17/en/test-00000-of-00019.parquet data/cv17/fr/test-00000-of-00008.parquet \
  --limit 600 --balance gender --seed 13 \
  --attributes gender,age,language \
  --augment none,snr10,snr5,telephony,opus \
  --report out/eval-report.json \
  --fit-calibration out/calibration.json
```

| Flag | Default | Notes |
|---|---|---|
| `--cv-parquet` / `--cv-dir` / `--manifest` | one required | this build uses the parquet shards |
| `--split` | `test` | CV TSV name |
| `--target` | in-process | `http://host:8000` evaluates a running service over HTTP, including the transport |
| `--workers` | 1 | In-process concurrency (keep at 1 for latency numbers) |
| `--plots` | off | Reliability diagrams as PNG (needs matplotlib) |

Example console output (layout only; real numbers come from the run):

```text
attribute   slice       n    coverage  sel_acc  overall  bal_acc  ECE    Brier
gender      none        600  0.97      0.95     0.92     0.95     0.03   0.08
gender      snr5        600  0.81      0.90     0.73     0.89     0.06   0.15
age(strict) none        212  0.74      0.58     0.43     0.52     0.07   0.55
language    none        600  0.88      0.93     0.82     0.90     0.04   0.12
latency     none        600  p50=212ms  p95=341ms
```

## 9. Acceptance targets (tentative; they confirm the design, they are not promises)

| Attribute | Clean (`none`) | Noisy (`snr5`) |
|---|---|---|
| Gender | selective acc ≥ 0.92 at coverage ≥ 0.90 | selective acc ≥ 0.85 |
| Age (strict) | selective acc ≥ 0.50 | n/a; report only |
| Language (10-locale subset) | selective acc ≥ 0.85 | selective acc ≥ 0.75 |
| Calibration | ECE ≤ 0.05 after fitting, for every attribute | ECE ≤ 0.08 |
| Latency | p95 ≤ 500 ms for 5 s clips | same |

## 10. Limitations

- Common Voice is **read** speech recorded on varied microphones; calls are spontaneous and often narrowband. The `telephony` slice approximates this, but cannot replace real call data.
- CV demographic labels are self-reported and sparse; age has strong class imbalance (twenties dominate).
- The audeering model was trained partly on Common Voice, so clean-CV accuracy may be **optimistic**. Use a CV release or locale newer than its training data, and report this caveat beside the numbers.
- Privacy: clips are read in place and never copied; the report holds only labels, metrics and clip IDs.
