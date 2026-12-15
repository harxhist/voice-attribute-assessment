# Metrics Catalog and Portal

> **Status:** accepted · **Date:** 2026-12-15 · Implements PLAN phase P9 · Decision: [ADR-0011](adr/0011-metrics-portal-in-process.md) · Design: [LLD §15](LLD.md#15-metrics-registry-and-portal)

Every pipeline choice in this repo should be **measured, quantified and justified** by a number. This page lists those numbers, where each comes from, its target, and the decision it backs. The **metrics portal** (`GET /portal`) shows them all on one page.

## 1. Sources

| Source | Produced by | Scope | Where the portal reads it |
|---|---|---|---|
| **Live** | `MetricsRegistry` inside the service | Rolling window of the last `STATS_WINDOW` (1000) requests, plus counters since start | `GET /stats` (polled every 2 s) |
| **Bench** | `python -m scripts.bench` | Fixed clip, N runs per configuration (fp32/int8, parallel/sequential) | `GET /reports/bench-latest.json` |
| **Eval** | `python -m scripts.eval [--backend gemini]` | Labelled dataset (Common Voice or a manifest); run once per backend | `GET /reports/eval-latest.json` (local), `GET /reports/eval-gemini-latest.json` (Gemini via the Dialflo gateway) |
| **Load** | `python -m scripts.loadgen` | Concurrent requests against a running service | `GET /reports/load-latest.json` |

The scripts write JSON into `reports/` (git-ignored, aggregates only). A missing report shows as an empty panel with the command that produces it.

## 2. Catalog

### A. Latency and performance

| Metric | Definition | Unit | Source | Target | Justifies |
|---|---|---|---|---|---|
| `latency_ms.total` | Server `processing_ms`: p50 / p95 / p99 / max | ms | live, bench, load | **p95 < 500 on a 5 s clip** | The README latency requirement |
| `latency_ms.<stage>` | `decode`, `preprocess`, `quality`, `age_gender`, `language`, `gemini` (gateway backend), `policy` | ms | live, bench | age_gender p95 < 300 | Where the time goes; 6-layer model vs 24-layer; int8 on or off |
| `rtf` | Real-time factor = `processing_ms / audio_ms` | ratio | live, bench | < 0.10 | Headroom for real-time use |
| `queue_wait_ms` | Time spent waiting for the limiter | ms | live, load | p95 < 100 at nominal load | `MAX_CONCURRENCY` and `QUEUE_TIMEOUT_MS` tuning |
| `throughput_rps_1m` | Completed requests per second over the last minute | req/s | live | n/a; observed | Capacity planning |
| `max_rps_at_slo` | Highest offered load that keeps p95 < 500 ms with no 503s | req/s | load | ≥ 4 per 4-vCPU container | Scale-out sizing; [ADR-0007](adr/0007-cpu-inference-concurrency.md) |
| `rejected.*` | 503 `overloaded` / `model_loading`, 413 counts | count | live, load | 0 at nominal load | Admission control behaves as designed |
| `inflight` | Requests currently inferring | count | live | ≤ `MAX_CONCURRENCY` | Limiter health |
| `startup.model_load_ms.*`, `time_to_ready_ms` | Per-model load time, process start to `/readyz` 200 | ms | live | ready < 60 000 | Baked weights and warm-up ([ADR-0010](adr/0010-bake-weights-offline-runtime.md)) |
| `system.rss_mb` | Resident memory | MB | live | < 3072 (`mem_limit`) | Container sizing |

### B. Input quality (no ground truth needed)

| Metric | Definition | Source | Target / alert | Justifies |
|---|---|---|---|---|
| `quality.{good,degraded,insufficient}` | Share of requests per label | live, eval | alert if `insufficient` > 20 % | The quality gate ([ADR-0005](adr/0005-quality-gate-and-abstention.md)); upstream audio health |
| `reasons.*` | Count per reason code (`low_snr`, `short_speech`, …) | live, eval | n/a | Why audio is degraded; tuning thresholds |
| `snr_db`, `voiced_s` histograms | Distribution over the window | live | n/a | Whether the thresholds sit at sensible points |

### C. Outcomes (no ground truth needed)

| Metric | Definition | Source | Target | Justifies |
|---|---|---|---|---|
| `attributes.<attr>.coverage` | Share of responses that are not `unknown` | live, eval | gender ≥ 0.90, language ≥ 0.85 on `good` audio | Abstention thresholds are not over-cautious |
| `attributes.<attr>.confidence_hist` | 10-bin histogram of non-`unknown` confidences | live | n/a | Confidence spread; drift |
| `counters.estimator_errors` / `estimator_timeouts` | Count | live | 0 | Per-attribute isolation ([ADR-0001](adr/0001-all-three-attributes-behind-estimator-interface.md)) |
| `counters.decode_errors` | Count of `decode_error` | live | low; investigate spikes | Codec coverage ([ADR-0004](adr/0004-in-memory-decoding-pyav.md)) |
| `attributes.<attr>.label_counts` | Predicted label distribution; **off by default** (`STATS_LABEL_COUNTS=true` to enable) | live | n/a | Bias and drift monitoring, opt-in (see Privacy) |

### D. Accuracy and calibration (ground truth from eval)

| Metric | Definition | Target (clean) | Justifies |
|---|---|---|---|
| Selective accuracy | Accuracy on non-`unknown` | gender ≥ 0.92 · age (strict) ≥ 0.50 · language ≥ 0.85 | Model choices ([ADR-0002](adr/0002-age-gender-audeering-wav2vec2.md), [ADR-0003](adr/0003-language-id-voxlingua107-ecapa.md)) |
| Overall accuracy | `unknown` counted as wrong | n/a | Coverage and accuracy trade-off |
| Balanced accuracy, macro-F1, confusion matrix | Per attribute | n/a | Class imbalance and bias |
| **ECE** (15 bins) | Expected calibration error | ≤ 0.05 after fitting (deferred); report raw | Whether `confidence` can be trusted ([ADR-0006](adr/0006-confidence-calibration.md)) |
| Brier score | Multiclass | n/a | Probability quality |
| Reliability table | Per-bin confidence vs accuracy | n/a | Visual calibration check |
| Age MAE | Regressed age vs decade midpoint | ≤ 10 years | Gaussian σ assumption |
| Accuracy by quality label | Selective accuracy on `good` vs `degraded` | good > degraded | **The quality gate separates reliable from unreliable audio** |

### E. Robustness (eval augmentations, deferred in the 3-hour build)

Accuracy, coverage and ECE per augmentation slice (`snr10`, `snr5`, `telephony`, `opus`) show how gracefully the pipeline degrades. See [EVALUATION §5](EVALUATION.md#5-augmentations---augment-comma-separated).

## 3. SLO scorecard (top of the portal)

Each check shows **pass / fail / no data**, the measured value and its source.

| Check | Threshold | Source |
|---|---|---|
| Latency p95 (5 s clip) | < 500 ms | bench (authoritative), live (indicative) |
| Real-time factor p95 | < 0.10 | bench |
| Time to ready | < 60 s | live |
| 503 rate at nominal load | 0 % | load |
| Estimator errors and timeouts | 0 | live |
| Gender selective accuracy | ≥ 0.92 | eval |
| Language selective accuracy | ≥ 0.85 | eval |
| Age strict selective accuracy | ≥ 0.50 | eval |
| ECE (each attribute) | ≤ 0.05 | eval |
| Insufficient-audio share | ≤ 20 % | live |

## 4. Justification matrix

| Decision | Evidence shown in the portal |
|---|---|
| 6-layer wav2vec2 (not 24-layer) | Bench `age_gender` p95 against the budget; eval accuracy |
| int8 on or off | Bench latency delta vs eval accuracy delta |
| Parallel estimators | Bench parallel vs sequential end-to-end p95 |
| In-memory PyAV decode | `decode` p95 by container (bench) |
| Quality gate and degraded cap | Eval accuracy by quality label; live quality distribution |
| Abstention thresholds | Eval coverage vs selective accuracy; live coverage |
| `MAX_CONCURRENCY=2` | Load `max_rps_at_slo` and queue wait |

## 5. Computation

- Percentiles use nearest-rank over the rolling window (`STATS_WINDOW` most recent requests). They are `null` when the window is empty.
- Counters are cumulative since process start and reset on restart. Nothing is persisted.
- `throughput_rps_1m` = completed requests with `ts` in the last 60 s, divided by 60.
- WebSocket inferences are recorded with `channel="ws"` and contribute to the latency and quality metrics.

## 6. Privacy

`/stats` and the reports hold **aggregates only**: counts, percentiles and histograms. They never contain audio, file names, `contact_id`, per-request records or, by default, predicted labels. The rolling window holds numeric per-request records in memory only and is never exposed raw. See [PRIVACY.md](PRIVACY.md).
