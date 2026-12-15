# Test Plan

> **Status:** accepted · **Date:** 2026-12-15 · Related: [PLAN](PLAN.md) · [Contract](contract/API_CONTRACT.md) · [Requirements](REQUIREMENTS.md)

## 1. Strategy

```mermaid
flowchart TB
  E2E["Manual E2E: UI record and upload in Chrome and Safari, docker smoke"]
  INT["Integration: API, WS and contract tests with real or fake predictor"]
  UNIT["Unit: decode, quality, calibration, policy, streaming buffer"]
  E2E --- INT --- UNIT
```

- **Most tests need no model weights.** Estimators are injected, so unit and API tests use `FakeEstimator`s with fixed outputs and `FakeVAD` segments.
- Real-model tests are marked `@pytest.mark.models` and skip when `MODEL_DIR` is missing. Tests that need real speech use `samples/sample.wav` and skip when it is absent.
- No audio is committed. Test signals are **generated** (harmonic "voice-like" tones with syllable-rate modulation plus noise) and encoded into each container in memory with PyAV.
- Coverage target: **≥ 80 %** of `app/`, excluding model-architecture code in `app/estimators/age_gender.py`.
- **3-hour build:** only the IDs listed per phase in [§4](#4-entry-and-exit-criteria-per-phase) are in scope. Cases marked *deferred* belong to deferred features ([PLAN §2](PLAN.md#2-scope-for-the-3-hour-build)).

```bash
pytest -m "not models" --cov=app --cov-report=term-missing   # fast, CI default
pytest -m models                                             # needs weights + samples/sample.wav
python -m scripts.bench --clip samples/sample.wav --runs 50  # performance gate
```

## 2. Fixtures (`tests/conftest.py`)

| Fixture | Provides |
|---|---|
| `synth_voice(f0=120, seconds=5, sr=16000, snr_db=None)` | Harmonic signal with a 4 Hz amplitude envelope, plus optional pink noise at an SNR |
| `encode(wave, fmt)` | In-memory bytes for `wav`, `wav_mulaw8k`, `mp3`, `flac`, `ogg_opus`, `webm_opus`, `mp4_aac` |
| `fake_vad(segments)` | A VAD that returns the given speech segments (deterministic quality tests) |
| `fake_predictor(**raws)` | A `Predictor` with fake estimators returning fixed raw outputs; `delay_ms`, `raises` options |
| `client(fake_predictor)` | `TestClient` with the app's predictor overridden and `ready=True` |
| `openapi_schema(name)` | A JSON-Schema validator for a component of `docs/contract/openapi.yaml` (refs resolved locally only) |
| `tmp_watch` | Snapshot of the files in `/tmp` and the CWD before and after a test (privacy) |

## 3. Test cases

### 3.1 Audio decode: `tests/test_audio.py`

| ID | Case | Expectation |
|---|---|---|
| TC-A1 | Each container (`wav`, `mp3`, `flac`, `ogg_opus`, `webm_opus`, `mp4_aac`) | Decodes to float32 mono at 16 kHz; duration within ±50 ms of the source |
| TC-A2 | 8 kHz μ-law WAV | `source_sr == 8000`; output at 16 kHz |
| TC-A3 | 44.1 kHz stereo | Downmixed to mono, resampled |
| TC-A4 | Empty bytes | `DecodeError("empty")` |
| TC-A5 | Random bytes / truncated MP3 header | `DecodeError`, never another exception type |
| TC-A6 | Video file with no audio stream | `DecodeError("no_audio_stream")` |
| TC-A7 | 120 s file with `MAX_AUDIO_SECONDS=60` | Exactly 60 s decoded; returns quickly |
| TC-A8 | `preprocess` on a 30 Hz rumble plus a 200 Hz tone | Rumble reduced by ≥ 12 dB; tone kept within ±1 dB |

### 3.2 Quality gate: `tests/test_quality.py`

| ID | Case | Expectation |
|---|---|---|
| TC-Q1 | 5 s, 4 s voiced, clean | `good`, no reasons |
| TC-Q2 | 0.3 s clip | `insufficient`, `too_short` |
| TC-Q3 | Digital silence | `insufficient`, `silence` |
| TC-Q4 | Noise only (VAD finds no speech) | `insufficient`, `no_speech` |
| TC-Q5 | Voice at 5 dB SNR | `degraded`, `low_snr` |
| TC-Q6 | Voice at −3 dB SNR | `insufficient`, `very_low_snr` |
| TC-Q7 | 3 % of samples clipped | `degraded`, `clipping` |
| TC-Q8 | Telephony band-limited input | `degraded`, `narrowband` |
| TC-Q9 | 1.5 s voiced | `degraded`, `short_speech` |
| TC-Q10 | 20 s voiced | Speech window is exactly `ANALYSIS_WINDOW_S` long |
| TC-Q11 | Several reasons at once | Every reason is listed |

### 3.3 Calibration and policy: `tests/test_calibration.py`

| ID | Case | Expectation |
|---|---|---|
| TC-P1 | Age μ = 38, σ = 10 | `31-45`, 0.56 ± 0.01 (LLD worked example) |
| TC-P2 | Age bracket probabilities | Sum to 1 − p_child; 60 belongs to `46-60` |
| TC-P3 | Gender p_child = 0.6 | `unknown`, 0.0 |
| TC-P4 | Gender p = (0.05, 0.90, 0.05), degraded | `male`, 0.72 |
| TC-P5 | Confidence below the threshold | `unknown`, 0.0 |
| TC-P6 | Temperature T = 2 | Top-1 confidence is lower; the argmax does not change |
| TC-P7 (*deferred*) | `LANGUAGE_CANDIDATES=en,hi` | Only `en`/`hi`/`unknown` returned; renormalised |
| TC-P8 (*deferred*) | Pitch fallback F0 = 110 Hz | `male`, confidence ≤ 0.75 |
| TC-P9 | `calibration.json` missing or invalid | Defaults are used; a warning is logged |
| TC-P10 | Property test (Hypothesis): random probability vectors | Invariants hold (`unknown` ⇔ 0; 0 ≤ conf ≤ 1) |

### 3.4 Predictor: `tests/test_inference.py`

| ID | Case | Expectation |
|---|---|---|
| TC-I1 | All estimators succeed | Every attribute populated |
| TC-I2 | Age/gender raises | Gender and age `unknown` (pitch fallback deferred); language intact; `estimator.error` logged |
| TC-I3 | Language takes longer than `INFERENCE_TIMEOUT_MS` | Language `unknown`; response time ≈ the deadline; `estimator.timeout` logged |
| TC-I4 | Insufficient quality | No estimator called (spy) |
| TC-I5 | `load()` failure | `ready` stays False; CRITICAL log |
| TC-I6 (`models`) | `samples/sample.wav` | All three attributes not `unknown`; quality `good` or `degraded` |

### 3.5 API: `tests/test_api.py` (plus the existing `tests/test_analyze.py`)

| ID | Case | Expectation |
|---|---|---|
| TC-API1 | `/healthz` | 200 `{"ok": true}` |
| TC-API2 | `/readyz` before and after load | 503 problem, then 200 |
| TC-API3 | Valid upload | 200 contract; `X-Request-ID` and `Server-Timing` headers |
| TC-API4 | Corrupt upload | **200** `insufficient`, all `unknown` |
| TC-API5 | Missing `audio` | 422 problem+json |
| TC-API6 | Oversize body (`MAX_UPLOAD_MB=1`) | 413 problem+json, rejected before decode |
| TC-API7 | `contact_id` given / invalid / absent | Echoed / 422 / generated UUIDv4 |
| TC-API8 | Limiter saturated (`MAX_CONCURRENCY=1`, slow fake) | Second request gets 503 `overloaded` + `Retry-After` |
| TC-API9 | Inbound `X-Request-ID` valid / malicious | Echoed / replaced |
| TC-API10 | Not ready | `/analyze` 503 `model-loading` |
| TC-API11 | Unexpected exception in the pipeline | 500 problem, no stack trace in the body |
| TC-API12 | `GET /` | 200 HTML containing the record and upload controls |

### 3.6 Contract: `tests/test_contract.py`

| ID | Case |
|---|---|
| TC-C1…C4 | Responses for good, degraded, insufficient and corrupt inputs validate against `AnalyzeResponse` in `openapi.yaml` |
| TC-C5…C7 | 413, 422 and 503 bodies validate against `Problem` |
| TC-C8 | `app.openapi()["components"]["schemas"]["AnalyzeResponse"]` matches the authoritative schema's properties, required fields and enums |
| TC-C9 | Every `examples` entry in `openapi.yaml` validates against its own schema |

### 3.7 WebSocket: `tests/test_ws.py`

| ID | Case | Expectation |
|---|---|---|
| TC-W1 | start, 5 s of PCM in 100 ms frames, stop | `ready`, then ≥ 3 `partial` with increasing `seq`, then `final`, then close 1000; payloads validate against `asyncapi.yaml` |
| TC-W2 | Invalid `start` (bad rate) | `error bad_start`, close 1008 |
| TC-W3 | No start within the idle timeout | `error idle_timeout`, close 1008 |
| TC-W4 | Stream longer than `WS_MAX_SESSION_S` (set to 2) | `error session_too_long`, close 1008 |
| TC-W5 | Odd-length binary frames | Samples reassembled exactly (buffer unit test) |
| TC-W6 | Slow fake predictor | Never more than one inference in flight; hops coalesced |
| TC-W7 | Client disconnects mid-stream | Session cleaned up; no exception logged |
| TC-W8 | 48 kHz input | Resampled; same result as the 16 kHz equivalent within tolerance |

### 3.8 Privacy, observability, performance, ops

| ID | Case | Expectation |
|---|---|---|
| TC-PR1 | 3 MB upload through `/analyze` | No new files in `/tmp` or the CWD (`tmp_watch`) |
| TC-PR2 | Capture logs for a request | No audio bytes, file names or labels (with `LOG_PREDICTIONS=false`) |
| TC-PR3 | WS session closed | Ring buffer emptied |
| TC-O1 | `analyze.done` log | Valid JSON with `request_id`, `timings_ms`, `audio_quality` |
| TC-PERF1 | `scripts/bench.py` on a 5 s clip, 50 runs | End-to-end p95 < 500 ms (recorded in ADR-0007 and the README) |
| TC-D1 | `docker compose up --build` | `/readyz` 200; healthcheck healthy |
| TC-D2 | `docker run --network none … python -m scripts.smoke` | In-container smoke test passes offline |
| TC-E2E1 | UI: record 5 s in Chrome, then in Safari | Result card shows three attributes, confidence and quality |
| TC-E2E2 | UI: upload `.mp3`; upload a `.txt` renamed `.mp3` | Prediction / "insufficient audio" message |
| TC-E2E3 (*deferred*) | UI: Live mode | Partials update about once a second; the final result is shown |
| TC-E2E4 | `python -m scripts.ws_client samples/sample.wav` | Prints the partials converging, then the final result |

### 3.9 Metrics and portal: `tests/test_metrics.py`

| ID | Case | Expectation |
|---|---|---|
| TC-M1 | `GET /stats` before any request, and after 20 fake requests (mixed quality) | Validates against `Stats` in `openapi.yaml`; `window`, the quality counts and `coverage` match the injected records |
| TC-M2 | `MetricsRegistry` percentiles on known data (1..100 ms) | p50 = 50, p95 = 95, p99 = 99, max = 100 (nearest-rank); empty window gives `null` |
| TC-M3 | Snapshot after requests that carry a `contact_id` and labels | No `contact_id`, file names or per-request records; no `label_counts` unless `STATS_LABEL_COUNTS=true` |
| TC-M4 | `app/static/mock-stats.json` | Validates against `Stats` (it is the portal's contract-first mock) |
| TC-M5 | Each script's report on a tiny run (2 clips / 2 runs / 1 step) | Validates against `BenchReport` / `EvalReport` / `LoadReport`; `GET /reports/{name}` returns it; an unknown name gives 422 and a missing file gives 404 `not-found` |
| TC-M6 | `GET /portal`, then manually with the service running and all reports present | 200 HTML with no external `src`/`href`; every scorecard check shows a value and pass/fail |
| TC-M7 | Rejections and estimator timeouts (fakes) | `counters.rejected.*` and `estimator_timeouts` increment |
| TC-M8 | `PORTAL_ENABLED=false` | `/portal`, `/stats` and `/reports/*` return 404 problem+json; `/analyze` is unaffected |

## 4. Entry and exit criteria per phase

The 3-hour core set (everything else is back-fill once the core is done):

| Phase | Tests that must pass |
|---|---|
| P1 | TC-A1 (wav, mp3, webm), TC-A4, TC-A5, TC-Q1–Q6 |
| P2 | TC-P1–P5, TC-I1–I4, TC-I6 (where weights are present) |
| P3 | TC-API1–7, TC-API10, TC-C1–4, the original `tests/test_analyze.py` |
| P4 | TC-API12, TC-E2E1–2 |
| P5 | TC-PR1–2, TC-O1, TC-D1, TC-M1–M3, TC-M7–M8 |
| P6 | TC-M5, TC-PERF1 (from the bench report); the eval run prints the metrics table (calibration fitting deferred) |
| P9 | TC-M4, TC-M6 |
| P7 | TC-W1–W2, TC-E2E4 |
