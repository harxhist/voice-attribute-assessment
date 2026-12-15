# Implementation Plan: Caller Attribute Inference Service

> **Status:** approved in Plan Canvas on 2026-12-15; **amendments (§12) approved** the same day · **Time box: 3 h** (cut from 6 h at the reviewer's request) · **Metrics portal added** at the reviewer's request
>
> Companion docs: [HLD](HLD.md) · [LLD](LLD.md) · [API contract](contract/API_CONTRACT.md) · [Metrics](METRICS.md) · [ADRs](adr/README.md) · [Evaluation](EVALUATION.md) · [Test plan](TEST_PLAN.md) · [Operations](OPERATIONS.md) · [Privacy](PRIVACY.md) · [Traceability](REQUIREMENTS.md)

## 1. Goal

Build a FastAPI service that takes caller audio and returns **gender**, **age bracket** and **language**. Each comes with a confidence score, and the response carries an honest `audio_quality` flag. A 5-second clip must be processed in under 500 ms on CPU, and the service must start with `docker compose up` using only public weights.

Every claim about the pipeline must be **measured, quantified and justified**. A small **metrics portal** (`/portal`) in the repo shows live latency by stage, throughput, input quality, coverage, accuracy, calibration, benchmark and load results against explicit SLOs. **It all ships in 3 hours.**

The 3-hour cut comes from **trimming depth, not breadth**: all three attributes, every Task 1–5 deliverable and the portal ship; both bonuses ship as "lite"; polish items move to the deferred list.

## 2. Scope for the 3-hour build

| Bucket | Items |
|---|---|
| **Core (must ship)** | Task 1 decode + quality gate · Task 2 gender, age, language · Task 3 `POST /analyze` contract and errors · Task 4 record/upload UI · Task 5 logs, timing, limiter, Docker · **Metrics: `MetricsRegistry` + `GET /stats`, bench and load reports, `/portal`** |
| **Bonus, lite** | Eval harness: accuracy, coverage, ECE, confusion and reliability on Common Voice, written to `reports/eval-latest.json` for the portal; no augmentation, no calibration fitting · WebSocket streaming: protocol, sliding window and EMA, tested with a CLI client; **no** UI live mode |
| **Trimmed** | Bandwidth roll-off becomes `source_sr / 2` · bench covers three configurations only · tests cut to the core IDs per phase |
| **Deferred** (designed, not built; back-fill in this order if there is buffer) | 1. pitch (F0) gender fallback · 2. calibration fitting · 3. UI live toggle · 4. eval augmentation slices · 5. `LANGUAGE_CANDIDATES` prior · 6. accent · 7. Prometheus `/metrics` export |
| **Won't** | Diarization · GPU · training · persistence (metrics are in memory; reports are aggregate JSON) · auth |

## 3. Approach at a glance

```mermaid
flowchart LR
  U["Browser UI or voice agent"] -->|"multipart POST /analyze"| API
  U -.->|"PCM16 frames over WS /ws/analyze"| WS
  OPS["Reviewer or operator"] -->|"GET /portal"| PORT
  subgraph SVC["FastAPI service: one container, CPU only"]
    API["REST handler"] --> DEC["Decode in memory with PyAV to 16 kHz mono"]
    WS["Stream session"] --> DEC
    DEC --> PRE["High-pass 80 Hz and normalise"]
    PRE --> QG{"Quality gate: Silero VAD, SNR, clipping, narrowband"}
    QG -->|"insufficient"| UNK["All attributes unknown"]
    QG -->|"good or degraded"| ORC["Predictor: parallel, with timeout"]
    ORC --> AG["wav2vec2 age and gender, audeering 6-layer"]
    ORC --> LID["ECAPA language ID, VoxLingua107"]
    AG --> CAL["Calibration and abstention policy"]
    LID --> CAL
    CAL --> RESP["AnalyzeResponse"]
    UNK --> RESP
    RESP -.->|"numbers only"| REG["MetricsRegistry"]
    REG --> STATS["GET /stats"]
    REP["reports: bench, eval, load JSON"] --> PORT["GET /portal"]
    STATS --> PORT
  end
```

## 4. Key decisions

| # | Decision | ADR |
|---|---|---|
| 1 | Build all three attributes behind one `Estimator` interface | [0001](adr/0001-all-three-attributes-behind-estimator-interface.md) |
| 2 | Gender and age from **audeering wav2vec2-large-robust-6-ft-age-gender** (the F0 fallback is deferred) | [0002](adr/0002-age-gender-audeering-wav2vec2.md) |
| 3 | Language from **SpeechBrain VoxLingua107 ECAPA** | [0003](adr/0003-language-id-voxlingua107-ecapa.md) |
| 4 | Decode every codec **in memory** with PyAV | [0004](adr/0004-in-memory-decoding-pyav.md) |
| 5 | Quality gate; **abstain instead of guessing** | [0005](adr/0005-quality-gate-and-abstention.md) |
| 6 | Gaussian age-bracket mass + degraded cap + thresholds; temperature fitting deferred | [0006](adr/0006-confidence-calibration.md) |
| 7 | One process, warm models, bounded concurrency | [0007](adr/0007-cpu-inference-concurrency.md) |
| 8 | Audio lives in request memory only | [0008](adr/0008-privacy-request-scoped-memory.md) |
| 9 | Streaming = raw PCM16 over WebSocket with EMA | [0009](adr/0009-streaming-pcm-websocket.md) |
| 10 | Bake weights into the image; offline at runtime | [0010](adr/0010-bake-weights-offline-runtime.md) |
| 11 | **Metrics portal: in-process registry + `/stats` + JSON reports + static `/portal`** (not Prometheus/Grafana) | [0011](adr/0011-metrics-portal-in-process.md) |

## 5. Phases

Adding the portal makes a single track too full for 3 hours, so **the recommended plan is two parallel agent sessions** on disjoint files (ownership in §6). The README encourages an AI-assisted build. A single-track fallback with its cut order follows.

### 5.1 Recommended: two parallel tracks

```mermaid
gantt
  title Recommended, two parallel tracks
  dateFormat HH:mm
  axisFormat %H:%M
  section Track A: audio, API, ops, metrics backend
  P0 Spike and scaffold            :a0, 00:00, 15m
  P1 Ingestion and quality         :a1, after a0, 25m
  P3 API contract and errors       :a3, after b2, 15m
  P5 Reliability, Docker, /stats   :a5, after a3, 30m
  P7 Streaming lite                :a7, after a5, 15m
  section Track B: models, UI, eval, portal
  P2 Inference, three attributes   :b2, after a0, 40m
  P4 UI against contract mocks     :b4, after b2, 15m
  P6 Eval lite, bench and load     :b6, after b4, 20m
  P9 Metrics portal                :b9, after b6, 25m
  section Ship
  P8 README, merge, submit         :s8, after a7, 15m
```

The critical path is about **2 h 10 min** (Track A ends at 1:55, Track B at 1:55, then 15 min to ship). That leaves about **50 min of buffer** for overruns or deferred items.

### 5.2 Fallback: single track

```mermaid
gantt
  title Fallback, single track
  dateFormat HH:mm
  axisFormat %H:%M
  section Core
  P0 Spike and scaffold          :p0, 00:00, 15m
  P1 Ingestion and quality       :p1, after p0, 25m
  P2 Inference                   :p2, after p1, 40m
  P3 API contract and errors     :p3, after p2, 15m
  P4 Minimal UI                  :p4, after p3, 15m
  P5 Reliability, Docker, /stats :p5, after p4, 30m
  P6 Eval lite, bench and load   :p6, after p5, 15m
  P9 Metrics portal              :p9, after p6, 15m
  P8 README and submit           :p8, after p9, 10m
```

That totals 3:00 with **no buffer**. Streaming (P7) runs only if checkpoints are ahead; it is the first item to cut (§9).

### P0: Spike and scaffold (15 min), Track A

- [ ] Pin `requirements.txt` (CPU torch, `transformers`, `speechbrain`, `silero-vad`, `av`, `scipy`, `pydantic-settings`, `httpx`, `pyyaml`, `jsonschema`)
- [ ] **Shared files** both tracks import: `app/config.py`, `app/types.py`, `app/models.py`, plus the `RequestRecord` dataclass in `app/metrics.py` ([LLD §15.1](LLD.md#151-metricsregistry-appmetricspy))
- [ ] `scripts/download_models.py`; check the gender label order and the age ×100 scaling on `samples/sample.wav`; a rough timing of both models
- [ ] **Start `docker build` and the Common Voice download in the background**
- **Exit:** both models load; labels confirmed; rough latency known.

### P1: Ingestion and quality (25 min), Track A, Task 1

- [ ] `app/audio.py`: PyAV decode from `BytesIO`, duration cap, `DecodeError`; DC removal, 80 Hz high-pass, normalise
- [ ] `app/quality.py`: Silero VAD, level, SNR, clipping, narrowband, then classify with reasons; 8 s speech window
- [ ] Tests: TC-A1 (wav, mp3, webm), TC-A4, TC-A5, TC-Q1–Q6

### P2: Inference (40 min), Track B, Task 2

- [ ] `app/estimators/age_gender.py`, `language.py`; `app/calibration.py` (`to_probs`/`decide`, Gaussian age mass, child → `unknown`, degraded × 0.8, thresholds)
- [ ] `app/inference.py`: parallel estimators with a deadline; **a `StageTimer` records every stage** (these feed `/stats`)
- [ ] Tests: TC-P1–P5, TC-I1–I4, TC-I6

### P3: API contract and errors (15 min), Track A, Task 3

- [ ] Models load in a background task from `lifespan`; `/readyz`; 413 cap and spool; `contact_id`; `problem+json`; `X-Request-ID` and `Server-Timing`
- [ ] Tests: TC-API1–7, TC-API10, TC-C1–4, the original `tests/test_analyze.py`

### P4: Minimal UI (15 min), Track B, Task 4

- [ ] Record and Upload; result card with confidence bars, quality badge, `processing_ms`, and a link to `/portal`
- [ ] Built against the `openapi.yaml` examples, so it does not wait for P3
- [ ] Tests: TC-API12, TC-E2E1–2

### P5: Reliability, Docker and metrics backend (30 min), Track A, Task 5

- [ ] JSON logs with `timings_ms`; limiter returning 503
- [ ] **`app/metrics.py` `MetricsRegistry`** (rolling window + counters) wired into `/analyze`, rejections, estimator issues and startup; **`GET /stats`** and **`GET /reports/{name}`** ([LLD §15](LLD.md#15-metrics-registry-and-portal))
- [ ] Dockerfile (baked weights, smoke load, non-root, offline, healthcheck); compose (`read_only`, `tmpfs`, `core: 0`, `./reports` mounted read-only)
- [ ] Tests: TC-PR1–2, TC-O1, TC-D1, TC-M1–M3
- **Exit:** `/readyz` 200 in Docker; `/stats` validates against `Stats`. **Core service done.**

### P6: Eval lite, bench and load reports (20 min), Track B, bonus + metrics

- [ ] `scripts/eval.py`: Common Voice or a manifest; gender, strict age and language; coverage, selective and overall accuracy, confusion matrix, ECE, Brier score, reliability bins; slices `all`, `quality:good` and `quality:degraded`. Writes `reports/eval-latest.json`.
- [ ] `scripts/bench.py`: `fp32-parallel`, `int8-parallel`, `int8-sequential` on a 5 s clip, 30 runs each. Writes `reports/bench-latest.json` with `chosen`.
- [ ] `scripts/loadgen.py`: concurrency steps 1, 2, 4 and 8 with 50 requests each. Writes `reports/load-latest.json` with `max_rps_at_slo`.
- [ ] Tests: TC-M5 (each report validates against its schema)

### P9: Metrics portal (25 min on the parallel track; 15 min single track), Track B

- [ ] `app/static/portal.html` + `portal.js`: SLO scorecard; live latency by stage vs the 500 ms line; RTF; throughput and health; input quality; coverage and confidence histograms; accuracy, calibration and confusion; bench comparison; load curve; startup and system ([LLD §15.4](LLD.md#154-portal-appstaticportalhtml-portaljs))
- [ ] Built first against `mock-stats.json` (`?mock=1`), then switched to the live `/stats`
- [ ] Tests: TC-M4, TC-M6
- **Exit:** with the service running and all three reports present, every scorecard check shows a value and a pass/fail state.

### P7: Streaming lite (15 min), Track A, bonus

- [ ] `WS /ws/analyze` per [`asyncapi.yaml`](contract/asyncapi.yaml) with a 1 s hop, one inference in flight, EMA, idle timeout and session cap; WS inferences are recorded in the registry (`channel="ws"`)
- [ ] `scripts/ws_client.py` streams a WAV file
- [ ] Tests: TC-W1, TC-W2, TC-E2E4

### P8: README and submit (15 min parallel; 10 min single track)

- [ ] Root README: how to run, approach and models, **a screenshot of the portal and the headline numbers** (p95 latency, RTF, max rps at the SLO, accuracy, ECE), privacy, limitations, deferred list
- [ ] `pytest -m "not models"` passes; tag and push

## 6. Parallel tracks: ownership and hand-offs

| Track | Owns (writes) |
|---|---|
| A | `app/audio.py`, `app/quality.py`, `app/main.py`, `app/errors.py`, `app/observability.py`, `app/metrics.py` (after P0), `app/streaming.py`, `Dockerfile`, `docker-compose.yml`, `scripts/smoke.py`, `scripts/ws_client.py` |
| B | `app/estimators/*`, `app/calibration.py`, `app/inference.py`, `app/static/*` (UI + portal), `scripts/eval.py`, `scripts/bench.py`, `scripts/loadgen.py` |
| Shared | `app/config.py`, `app/types.py`, `app/models.py`, `requirements.txt` and the `RequestRecord` shape are written in P0; later changes go through Track A only |

Hand-offs:
- **B → A** at 0:55: `Predictor` and `StageTimer` are ready for P3.
- **A → B** at about 1:40: `/stats` is live, so the portal switches off `?mock=1`.

## 7. Latency budget (5 s clip, 4 vCPU x86)

| Stage | Estimate p50 | Notes |
|---|---|---|
| Multipart parse | ~3 ms | in memory |
| Decode + resample (PyAV) | 10–30 ms | WebM/Opus is the worst common case |
| Preprocess | ~2 ms | |
| Silero VAD (ONNX) | 10–20 ms | |
| Quality metrics | ~3 ms | |
| Age + gender (wav2vec2 6-layer) | 120–220 ms | runs in parallel with language ID; int8 if needed |
| Language (ECAPA VoxLingua107) | 40–90 ms | in parallel |
| Policy + metrics record + serialise | ~1 ms | registry overhead < 0.1 ms |
| **Total** | **~170–300 ms** | target **p95 < 500 ms**; P0 estimates, P6 bench proves, `/portal` shows |

## 8. Risks and mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| **3 h is tight for core + portal + bonuses** | High | High | Parallel tracks (§5.1); contract-first mocks; hard cut lines (§9) |
| Docker build eats P5 | High | Med | Start `docker build` in the background during P0 |
| Common Voice not available in time | Med | Med | Download in P0; the harness accepts any CSV manifest; the portal shows "no data" rather than failing |
| wav2vec2 on CPU misses 500 ms | Med | High | 6-layer variant; int8; 8 s window cap; the bench makes it visible |
| Metrics leak personal data | Low | High | Aggregates only; labels opt-in; TC-M3 |
| audeering weights are **CC BY-NC-SA 4.0** | Certain | Med | Fine for the assessment; licence-clean path in ADR-0002 |
| SpeechBrain / HF Hub version drift | Med | Med | Pin in P0; smoke load at build |
| Merge conflicts between tracks | Med | Med | Disjoint file ownership (§6); shared files frozen after P0 |
| Contract ambiguity at age 60 | Certain | Low | Decided: 60 → `46-60` (§11, decision 1) |
| Demographic bias | High | Med | Abstention; eval slices; ethics note (HLD §12) |

## 9. Cut lines

| Checkpoint | If behind, drop… |
|---|---|
| 0:40 | the high-pass filter and the narrowband flag |
| 1:20 (single) / 0:55 (parallel) | language: ship gender and age first, add language later |
| single track, any time | **streaming (P7)** is not scheduled; run it only if P8 can still start by 2:50 |
| 2:20 (single) / 1:40 (parallel) | the load report and the portal's load panel (keep bench and eval) |
| 2:35 (single) | the portal's eval panels beyond the summary table (keep scorecard, latency, quality, bench) |
| 2:50 | everything except the README and push |

## 10. Definition of done

- [ ] `POST /analyze` returns the exact contract for good, degraded, insufficient and corrupt inputs, with no 500s
- [ ] Gender, age bracket and language are populated on clean speech; every `unknown` has `confidence: 0.0`
- [ ] **`/portal` shows the SLO scorecard with measured values:** p95 latency, RTF, time to ready, 503 rate, estimator errors, accuracy per attribute, ECE, insufficient share
- [ ] p95 under 500 ms on a 5 s clip (the bench report, shown in the portal and the README)
- [ ] `/stats` and every report validate against `openapi.yaml`; no PII in them (TC-M3)
- [ ] The UI records or uploads and shows predictions, confidence and quality
- [ ] `docker compose up` works with public weights only and runs offline
- [ ] No audio on disk or in logs (TC-PR1–2)
- [ ] `pytest -m "not models"` passes
- [ ] Bonus lite: the eval report and WS streaming work, or are listed as cut in the README

## 11. Decisions (the reviewer delegated these to the author)

| # | Question | Decision | Why |
|---|---|---|---|
| 1 | Age 60 boundary (`46-60` and `60+` overlap) | **60 belongs to `46-60`; `60+` means 61 and older** | It keeps the README's literal `46-60` intact and makes every bracket a disjoint integer range. Written into `openapi.yaml`, so consumers cannot misread it. |
| 2 | `contact_id` | **Optional form field, echoed back; a UUIDv4 is generated when absent** | The README shows it in the response but not the request. Echoing it lets the voice platform correlate results without the service storing anything. |
| 3 | audeering licence (CC BY-NC-SA 4.0) | **Use it for the assessment; document the swap** | It is the best accuracy-per-millisecond public option for age and gender together. The `Estimator` interface makes the licence-clean replacement (ADR-0002, Alternative 2) a one-file change. |
| 4 | Language code format | **ISO 639-1, or ISO 639-3 when none exists** (BCP 47 primary subtag) | It matches the README's `en`/`hi` examples and VoxLingua107's labels with no lossy mapping. |
| 5 | Confidence of `unknown` | **Always `0.0`**, enforced by the schema | It gives consumers a single rule ("`unknown` means do not personalise") and no ambiguous half-numbers. The rejected top-class probability goes to the portal's histograms instead. |
| 6 | 8 kHz telephony | **Flag `degraded` by default (×0.8 confidence), with reason `narrowband`** | Both models were trained on wideband audio, so until accuracy on narrowband is *measured*, the honest default is the conservative one. The portal shows the `narrowband` share. Once the telephony eval slice shows accuracy holds, set `NARROWBAND_HZ=0`. |
| 7 | Portal and `/stats` access | **Same port, behind `PORTAL_ENABLED` (default `true`); set it to `false` in production or gate `/portal`, `/stats` and `/reports/*` at the gateway** | A second port would need a second server and more compose wiring for little gain. The data is aggregates only. A flag gives operators a one-line off switch, and gateway path rules are how production would restrict it anyway. When disabled, the routes return 404 `not-found`. |

## 12. Amendments since approval

The approved text above is unchanged. Where an amendment differs from it, the amendment wins.

### A-001: AI workflow: OpenCode implements, Claude plans and reviews

OpenCode implements on **`opencode-go/glm-5.3`** (the owner's OpenCode Go plan); the Dialflo gateway key is reserved for the service's own inference (A-007). The decision is [ADR-0012](adr/0012-opencode-on-dialflo-gateway.md).

| Role | Who | Does |
|---|---|---|
| Owner | the human | sets priorities, answers questions, holds the key |
| Planner and reviewer | Claude Code | writes the docs, contract and tickets; reviews every diff cold; reruns the tests and the real-model checks; commits locally after review |
| Implementer | OpenCode on `opencode-go/glm-5.3` | one ticket at a time per lane; never commits, and never edits `docs/`, `AGENTS.md` or `opencode.json` |

How it runs:
- **`AGENTS.md`** sets the rules, file ownership per lane and the report format.
- **`opencode.json`** sets the model, a shell allow-list, and edit denials for `docs/`.
- **A loop wrapper** (`oc.sh`) runs `opencode run --standalone --auto` and saves each ticket's report. It does not pass the Dialflo key.

| Ticket | Phase | Lane | Status |
|---|---|---|---|
| T1 shared scaffold | P0 | (before the lanes) | done, `f06a1d0` (built on another model before the switch to the gateway; reviewed and fixed) |
| T2 decode + quality gate | P1 | A | done, `899ced7` |
| T4 estimators + calibration + Predictor | P2 | B | done, `47bb1fc` (warm 5 s clip p50 267 ms) |
| T10 Gemini gateway backend (A-007) | P2 | B | done, `428446d` |
| T11 ONNX Runtime int8 age/gender (A-008) | P5 | B | done, `b73f733` |
| T3 API contract, errors, logs | P3 | A | done, `d09f935` |
| T6 record/upload UI | P4 | B | done, `0d76502` |
| T5 metrics registry, `/stats`, `/reports`, Docker | P5 | A | done, `50d60cd` |
| T8 bench, eval and load reports | P6 | B | done, `1af2231` |
| T7 WebSocket streaming | P7 | A | done, `34a1e73` |
| T9 metrics portal | P9 | B | done, `96dcaf2` |
| README, Docker run, final verification | P8 | Claude | queued |

**Review gate for every ticket:**
1. Read the whole diff.
2. Run the ticket's "Done when" commands myself.
3. Run `pytest -m "not models"` and the `models` tests on the real speech clips.
4. Check responses against `openapi.yaml`.
5. Commit, recording "implemented by OpenCode" and any reviewer fixes.

### A-002: Evaluation data

The eval uses Mozilla Common Voice 17 (CC0) from the ungated Hugging Face mirror `fixie-ai/common_voice_17_0`. It is parquet, with MP3 bytes plus `age`, `gender`, `locale` and `client_id`. The shards are the English `test-00000` (863 clips, for gender, age and language) and the `test-00000` shard for each of French, German and Spanish (about 2,000 clips each, for language). They are stored under `data/cv17/`, which is git-ignored. The harness gains `--cv-parquet`; the CV-folder and manifest inputs stay. See [EVALUATION §2](EVALUATION.md#2-datasets).

### A-003: Test speech clips

The `samples/*.wav` files are macOS text-to-speech voices:
- en-US female (also used as `sample.wav`), en-GB male, en-IN male, hi-IN female and fr-FR male
- `sample.webm` (Opus) and `sample_8k_mulaw.wav` (telephony)

They are synthetic, so they prove the pipeline end to end and give a sanity check on gender and language. They are **not** evidence of accuracy; that comes from Common Voice. The README says "we don't ship audio", so they are not committed; `scripts/make_samples.sh` regenerates them.

### A-004: Runtime corrections

- **Python 3.11** for both the local venv and a `python:3.11-slim` image.
- **Pinned versions** in `requirements.txt`: torch 2.15.0 (CPU), transformers 5.27.1, speechbrain 1.1.2, silero-vad 6.3, av 18.1.1.
- **librosa is not installed** (the pitch fallback is deferred), so no numba cache setting is needed.
- **Age/gender weights are downloaded as safetensors only.** Weights total about 430 MB instead of about 0.8 GB.
- **pyarrow is eval-only**, in `requirements-eval.txt`.

### A-005: Predictor API addition

- `analyze_detailed(raw)` and `analyze_wave_detailed(w)` return `(AnalysisResult, Details)`, carrying the per-attribute probability vectors and the regressed age. The eval harness (Brier score, ECE, age MAE) and the streaming EMA use them.
- `StageTimer` lives in `app/timing.py`, shared by the inference and API code, not in `observability.py`.

[LLD §9.1 and §14](LLD.md#91-predictor-appinferencepy) are updated to match.

### A-006: Schedule and risk

- **The 3-hour clock restarts** at the T2/T4 relaunch on the gateway; the provider setup before that is outside the box.
- **New risk: the assessment key expires** about 6 h after first use, or hits its budget. Likelihood medium, impact high. Mitigation: at most two lanes, short tickets, the wrapper flags 401/402/429/expiry, and the work stops to ask the owner for a new key; it never switches providers silently.
- **Implementer quality risk:** every claim OpenCode makes is re-verified by the reviewer before commit (review gate above).

### A-007: Optional Gemini inference backend through the Dialflo gateway (owner decision)

The owner wants the service's inference to be able to use the Dialflo gateway (`gemini-4-hydrogen`, the assessment key). A measured trial (2026-12-15, TTS clips): language right on 4/4, gender on 3/4, but **5–9 s per call**, a dependency on a key that expires about 6 h after first use, and caller audio leaving the box. So:
- **`INFERENCE_BACKEND=local` stays the default.** It meets the 500 ms target (measured p50 267 ms), works offline and keeps audio local.
- **`INFERENCE_BACKEND=gemini`** sends the voiced speech window (WAV, base64) once per request to the gateway and asks for all three attributes as JSON. Results go through the same quality cap and abstention policy. If the gateway errors, times out (`GEMINI_TIMEOUT_MS`) or the key is missing or expired, the request falls back to the local models.
- The eval harness gains `--backend gemini`, writing `reports/eval-gemini-latest.json`; the portal compares the two backends' accuracy and latency.
- Contract 1.2.0 (additive): `/reports/{name}` accepts `eval-gemini-latest.json`. The `/analyze` response is unchanged.
- Privacy: in gemini mode, audio is sent to the gateway (PRIVACY §5). It is never stored by the service.

### A-008: Container latency (owner: "we suppose to have <500ms latency")

In the Linux container the PyTorch models ran about 4× slower than natively on macOS (1,067 ms on a 5 s clip). The fixes, each measured and listed in [ADR-0007](adr/0007-cpu-inference-concurrency.md): torch threads set in each worker thread; oneDNN off; Silero VAD single-threaded; **ONNX Runtime int8 for age/gender** (exported at build with a parity gate); 3 threads per model; and **`ANALYSIS_WINDOW_S` cut from 8 s to 4 s**. Result in the container: **p50 275 ms, p95 310 ms**. The eval numbers in the README are measured with the shipped settings. `LANGUAGE_CANDIDATES` was back-filled from the deferred list because the eval justified it.
