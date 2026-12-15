# High-Level Design: Caller Attribute Inference Service

> **Status:** accepted · **Date:** 2026-12-15 · Related: [PLAN](PLAN.md) · [LLD](LLD.md) · [Contract](contract/API_CONTRACT.md) · [ADRs](adr/README.md)

## 1. Purpose

A voice AI agent wants to personalise a call from the first few seconds of the caller's audio, with no prior data on the contact. This service takes a short clip, either uploaded whole or streamed, and returns three estimates with confidences:

| Attribute | Values |
|---|---|
| `gender` | `male` · `female` · `unknown` |
| `age_bracket` | `18-30` · `31-45` · `46-60` · `60+` · `unknown` |
| `language` | ISO 639 code (`en`, `hi`, `ta`, …) · `unknown` |

The response also has `audio_quality` (`good` · `degraded` · `insufficient`) and `processing_ms`. The service would rather say `unknown` than return a confident guess built on noise.

## 2. System context

```mermaid
flowchart LR
  subgraph Clients
    UI["Browser UI: record, upload, live"]
    AG["Voice agent platform: server to server"]
    EV["Eval harness: offline, CLI"]
  end
  subgraph SVC["Caller Attribute Inference: Docker container"]
    API["FastAPI app"]
    MW["Model weights baked into image, read-only"]
  end
  UI -->|"HTTPS multipart, WSS PCM16"| API
  AG -->|"HTTP multipart or WS"| API
  EV -->|"in-process or HTTP"| API
  API --> MW
  HF["Hugging Face Hub: public weights"] -.->|"build time only"| MW
```

- **No runtime egress.** Weights are fetched at image build time and the container runs with `HF_HUB_OFFLINE=1` ([ADR-0010](adr/0010-bake-weights-offline-runtime.md)).
- **Stateless.** There is no database, cache or queue. Each request or WS session is independent.

## 3. Requirements summary

The full traceability list is in [REQUIREMENTS.md](REQUIREMENTS.md).

| Type | Requirement |
|---|---|
| Functional | Multipart ingestion of compressed and noisy audio · three attribute estimates · exact JSON contract · minimal UI · graceful failure · logging and timing · Docker |
| Bonus | WebSocket progressive predictions · a second (and third) attribute · eval harness on a public dataset |
| Latency | Under 500 ms end to end for a 5 s clip (target p95, CPU) |
| Privacy | Audio is PII: never persisted past the request; the mechanism is documented |
| Portability | `docker compose up` with public weights only |

## 4. Architecture overview

```mermaid
flowchart TB
  subgraph HTTP["Transport layer: app/main.py, app/streaming.py"]
    R1["POST /analyze"]
    R2["WS /ws/analyze"]
    R3["GET /, /healthz, /readyz"]
    MID["Middleware: request ID, timing, problem+json errors"]
  end
  subgraph ING["Ingestion: app/audio.py"]
    DEC["decode: PyAV from BytesIO"]
    PRE["preprocess: DC, high-pass, normalise"]
  end
  subgraph QG["Quality gate: app/quality.py"]
    VAD["Silero VAD"]
    MET["SNR, clipping, level, bandwidth"]
    CLS["classify: good, degraded, insufficient"]
  end
  subgraph INF["Inference: app/inference.py, app/estimators"]
    PRD["Predictor: parallel, timeout, isolation"]
    E1["AgeGenderEstimator: wav2vec2 6-layer"]
    E2["LanguageEstimator: ECAPA VoxLingua107"]
    E3["PitchEstimator: F0 fallback, deferred"]
    E4["AccentEstimator: optional, off by default"]
  end
  subgraph POL["Policy: app/calibration.py"]
    CAL["temperature scaling, age bracket mass"]
    ABS["quality cap, abstention thresholds"]
  end
  OBS["Observability: JSON logs, Server-Timing"]
  MET["MetricsRegistry: /stats, /reports, /portal"]
  CFG["Settings: env vars"]

  R1 --> DEC
  R2 --> DEC
  DEC --> PRE --> VAD --> MET --> CLS
  CLS --> PRD
  PRD --> E1
  PRD --> E2
  PRD -.->|"fallback"| E3
  PRD -.-> E4
  E1 --> CAL
  E2 --> CAL
  E3 --> CAL
  CAL --> ABS
  MID --- OBS
  ABS -.->|"numbers only"| MET
  CFG --- PRD
```

### Component responsibilities

| Component | Responsibility | Key decision |
|---|---|---|
| Transport | Parse multipart and WS frames; enforce size, time and concurrency limits; map failures to the contract | [ADR-0007](adr/0007-cpu-inference-concurrency.md) |
| Ingestion | Any common codec or container to float32 mono 16 kHz, entirely in memory | [ADR-0004](adr/0004-in-memory-decoding-pyav.md) |
| Quality gate | Measure whether the clip can be trusted; pick the voiced analysis window | [ADR-0005](adr/0005-quality-gate-and-abstention.md) |
| Predictor | Run estimators concurrently with a deadline; one estimator failing does not affect the others | [ADR-0001](adr/0001-all-three-attributes-behind-estimator-interface.md) |
| Estimators | Model wrappers: load once, warm up, `estimate(speech, sr)` returns raw probabilities | [ADR-0002](adr/0002-age-gender-audeering-wav2vec2.md), [ADR-0003](adr/0003-language-id-voxlingua107-ecapa.md) |
| Policy | Turn raw output into contract labels and confidences; abstain when unsure | [ADR-0006](adr/0006-confidence-calibration.md) |
| Observability | Structured logs, per-stage timings, request correlation, with no PII | [ADR-0008](adr/0008-privacy-request-scoped-memory.md) |
| Metrics and portal | Rolling-window aggregates (`/stats`), offline bench/eval/load reports (`/reports/*`), and the `/portal` SLO dashboard that quantifies and justifies the pipeline | [ADR-0011](adr/0011-metrics-portal-in-process.md), [METRICS.md](METRICS.md) |

## 5. Request flow: `POST /analyze`

```mermaid
sequenceDiagram
  autonumber
  participant C as Client
  participant A as FastAPI handler
  participant L as CapacityLimiter
  participant W as Worker thread
  participant P as Predictor
  participant M as Models
  C->>A: POST /analyze, multipart audio and optional contact_id
  A->>A: check size, read bytes into memory
  A->>L: acquire, wait up to QUEUE_TIMEOUT_MS
  alt limiter full
    A-->>C: 503 problem+json, Retry-After 1
  end
  A->>W: run_sync(pipeline, raw)
  W->>W: decode, preprocess
  W->>W: VAD and quality metrics, classify
  alt insufficient or decode error
    W-->>A: all unknown, quality insufficient
  else good or degraded
    W->>P: predict(speech, quality)
    par age and gender
      P->>M: wav2vec2 forward pass
    and language
      P->>M: ECAPA forward pass
    end
    P->>P: calibrate, cap, abstain
    P-->>W: PredictionSet
  end
  W-->>A: result and stage timings
  A->>L: release
  A-->>C: 200 AnalyzeResponse, with X-Request-ID and Server-Timing
  Note over A,W: raw bytes and waveform go out of scope here, nothing is written to disk
```

## 6. Streaming flow: `WS /ws/analyze` (bonus)

```mermaid
sequenceDiagram
  autonumber
  participant C as Client
  participant S as StreamSession
  participant P as Predictor
  C->>S: text start, with sample_rate and encoding pcm_s16le
  S-->>C: text ready, with session_id and hop_ms
  loop each binary frame, 20 to 100 ms of PCM16
    C->>S: binary frame
    S->>S: append to ring buffer, max 15 s
    opt hop of new audio elapsed and no inference in flight
      S->>P: predict on the latest analysis window
      P-->>S: probabilities and window quality
      S->>S: EMA update, skipping insufficient windows
      S-->>C: text partial, with seq, audio_ms and result
    end
  end
  C->>S: text stop
  S->>P: final predict on the best window
  S-->>C: text final, with result
  S-->>C: close 1000
```

The wire contract is in [`contract/asyncapi.yaml`](contract/asyncapi.yaml). Design details are in [LLD §10](LLD.md#10-streaming-appstreamingpy).

## 7. Model selection

| Attribute | Primary model | Why | Fallback or alternative |
|---|---|---|---|
| Gender | `audeering/wav2vec2-large-robust-6-ft-age-gender` (gender head: female, male, child) | Trained for robustness on noisy, cross-corpus data; one forward pass serves both gender and age; the 6-layer variant fits the CPU budget | F0 pitch heuristic (`librosa.yin`) when the model fails or times out (*deferred in the 3-hour build*) |
| Age bracket | Same model (age regression, 0–100 years) | A continuous estimate lets us compute a calibrated probability for each bracket | none; `unknown` |
| Language | `speechbrain/lang-id-voxlingua107-ecapa` | 107 languages including the major Indic ones; fixed-size embedding; about 50 ms on CPU; Apache-2.0 | `faster-whisper` tiny/base language detection (documented in ADR-0003, not built) |
| Accent (stretch) | `Jzuluaga/accent-id-commonaccent_ecapa` | Same ECAPA pipeline; 16 English accents | n/a |
| VAD | Silero VAD v5 (ONNX, bundled in the pip wheel) | Robust in noise, ~1 ms per frame, no download | energy-based VAD |

**Licence note:** the audeering weights are CC BY-NC-SA 4.0. That is acceptable for this assessment but not for commercial production. The production path is in [ADR-0002](adr/0002-age-gender-audeering-wav2vec2.md).

## 8. Quality gating and decision policy

```mermaid
stateDiagram-v2
  [*] --> Decode
  Decode --> Insufficient: decode error or empty
  Decode --> Measure
  Measure --> Insufficient: silence, voiced under 1 s, or SNR under 0 dB
  Measure --> Degraded: voiced under 2 s, SNR under 10 dB, clipping over 1 pct, or bandwidth at most 4 kHz
  Measure --> Good: otherwise
  Insufficient --> AllUnknown: models skipped
  Degraded --> Infer: confidence times 0.8
  Good --> Infer
  Infer --> Abstain: confidence below attribute threshold
  Infer --> Emit: confidence at or above threshold
  Abstain --> Emit: prediction unknown, confidence 0
  AllUnknown --> Emit
  Emit --> [*]
```

Thresholds are configurable and tuned with the eval harness. The canonical values are in [LLD §6](LLD.md#6-quality-gate-appqualitypy) and [LLD §8](LLD.md#8-calibration-and-decision-policy-appcalibrationpy).

## 9. Deployment view

```mermaid
flowchart LR
  subgraph IMG["Docker image: python 3.11-slim"]
    L1["OS layer, non-root user"]
    L2["pip layer: CPU torch, speechbrain, transformers, av, silero-vad"]
    L3["weights layer: /models, about 0.43 GB, read-only"]
    L4["app layer: app/, scripts/, static UI"]
  end
  subgraph RUN["docker compose service: api"]
    FS["read_only rootfs"]
    TMP["tmpfs /tmp, in memory"]
    HC["healthcheck GET /readyz"]
    LIM["mem_limit 3g, cpus 4"]
  end
  IMG --> RUN
  RUN -->|":8000"| HOST["host"]
```

| Concern | Choice |
|---|---|
| Process model | One Uvicorn worker. Models are loaded once in `lifespan`; inference runs in a bounded thread pool. Scale out by adding containers, not workers. |
| Startup | Model load plus a warm-up forward pass takes about 10–20 s. `/readyz` returns 503 until it is done. |
| Memory | About 1.2–1.8 GB RSS (wav2vec2 6-layer, ECAPA, torch runtime); limit set to 3 GB |
| Image | About 2 GB (CPU torch wheel plus weights); a multi-stage build keeps compilers out |

## 10. Non-functional design

| NFR | How it is met | Verified by |
|---|---|---|
| Latency under 500 ms on a 5 s clip | 6-layer wav2vec2 (int8 if P0 timing needs it), parallel estimators, 8 s window cap, warm models, no per-request allocation of models | `scripts/bench.py` (P0 and P8); `processing_ms` in every response |
| Throughput | `MAX_CONCURRENCY` (default 2) in-flight inferences per container; queue wait capped, then 503; scale horizontally | load smoke test in the [test plan](TEST_PLAN.md) |
| Robustness | Robust-trained model, VAD trimming, high-pass, quality gate, abstention | eval harness augmentation slices |
| Graceful failure | Decode errors return 200 `insufficient`; estimator errors leave that attribute `unknown`; deadline per request | failure-matrix tests ([OPERATIONS §5](OPERATIONS.md#5-failure-matrix)) |
| Privacy | Memory only; uploads kept out of disk spooling; `tmpfs`; no audio or predictions in logs; offline runtime | [PRIVACY.md](PRIVACY.md) and the privacy test |
| Portability | Single image, public weights, no runtime egress | `docker compose up` plus a `--network none` run |
| Observability | JSON logs, `X-Request-ID`, `Server-Timing`, per-stage timings | log assertions in tests |
| Measurability | Every SLO in [METRICS §3](METRICS.md#3-slo-scorecard-top-of-the-portal) has a source (live, bench, eval or load) and is shown on `/portal` | TC-M1–M6 |

## 11. Security

- **Input hardening:** size cap (413) before decode, duration cap after decode, decode runs in-process via PyAV with no shell invocation, and no file paths come from user input.
- **Resource-exhaustion limits:** limiter with queue timeout, per-request inference deadline, WS session length cap and idle timeout.
- **Container:** non-root, read-only root filesystem, no secrets required, no outbound network needed at runtime.
- **Browser:** the UI is same-origin static files; microphone access needs a secure context (localhost or HTTPS); no third-party scripts.
- **No auth by design:** the service is meant to sit behind the voice platform's network boundary. Adding auth is listed in [OPERATIONS §8](OPERATIONS.md#8-production-hardening-backlog).

## 12. Ethics and fairness

- These are **probabilistic estimates for personalisation** (greeting style, language choice). They must not drive eligibility, pricing or any decision with legal or similar effect.
- The contract's gender field is binary. Voices that the model scores low on both classes, or as `child`, become `unknown`; that is a correct answer, not a failure.
- Age error grows for under-represented accents and ages. The eval harness reports results per slice so the gaps are visible, not hidden.
- Abstention thresholds favour `unknown` over a confident mistake.

## 13. Evolution beyond the assessment

| Pressure | Next step |
|---|---|
| Commercial licence | Replace the audeering head with ECAPA embeddings plus a logistic head trained on CC0 Common Voice labels |
| Telephony (8 kHz) accuracy | Fine-tune or calibrate on narrowband-augmented data; separate calibration per bandwidth |
| Higher throughput | ONNX Runtime export, dynamic batching across requests, optional GPU image |
| Code-switching (Hinglish) | Report the top-2 languages; segment-level language ID |
| Fleet operations | Prometheus `/metrics` fed by the same `MetricsRegistry`, OpenTelemetry traces, long-term metric history (the portal is in-memory only), canary-tested calibration files |
