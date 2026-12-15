# Caller Attribute Inference

A FastAPI service that estimates a caller's **gender**, **age bracket** and **language** from audio alone. It returns a confidence for each, plus an honest `audio_quality` flag. It runs on CPU with `docker compose up` using only public model weights, and it never stores audio.

The original assessment brief is in [docs/ASSESSMENT_BRIEF.md](docs/ASSESSMENT_BRIEF.md). **Start with [docs/RUNBOOK.md](docs/RUNBOOK.md)** to run and verify it, and [docs/BUILD_SUMMARY.md](docs/BUILD_SUMMARY.md) for what was built, how, and the machine resources used. The plan, design, contract and decision records are in [docs/](docs/README.md).

## Results

| | Gender | Age bracket | Language | Latency (5 s clip) |
|---|---|---|---|---|
| **Local models (default)**, Common Voice 17 test | **0.94** selective acc (0.98 on good audio), ECE 0.06 | 0.44 (strict decades), MAE 9.4 y; **0.50** with an 8 s window | 0.73 (open 107-language model); **0.86** with a deployment prior | container p50 **300 ms** / p95 **417 ms** |
| Gemini via the Dialflo gateway (opt-in) | 0.95 | 0.36 | **1.00** | p50 3.9 s / p95 6.1 s |

- **Data:** 253 Common Voice 17 test clips (en, fr, de, es), plus 60 for the Gemini backend. "Selective accuracy" counts only answered clips; `unknown` (abstain) is shown separately as coverage (0.88–0.96).
- **Latency vs age accuracy:** the shipped 4 s speech window is what keeps the container under 500 ms. `ANALYSIS_WINDOW_S=8` brings age back to 0.50 where the hardware allows.
- **The quality gate matters:** on clips it marks `degraded`, gender accuracy drops from 0.98 to 0.74 and age from 0.56 to 0.29. That is why `degraded` lowers confidence and `insufficient` returns `unknown` instead of guessing.
- **Every number is reproducible** with `scripts/bench.py`, `scripts/eval.py` and `scripts/loadgen.py`, and shown live on the **metrics portal** at `/portal`.

## Quick start

```bash
docker compose up --build          # first build downloads public weights (~430 MB) and exports ONNX
```

- UI: http://localhost:8000/: record or upload, then see the predictions, confidence and quality
- Metrics portal: http://localhost:8000/portal: SLO scorecard, live latency by stage, accuracy, calibration, local vs Gemini
- API: `curl -F audio=@samples/sample.wav localhost:8000/analyze`

```json
{"contact_id":"…","gender":{"prediction":"female","confidence":0.98},
 "age_bracket":{"prediction":"46-60","confidence":0.55},"language":{"prediction":"en","confidence":1.0},
 "processing_ms":231,"audio_quality":"good"}
```

**Run without Docker** (Python 3.11):

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m scripts.download_models --dest ./models && .venv/bin/python -m scripts.export_onnx --model-dir ./models
.venv/bin/uvicorn app.main:app --port 8000
```

**Optional Gemini backend:** export `GEMINI_API_KEY` (and `GOOGLE_GEMINI_BASE_URL`), then `INFERENCE_BACKEND=gemini docker compose up`. Any gateway error, timeout or expired key falls back to the local models.

## How it works

```mermaid
flowchart LR
  A["Upload or WS PCM"] --> B["Decode in memory (PyAV) to 16 kHz mono"]
  B --> C["High-pass, normalise"]
  C --> D{"Quality gate: Silero VAD, SNR, clipping, narrowband"}
  D -->|insufficient| U["all unknown"]
  D -->|good or degraded| E["wav2vec2 age+gender (ONNX int8) and ECAPA language ID, in parallel"]
  E --> F["Calibration and abstention"]
  F --> R["Response"]
  U --> R
```

| Step | Choice | Why |
|---|---|---|
| Decode | PyAV from `BytesIO` | Handles WAV, MP3, FLAC, OGG/WebM Opus and MP4/AAC, including Safari recordings, with no temp files or subprocess ([ADR-0004](docs/adr/0004-in-memory-decoding-pyav.md)) |
| Quality | Silero VAD + SNR + clipping + narrowband; reason codes | Surfaces `audio_quality` instead of returning garbage ([ADR-0005](docs/adr/0005-quality-gate-and-abstention.md)) |
| Gender + age | `audeering/wav2vec2-large-robust-6-ft-age-gender`, one forward pass, ONNX Runtime int8 | Robust-trained on noisy cross-corpus data; one pass serves two attributes ([ADR-0002](docs/adr/0002-age-gender-audeering-wav2vec2.md)) |
| Language | `speechbrain/lang-id-voxlingua107-ecapa` | 107 languages including the major Indic ones, fast on CPU; optional `LANGUAGE_CANDIDATES` deployment prior ([ADR-0003](docs/adr/0003-language-id-voxlingua107-ecapa.md)) |
| Confidence | Gaussian mass over the age brackets; ×0.8 for degraded audio; per-attribute abstention thresholds; `unknown` always has confidence 0 | Consumers get one rule: only act on non-`unknown` ([ADR-0006](docs/adr/0006-confidence-calibration.md)) |
| Serving | One process, warm models, bounded concurrency (503 + `Retry-After` when full), per-attribute isolation and deadline | Predictable latency; graceful failure ([ADR-0007](docs/adr/0007-cpu-inference-concurrency.md)) |

## Latency

The README target is under 500 ms for a 5 s chunk. Both figures below were measured server-side, 20 requests each:

| Where | Config | p50 | p95 |
|---|---|---|---|
| Native macOS, in-process bench (Apple silicon) | shipped defaults | 228 ms | 476 ms |
| **Linux container** (Docker Desktop on Apple silicon, host load 8.6) | ONNX int8 age/gender, 3 threads per model, oneDNN off, 4 s window | **300 ms** | **417 ms** (p99 458) |

What it took to get there in the container: PyTorch per-thread limits under OpenMP (fixed in each worker thread), oneDNN being slow on Linux ARM, VAD thread oversubscription, and finally ONNX Runtime int8 for the slowest model (373 → 207 ms). Each step was measured; see the commits and [ADR-0007](docs/adr/0007-cpu-inference-concurrency.md). **Load test** (one container, 5 s clips): 1 concurrent client sustains **2.8 req/s at p95 407 ms with no rejections**. Beyond that, admission control queues requests and then sheds them with 503 + `Retry-After` (23% at 4 concurrent clients) instead of letting latency grow without bound. Scale out with more containers.

## API

The contract is [docs/contract/openapi.yaml](docs/contract/openapi.yaml), and every response is validated against it in tests.

- `POST /analyze`: multipart `audio` plus an optional `contact_id` (echoed). Corrupt, empty or silent audio returns **200** with `audio_quality: insufficient`. Errors are RFC 9457 problems: 413, 422, 503 (`model-loading` / `overloaded` with `Retry-After`), 500.
- `WS /ws/analyze` (bonus): `start` → binary PCM16 frames → progressive `partial` results (EMA across 1 s hops) → `stop` → `final`. The contract is [asyncapi.yaml](docs/contract/asyncapi.yaml); there's a client at `python -m scripts.ws_client samples/sample.wav`.
- `GET /healthz`, `/readyz`, `/stats` (live metrics), `/reports/{name}`, `/portal`. The metrics routes are behind `PORTAL_ENABLED`.

## Privacy

Audio is treated as PII and never persisted:
- Uploads stay in RAM (the multipart spool threshold is raised to the upload cap).
- Decoding happens in memory.
- The container is `read_only` with `tmpfs /tmp` and `core: 0`.
- Logs carry metrics only: no audio, file names, `contact_id` or labels.
- `/stats` exposes aggregates only.
- The runtime is offline (`HF_HUB_OFFLINE=1`). The only outbound call is the opt-in Gemini backend, which sends audio to the gateway.

All of this is verified by tests (no new files after a 3 MB upload; log and stats allow-lists). Details: [docs/PRIVACY.md](docs/PRIVACY.md).

## Bonus tasks

- **All three attributes**, which covers the "second attribute" bonus.
- **Eval harness:** `scripts/eval.py` (Common Voice 17; accuracy, coverage, ECE, Brier, confusion, reliability, age MAE; local or `--backend gemini`).
- **WebSocket streaming.**
- **Metrics portal.**

## Tests

```bash
.venv/bin/python -m pytest -q -m "not models"     # 159 tests, no weights needed
.venv/bin/python -m pytest -q -m models           # real-model checks on the sample clips
```

The sample clips are regenerated by `scripts/make_samples.sh` (macOS text-to-speech, not committed). Accuracy claims come only from Common Voice.

## How this was built

I planned it as a two-agent build. **Claude Code** wrote the plan, design, contract and tickets ([docs/PLAN.md](docs/PLAN.md) §12, [ADR-0012](docs/adr/0012-opencode-on-dialflo-gateway.md)) and reviewed every change: it read each diff, re-ran the tests, and ran real-model, HTTP and container checks before committing. **OpenCode** (GLM 5.3) implemented the tickets in two parallel lanes. The provided **Dialflo gateway key** is used by the service's optional Gemini backend and its eval.

## Limitations

- The audeering age/gender weights are CC BY-NC-SA 4.0 (non-commercial). A licence-clean replacement path is in ADR-0002.
- Age is the hardest attribute (0.50 strict). Accented English hurts the open-language model; use `LANGUAGE_CANDIDATES` for known markets.
- 8 kHz telephony is flagged `degraded` by default until a telephony eval proves otherwise (`NARROWBAND_HZ=0` turns this off).
- **Deferred** (designed, not built): pitch fallback, calibration fitting, the UI live mode, eval noise augmentation, accent. See [PLAN §2](docs/PLAN.md).
