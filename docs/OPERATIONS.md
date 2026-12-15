# Operations Runbook

> **Status:** accepted · **Date:** 2026-12-15 · Related: [HLD §9](HLD.md#9-deployment-view) · [ADR-0007](adr/0007-cpu-inference-concurrency.md) · [ADR-0010](adr/0010-bake-weights-offline-runtime.md)

## 1. Run locally (without Docker)

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -r requirements-eval.txt          # eval harness only (pyarrow)
python -m scripts.download_models --dest ./models
MODEL_DIR=./models uvicorn app.main:app --reload     # http://localhost:8000
```

## 2. Docker

### 2.1 Dockerfile (target shape)

```dockerfile
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements.txt .
RUN pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt
COPY scripts/ scripts/
RUN python -m scripts.download_models --dest /models          # pinned HF revisions
COPY app/ app/
COPY calibration.json* ./                                     # optional, from the eval harness
RUN MODEL_DIR=/models python -m scripts.smoke --load-only     # fail the build if a model cannot load
RUN useradd --system --uid 10001 app
USER app
ENV MODEL_DIR=/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
    XDG_CACHE_HOME=/tmp/.cache HOME=/tmp REPORTS_DIR=/app/reports
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request,sys;sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/readyz',timeout=2).status==200 else 1)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
```

- librosa (and so numba) is not installed in the 3-hour build, so no JIT cache directory is needed on the read-only filesystem ([PLAN §12 A-004](PLAN.md#a-004-runtime-corrections)). If the deferred pitch fallback is added, set `NUMBA_CACHE_DIR=/tmp/numba`.
- The system `ffmpeg` apt package is removed, because PyAV bundles its own FFmpeg ([ADR-0004](adr/0004-in-memory-decoding-pyav.md)).

### 2.2 docker-compose.yml (target shape)

```yaml
services:
  api:
    build: .
    ports: ["8000:8000"]
    environment:
      - LOG_LEVEL=INFO
      - MAX_CONCURRENCY=2
    read_only: true
    tmpfs:
      - /tmp:size=256m,mode=1777
    ulimits:
      core: 0            # no core dumps holding audio
    volumes:
      - ./reports:/app/reports:ro   # bench/eval/load JSON shown on /portal (aggregates only)
    mem_limit: 3g
    cpus: 4
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request,sys;sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/readyz',timeout=2).status==200 else 1)"]
      interval: 10s
      timeout: 3s
      start_period: 60s
      retries: 3
```

### 2.3 Commands

```bash
docker compose up --build                 # first build downloads weights (needs internet)
curl -s localhost:8000/readyz             # wait for {"ready": true, ...}
curl -s -F audio=@samples/sample.wav localhost:8000/analyze | jq
docker run --rm --network none $(docker compose images -q api) python -m scripts.smoke   # offline proof
```

## 3. Configuration

The full list of environment variables, with defaults, is in [LLD §3](LLD.md#3-configuration). The ones operators most often change:

| Var | Typical change |
|---|---|
| `MAX_CONCURRENCY`, `TORCH_THREADS` | Match the container's CPU allocation (`TORCH_THREADS × MAX_CONCURRENCY ≈ cpus`) |
| `LANGUAGE_CANDIDATES` | Restrict to the deployment's languages, e.g. `en,hi,ta,te,bn,mr,gu,kn,ml` |
| `*_MIN_CONF` | Tune coverage against accuracy using the eval report's risk–coverage table |
| `NARROWBAND_HZ` | Set to `0` if 8 kHz telephony should count as `good` (only after the telephony eval slice shows accuracy holds) |
| `PORTAL_ENABLED` | `false` in production, or restrict `/portal`, `/stats` and `/reports/*` at the gateway |
| `CALIBRATION_PATH` | Point at a freshly fitted `calibration.json` |

## 4. Health and readiness

| Probe | Meaning | Use as |
|---|---|---|
| `GET /healthz` | The process is serving HTTP | Liveness probe |
| `GET /readyz` | Models are loaded and warmed (200), or still loading or failed (503) | Readiness probe / load-balancer check |

Startup timeline: process up in about 1 s, then models load and warm up for about 10–20 s, then `/readyz` returns 200. If `/readyz` is still 503 after 60 s, the container is marked unhealthy; check the logs for `startup.models_failed`.

## 5. Failure matrix

| Failure | Detection | Behaviour | Client sees | Log event |
|---|---|---|---|---|
| Corrupt or unsupported file | `DecodeError` | Skip the models | 200, `insufficient`, all `unknown` | `analyze.done` with `quality_reasons: [decode_error]` |
| Empty upload | size 0 | same | 200 `insufficient` | `analyze.done` |
| Upload over the cap | `Content-Length` or streamed count | Reject before decode | 413 problem | `request.rejected` |
| Silence or noise only | VAD / level | Skip the models | 200 `insufficient` | `analyze.done` |
| Noisy, short or clipped speech | metrics | Infer; confidence × 0.8; may abstain | 200 `degraded` | `analyze.done` |
| One estimator raises | exception in a future | That estimator's attributes become `unknown` (once the deferred pitch fallback is built, gender uses it) | 200 | `estimator.error` (stack trace, no audio) |
| Estimator past the deadline | `INFERENCE_TIMEOUT_MS` | Same as above; the thread finishes in the background | 200 | `estimator.timeout` |
| Models fail to load | exception in `load()` | `ready = False` | `/readyz` 503; `/analyze` 503 `model-loading` | `startup.models_failed` (CRITICAL) |
| Overload | limiter wait > `QUEUE_TIMEOUT_MS` | Reject | 503 `overloaded`, `Retry-After: 1` | `request.rejected` |
| Invalid `calibration.json` | parse or validation error | Use defaults | normal | `calibration.invalid` (WARNING) |
| Client disconnects mid-upload | `ClientDisconnect` | Abort; nothing retained | n/a | `request.aborted` |
| WS client vanishes | `WebSocketDisconnect` | Session cleaned up | n/a | `ws.close` with `reason=client_gone` |
| Memory exhaustion | container OOM | Docker restarts it (`restart: unless-stopped`) | Connection reset; retry | Docker event |
| Unexpected bug | unhandled exception | Generic problem response | 500 `internal` | `request.error` (stack trace) |

## 6. Logging and monitoring

- **Metrics portal:** open `http://localhost:8000/portal`. It shows the SLO scorecard, live latency by stage, throughput, quality, coverage, accuracy, calibration, bench and load results ([METRICS.md](METRICS.md)). Raw JSON is at `/stats` and `/reports/{bench,eval,load}-latest.json`. To populate the offline panels:

  ```bash
  python -m scripts.bench --clip samples/sample.wav --runs 30            # reports/bench-latest.json
  python -m scripts.eval --cv-parquet data/cv17/*/test-00000-*.parquet --limit 400   # reports/eval-latest.json
  python -m scripts.loadgen --clip samples/sample.wav --requests 50       # reports/load-latest.json (service must be running)
  ```

- JSON lines on stdout, one per event. Fields and examples are in [LLD §14](LLD.md#14-observability-appobservabilitypy).
- Watch these:
  - `timings_ms.total` p95 (alert above 500 ms)
  - the 503 `overloaded` rate (scale out)
  - the `insufficient` share (a sudden rise suggests an upstream audio problem)
  - `estimator.timeout` / `estimator.error` counts
- Every response carries `X-Request-ID`; quote it when you report an issue.
- `Server-Timing` lets you see per-stage latency in browser devtools.

## 7. Troubleshooting

| Symptom | Likely cause | Action |
|---|---|---|
| p95 above 500 ms | Thread oversubscription or fp32 | Check `TORCH_THREADS × MAX_CONCURRENCY ≤ cpus`; set `QUANTIZE_INT8=true`; lower `ANALYSIS_WINDOW_S` to 5 |
| Every result `insufficient` | Mic muted, wrong input device, or 8-bit/silent upload | Check `level_dbfs` and `voiced_s` in the log |
| Safari recordings show `decode_error` | MP4 variant not supported by the pinned PyAV | Upgrade PyAV; test with TC-A1 `mp4_aac` |
| `/readyz` stuck at 503 | Weights missing or HF revision mismatch | Check `startup.models_failed`; rebuild the image |
| The mic button does nothing | Page not in a secure context | Use `http://localhost` or HTTPS |
| Language often `unknown` for Hinglish | Code-switching flattens the posterior | Expected behaviour; consider `LANGUAGE_CANDIDATES=en,hi` |

## 8. Production hardening backlog

Out of scope for the 3-hour build (see also the deferred list in [PLAN §2](PLAN.md#2-scope-for-the-3-hour-build)); listed in rough priority order:

1. Authentication at the gateway (mTLS or API keys) and per-tenant rate limits
2. Licence-clean age/gender model ([ADR-0002](adr/0002-age-gender-audeering-wav2vec2.md) Alternative 2)
3. Prometheus `/metrics` (latency histograms, quality distribution, abstention rate) and OpenTelemetry traces
4. Calibration fitted on real (consented) call audio, plus narrowband-specific calibration
5. ONNX Runtime / GPU image and horizontal autoscaling on CPU and queue depth
6. Image SBOM, vulnerability scanning and signed images
7. A canary rollout process for model and calibration changes, gated on eval-harness regressions
