# Runbook

How to set up, run, verify, reproduce every number, and troubleshoot the service. Design background is in [OPERATIONS.md](OPERATIONS.md); every setting is in [LLD §3](LLD.md#3-configuration).

## 1. Prerequisites

| Need | For | Notes |
|---|---|---|
| Docker Desktop / Engine, **≥ 4 CPUs and ≥ 4 GB RAM** for the VM | `docker compose up` | The image is 3.2 GB. The container uses about 1 GB RAM and 4–5 cores under load. |
| Internet **at build time only** | public weights (~430 MB) and pip wheels | The runtime is offline (`HF_HUB_OFFLINE=1`) |
| Python **3.11** (optional) | running without Docker, tests, eval | `python3.11 -m venv .venv` |
| ffmpeg + macOS `say` (optional) | regenerating `samples/*.wav` | `scripts/make_samples.sh` |

No GPU is needed or used: all inference runs on CPU.

## 2. Run with Docker

```bash
docker compose up --build -d        # first build: ~10-15 min (torch, weights, ONNX export, smoke load)
docker compose ps                   # wait for "healthy" (ready ~1.3 s after the process starts)
curl -s localhost:8000/readyz       # {"ready":true,"models":{...}}
curl -s -F audio=@samples/sample.wav localhost:8000/analyze
```

| URL | What |
|---|---|
| http://localhost:8000/ | UI: record or upload a clip |
| http://localhost:8000/portal | Metrics portal: SLO scorecard, latency by stage, accuracy, local vs Gemini |
| http://localhost:8000/stats | Live metrics (JSON, aggregates only) |
| http://localhost:8000/docs | FastAPI's generated OpenAPI UI |

Stop with `docker compose down`. To use the optional Gemini backend:

```bash
export GEMINI_API_KEY=...           # the Dialflo assessment key; never commit it
INFERENCE_BACKEND=gemini docker compose up -d
```

## 3. Run without Docker

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m scripts.download_models --dest ./models     # pinned HF revisions, safetensors only
.venv/bin/python -m scripts.export_onnx --model-dir ./models     # ONNX int8 age/gender + parity gate
.venv/bin/uvicorn app.main:app --port 8000
```

## 4. Verify

```bash
.venv/bin/python -m pytest -q -m "not models"              # 159 tests, no weights needed
.venv/bin/python -m pytest -q -m models                    # real-model checks on samples/ (needs make_samples.sh)
MODEL_DIR=./models .venv/bin/python -m scripts.smoke       # load models + POST a synthetic clip + schema check
.venv/bin/python -m scripts.ws_client samples/sample.wav --url ws://127.0.0.1:8000/ws/analyze   # streaming
```

**Latency gate** (README target < 500 ms on a 5 s clip): POST a 5 s clip 20–40 times and read `processing_ms`, or run `scripts/loadgen.py --steps 1`. Last measured in the container: **p50 300 ms, p95 417 ms**.

## 5. Reproduce the numbers

| Report | Command | Output |
|---|---|---|
| Bench (per-stage latency, configurations) | `.venv/bin/python -m scripts.bench --clip <5 s wav> --runs 20` | `reports/bench-latest.json` |
| Eval, local models | `.venv/bin/python -m scripts.eval --cv-parquet data/cv17/*/test-00000-*.parquet --limit 400 --seed 13` | `reports/eval-latest.json` |
| Eval, Gemini backend | same plus `--backend gemini --limit 60` (needs `GEMINI_API_KEY`; ~4–6 s per clip) | `reports/eval-gemini-latest.json` |
| Load (service must be running) | `.venv/bin/python -m scripts.loadgen --url http://127.0.0.1:8000 --clip <5 s wav> --requests 30 --steps 1,2,4` | `reports/load-latest.json` |

The portal reads `reports/` through the compose volume. Eval data: Mozilla Common Voice 17 (CC0) from the ungated Hugging Face mirror:

```bash
.venv/bin/pip install -r requirements-eval.txt
.venv/bin/python -c "from huggingface_hub import hf_hub_download as d; [d('fixie-ai/common_voice_17_0', f, repo_type='dataset', local_dir='data/cv17') for f in ['en/test-00000-of-00019.parquet','fr/test-00000-of-00008.parquet','de/test-00000-of-00008.parquet','es/test-00000-of-00008.parquet']]"
```

The language result with a deployment prior comes from the same eval with `LANGUAGE_CANDIDATES="en,hi,bn,ta,te,mr,gu,kn,ml,pa,ur,fr,de,es"`.

## 6. Settings you will actually change

| Env var | Default | When to change |
|---|---|---|
| `INFERENCE_BACKEND` | `local` | `gemini` for the gateway backend (3–6 s, not real-time; falls back to local on any error) |
| `LANGUAGE_CANDIDATES` | *(all 107)* | Restrict to your market's languages: +12 points language accuracy on Common Voice |
| `ANALYSIS_WINDOW_S` | `4.0` | `8` buys age accuracy back (0.44 → 0.50) where the CPU is fast enough |
| `TORCH_THREADS` / `OMP_NUM_THREADS` | 3 in the image | Per model; the two models run in parallel, so 2 × threads ≈ cores |
| `MAX_CONCURRENCY` | 1 in compose | More in-flight requests per container (raises p95); scale out with containers instead |
| `NARROWBAND_HZ` | 4000 | `0` stops flagging 8 kHz telephony as `degraded` |
| `PORTAL_ENABLED` | `true` | `false` in production, or gate `/portal`, `/stats`, `/reports` at the gateway |

## 7. Operate

- **Health:** `/healthz` is liveness; `/readyz` is readiness (503 until the models are loaded). The compose healthcheck uses `/readyz`.
- **Logs:** `docker compose logs -f api` emits JSON lines. `analyze.done` carries `request_id`, `timings_ms`, `audio_quality`, `voiced_s` and `snr_db`. Never audio, file names, `contact_id` or labels.
- **Correlate:** every response has `X-Request-ID` (echoed if you send one) and `Server-Timing` (per-stage ms).
- **Overload:** beyond capacity (about 2.8 req/s per container at p95 407 ms), requests wait up to `QUEUE_TIMEOUT_MS` and then get **503 `overloaded` + `Retry-After: 1`**. Retry with jitter, or add containers.
- **Gemini key:** it expires about 6 h after first use. `/stats` and logs show `gemini.error` / fallbacks; the service keeps answering with the local models.

## 8. Troubleshoot

| Symptom | Likely cause | Fix |
|---|---|---|
| p95 over 500 ms | thread oversubscription or a busy host | Keep `2 × TORCH_THREADS ≤ cores`; check `Server-Timing`; lower `ANALYSIS_WINDOW_S` |
| Every model stage slow in Docker on a Mac | Linux ARM PyTorch has no Accelerate | Already mitigated: ONNX int8 age/gender, oneDNN off (`TORCH_MKLDNN=false`) |
| `/readyz` stays 503 | weights missing or the ONNX export failed | `docker compose logs api` → `startup.models_failed`; rebuild |
| Docker refuses to start (`cpus`) | a `cpus:` cap above the host's cores | The compose file has no cap; don't add one higher than the host |
| Everything `insufficient` | silent mic, wrong device, or a non-audio upload | `quality_reasons` in the logs (`silence`, `no_speech`, `decode_error`) |
| Mic button does nothing | page not in a secure context | Use `http://localhost` or HTTPS |
| Hindi/Urdu flips while streaming | acoustically close pair | Expected; set `LANGUAGE_CANDIDATES` |
| Gemini answers never arrive | key expired, budget hit, or gateway down | Check `gemini.error` in the logs; responses fall back to local |

## 9. Development loop (how changes are made)

Claude writes a ticket (goal, docs to read, files owned, "Done when"), and OpenCode implements it:

```bash
opencode run --standalone --auto -m opencode-go/glm-5.3 "$(cat ticket.txt)"
```

`AGENTS.md` and `opencode.json` set its rules: it can't commit or edit `docs/`, and it works from a shell allow-list. Claude then reviews the diff, re-runs the tests and the real checks, and commits. See [PLAN §12](PLAN.md#12-amendments-since-approval) and [BUILD_SUMMARY.md](BUILD_SUMMARY.md).
