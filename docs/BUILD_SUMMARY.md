# Build Summary

What we built, how, in what order, what it measured, and what machine resources it used. Built on 2026-12-15.

## 1. Outcome

All five tasks and all three bonuses are built, tested and containerised, plus a metrics portal the owner asked for. The service meets the latency target in Docker. Everything is on one branch as 24 reviewed commits.

| | Gender | Age bracket | Language | 5 s clip latency |
|---|---|---|---|---|
| Local models (default), Common Voice 17, n=253 | 0.94 selective acc (0.98 on good audio), ECE 0.06 | 0.44 strict (0.50 with an 8 s window), MAE 9.4 y | 0.73 open / **0.86** with a deployment prior | **container p50 300 ms, p95 417 ms** |
| Gemini via the Dialflo gateway (opt-in), n=60 | 0.95 | 0.36 | **1.00** | p50 3.9 s, p95 6.1 s |

## 2. What was delivered

| README item | Delivered as |
|---|---|
| Task 1: ingestion | PyAV in-memory decode (WAV/MP3/FLAC/Opus/WebM/MP4), high-pass and normalise, Silero VAD quality gate with reason codes |
| Task 2: inference | wav2vec2 age+gender (ONNX int8) + VoxLingua107 language ID; Gaussian age-bracket mass; abstention; optional Gemini backend |
| Task 3: API | `POST /analyze` on the OpenAPI contract; problem+json errors; `X-Request-ID`, `Server-Timing` |
| Task 4: UI | Record/upload page with per-attribute confidence, quality badge, errors |
| Task 5: reliability and ops | Admission control (503 + `Retry-After`), per-attribute isolation, JSON logs, `/healthz` `/readyz`, hardened Docker image |
| Bonus: streaming | `WS /ws/analyze` with EMA-aggregated partial results; CLI client |
| Bonus: second attribute | All three attributes |
| Bonus: eval harness | Common Voice 17: accuracy, coverage, ECE, Brier, confusion, reliability, age MAE; local vs Gemini |
| Owner request: metrics portal | `/stats` registry, bench/eval/load reports, `/portal` with an SLO scorecard |

Size: about 9,200 lines of Python (app, scripts, tests), 1,500 lines of UI/portal, 3,800 lines of docs; 159 offline tests plus real-model tests.

## 3. Timeline (2026-12-15)

| Time | What happened |
|---|---|
| ~20:15–21:37 | **Planning.** Plan, HLD, LLD, OpenAPI/AsyncAPI contract and ADRs, reviewed in Plan Canvas. The owner cut the box from 6 h to 3 h, added the metrics portal, delegated the open questions and approved. |
| 21:37 | Docs committed; agent loop rebuilt from the owner's earlier projects (`AGENTS.md`, `opencode.json`, `oc.sh`) |
| 21:40–22:00 | T1 scaffold. Provider switching (see §4). T2 decode/quality and T4 inference in parallel. Plan amended (A-001…A-006) and re-approved. |
| 22:00–22:45 | Owner decision: the Dialflo key powers the **service's** inference, so the Gemini backend went in (T10); OpenCode moved back to GLM 5.3. T3 API, T6 UI. |
| 22:45–23:15 | T5 metrics + Docker, T8 reports, T7 streaming, T9 portal. HTTP latency check found and fixed per-thread torch limits. |
| 23:15–23:44 | Container latency work (§5) and T11 ONNX; final eval, bench, load and container gate; README |

## 4. How we worked

**Claude Code** wrote the plan, the docs and every ticket, and reviewed each result cold: it read the diff, re-ran the tests, ran real-model checks on speech clips, made HTTP and container measurements, and only then committed. **OpenCode** implemented the tickets in two lanes with disjoint file ownership, using the pattern from the owner's Parashar and Superplane projects (`opencode run --standalone`, a shell allow-list, no commits, no `docs/` edits).

| Ticket | Model | OpenCode time | Notable review findings |
|---|---|---|---|
| T1 scaffold | opencode/big-pickle (free) | 8 min | duplicate weights (+363 MB) dropped; relative report paths |
| T2 decode + quality | gemini-4-hydrogen (Dialflo gateway) | 5 min | clean; all clips graded as expected |
| T4 inference | gemini-4-hydrogen (Dialflo gateway) | 7 min | int8 slower on arm64, so off by default (native) |
| T3 API | opencode-go/glm-5.3 | 20 min | Starlette 0.41 spool attribute; e2e on 7 clips |
| T6 UI | glm-5.3 | 6 min | clean |
| T10 Gemini backend | glm-5.3 | 13 min | real gateway call + bad-key fallback verified |
| T5 metrics + Docker | glm-5.3 | 24 min | run ended before the container checks; the reviewer ran them |
| T8 bench/eval/load | glm-5.3 | 31 min | the language result led to the `LANGUAGE_CANDIDATES` prior |
| T9 portal | glm-5.3 | 21 min | clean; zero console errors |
| T7 streaming | glm-5.3 | 37 min | real Hindi stream converges 0.47 → 0.78 |
| T11 ONNX | glm-5.3 | 8 min | parity gate; int8 shifts age a few years (accuracy held) |

Model history: T1 ran on a free model while OpenCode Go was unavailable. T2 and T4 ran on the Dialflo gateway after the owner asked to use the key. The owner then reserved the key for the service's inference and recharged OpenCode Go, and T3 and T5–T11 ran on GLM 5.3. Total OpenCode time was about 178 min of agent runtime, about 2 h of wall clock across two lanes.

## 5. Key engineering findings

1. **PyTorch thread limits are per thread** under OpenMP. Models running in worker threads ignored the load-time limit and each used every core: a 5 s clip took 825 ms over HTTP against 267 ms in-process. Fixed by setting the limit in every worker thread, including Silero VAD (159 → 35 ms).
2. **Linux ARM PyTorch is about 4× slower than macOS PyTorch** for these models (no Accelerate). In the container: oneDNN off, int8 on, then **ONNX Runtime int8** for age/gender (373 → 207 ms), 3 threads per model and a 4 s speech window. End to end: 1,067 → **300 ms p50**.
3. **The quality gate is justified by data:** on `degraded` clips, gender accuracy drops from 0.98 to 0.74.
4. **The open 107-language prior fails on accented English** (Common Voice English: 40/103 correct). A deployment prior raises language accuracy from 0.74 to 0.86.
5. **Gemini via the gateway** is near-perfect on language but 3.9 s p50, so it's offered as an opt-in backend with a local fallback, not the default.

## 6. Machine resources used

**Development machine:** Apple M5 (10 CPU cores: 4 performance + 6 efficiency; 8-core GPU), 16 GB RAM, macOS 26.7. The Docker Desktop VM had 10 CPUs and 7.75 GB RAM (Linux aarch64).

| Resource | Used |
|---|---|
| **GPU** | **None.** All inference, export, eval and tests ran on CPU (PyTorch CPU, ONNX Runtime CPUExecutionProvider). The service needs no GPU. |
| **CPU at runtime (container)** | Idle 0.2%. Per request, about 4.3–4.8 cores busy for about 300 ms (two models in parallel, 3 threads each). One container sustains 2.8 req/s within the SLO. |
| **Memory at runtime** | Container about 945–970 MiB under load (RSS peak 1.13 GB) against a 3 GiB limit. Models load in 1.3 s. |
| **Disk** | Docker image 3.23 GB. Weights: age/gender 434 MB (safetensors + 87 MB ONNX int8), language 81 MB. Python venv 1.4 GB. Common Voice eval shards 644 MB. Samples 1.5 MB. Reports 136 KB. |
| **Network (build/dev only)** | About 430 MB of model weights, about 1.4 GB of pip wheels per environment (venv + image), 644 MB of eval data. The runtime is offline. |
| **Dialflo gateway (assessment key)** | About 70 service-inference calls (a 4-clip feasibility test, the backend review, the 60-clip Gemini eval), plus two OpenCode tickets (T2, T4) that ran on the gateway before the key was reserved for the service. |
| **Build time** | First Docker build about 10–15 min (torch wheel, weights, ONNX export, smoke load); rebuilds with code-only changes about 1–2 min |
| **Contention note** | Latency was measured on a busy host (load average 5–9 from the agent runs, the browser and macOS daemons). A quiet or x86 Linux host should be faster. |

## 7. Known gaps and next steps

- Age (0.44 strict) and open-set language (0.73) miss their portal targets. Next: calibration fitting (deferred), a telephony/noise eval slice, and an ONNX export of the language model to afford the 8 s window.
- The audeering weights are non-commercial (CC BY-NC-SA 4.0). A licence-clean head on ECAPA embeddings is outlined in ADR-0002.
- Deferred by plan: pitch fallback, the UI live mode, eval augmentation, accent, Prometheus export.
