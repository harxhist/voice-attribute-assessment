# ADR-0007: CPU inference: one process, warm models, bounded concurrency

**Date**: 2026-12-15
**Status**: accepted (P0 benchmark numbers will be appended)
**Deciders**: service author

## Context

The target is under 500 ms end to end for a 5 s clip, on CPU, inside a FastAPI async server. PyTorch inference is CPU-bound and would block the event loop. The skeleton builds the `Predictor` at import time. Several Uvicorn workers would each load about 1 GB of models, and torch's intra-op threads oversubscribe the CPUs under concurrency.

## Decision

- **One Uvicorn worker per container.** Models load once in a background task started from `lifespan`, then warm up. `/readyz` returns 503 until they are ready.
- Each request's whole sync pipeline (decode, quality, inference) runs via `anyio.to_thread.run_sync`, so the event loop stays free.
- **Admission control:** an `anyio.CapacityLimiter(MAX_CONCURRENCY=2)`. Waiting longer than `QUEUE_TIMEOUT_MS=1000` returns 503 `overloaded` with `Retry-After`.
- The two estimators run in **parallel** on a shared `ThreadPoolExecutor` under an `INFERENCE_TIMEOUT_MS=1500` deadline. `torch.set_num_threads(cpu_count // MAX_CONCURRENCY)`.
- Scale out by adding containers behind a load balancer, not by adding workers.
- The P0 bench decides parallel vs sequential and int8 vs fp32. The measured p50/p95 go here.

## Alternatives Considered

### Alternative 1: Several Uvicorn/Gunicorn workers
- **Pros**: process isolation; simple
- **Cons**: N copies of the models in RAM; thread oversubscription; slower cold start
- **Why not**: memory and CPU contention for no latency gain

### Alternative 2: Separate model server (Triton / TorchServe) plus a thin API
- **Pros**: dynamic batching; GPU-ready
- **Cons**: two services; heavy for `docker compose up`; a lot of setup for a 3-hour build
- **Why not**: scope; noted as the evolution path in HLD §13

### Alternative 3: Dynamic micro-batching inside the process
- **Pros**: better throughput under load
- **Cons**: adds queueing latency; variable-length audio needs padding
- **Why not**: optimises throughput at the cost of latency, which is the metric the README asks for

## Consequences

### Positive
- Predictable latency; overload is visible as 503 instead of latency creeping up without limit
- One copy of the models; fast health semantics

### Negative
- Throughput per container is about `MAX_CONCURRENCY / latency` (≈ 6–8 req/s at 250 ms)
- A timed-out thread cannot be killed; it runs to completion in the background (bounded by the limiter)

### Risks
- The P0 bench misses 500 ms. Mitigation, in order: int8 quantisation, then a 5 s analysis window, then sequential execution with all threads, then ONNX Runtime export.

## Benchmark results (2026-12-15, 5 s clip, server path, 20 requests)

| Where | Config | age/gender | language | end-to-end p50 | p95 |
|---|---|---|---|---|---|
| Native macOS (Apple silicon) | PyTorch fp32, 2 threads | 239 ms | 72 ms | 267 ms | 274 ms |
| Linux container | PyTorch fp32, 2 threads | ~1,000 ms | ~500 ms | 1,067 ms | 1,196 ms |
| Linux container | PyTorch int8, 4 threads, oneDNN off | 461 ms | 323 ms | 519 ms | 578 ms |
| Linux container | ONNX Runtime int8, 2 threads, 8 s window | 359 ms | 268 ms | 408 ms | 504 ms |
| **Linux container** | **ONNX Runtime int8, 3 threads, 4 s window** | **233 ms** | **160 ms** | **275 ms** | **310 ms** |

Findings: under OpenMP the torch thread limit is per thread, so it is set in each worker thread; oneDNN is slower for these models on Linux ARM; Silero VAD must run single-threaded; ONNX Runtime int8 is the biggest single win in the container (age/gender 373 → 207 ms in isolation); fewer threads per model tighten the tail on a loaded host. All runs were on an Apple-silicon host at load average 5–8.
