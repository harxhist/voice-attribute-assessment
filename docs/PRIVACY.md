# Privacy: How Audio Stays Ephemeral

> **Status:** accepted · **Date:** 2026-12-15 · Decision record: [ADR-0008](adr/0008-privacy-request-scoped-memory.md)

The README asks us to treat audio as PII, not to persist it beyond the request, and to note how we ensure that. This page is that note.

## 1. Data inventory

| Data | Sensitivity | Where it exists | Lifetime |
|---|---|---|---|
| Uploaded audio bytes | PII (voice is biometric-capable) | Request memory (`bytes`) | Until the handler returns |
| Decoded waveform / speech window | PII | Worker-thread memory (NumPy) | Until `analyze()` returns |
| Model activations / embeddings | Derived PII | Torch tensors in the worker | Until the forward pass returns |
| Predictions (gender, age, language) | Inferred personal data | Response body | Returned to the caller only; **not logged** by default |
| Request metadata (size, duration, quality, timings, request ID) | Low | Logs | Per the operator's log retention |
| WS session audio | PII | Session ring buffer (≤ 15 s) | Until the session closes |
| Metrics rolling window | Low (numbers only: timings, quality, confidences, `unknown` flags) | `MetricsRegistry` deque in RAM (≤ `STATS_WINDOW` records) | Until it is evicted or the process stops; only aggregates are exposed via `/stats` |
| Bench, eval and load reports | Low (aggregates) | `reports/*.json` | Until overwritten by the next run |

## 2. Data flow and lifetimes

```mermaid
flowchart LR
  C["Client"] -->|"TLS in production"| U["UploadFile, in RAM: spool threshold raised"]
  U --> B["bytes, in RAM"]
  B --> D["PyAV decode from BytesIO, in RAM"]
  D --> W["waveform, in RAM"]
  W --> M["models, in RAM"]
  M --> R["JSON response"]
  R --> C
  W -.->|"metrics only"| L["stdout logs: no audio, no labels"]
  X["Disk"]:::never
  classDef never stroke-dasharray: 5 5
```

Nothing in this flow writes to disk. The dashed **Disk** node marks a destination that is never used.

## 3. Guarantees and mechanisms

| Guarantee | Mechanism | Verified by |
|---|---|---|
| Uploads are not spooled to disk | Starlette `MultiPartParser.spool_max_size` raised to `MAX_UPLOAD_MB`; `UploadFile.close()` in `finally` | TC-PR1 |
| No temp files during decode | PyAV decodes from `BytesIO`; no `ffmpeg` subprocess, no `audioread` | TC-PR1, code review |
| Unexpected temp files cannot persist | Container `read_only: true`; `/tmp` is a RAM-backed `tmpfs` | Compose config, TC-D1 |
| No audio or labels in logs | JSON formatter with an explicit field allow-list; `LOG_PREDICTIONS=false` default; access log disabled | TC-PR2 |
| No caches or stores | Stateless service: no DB, cache, queue or volume | Architecture ([HLD §2](HLD.md#2-system-context)) |
| No outbound data | `HF_HUB_OFFLINE=1`, telemetry disabled, no third-party calls; works under `--network none` | TC-D2 |
| No crash dumps holding audio | `ulimits: core: 0`; error responses and logs exclude payloads | Compose config |
| WS audio released | Ring buffer cleared in the session's `finally` | TC-PR3 |
| Browser keeps nothing | Blobs in memory only; object URLs revoked; no `localStorage`/IndexedDB | UI code review |
| Metrics expose aggregates only | `RequestRecord` holds numbers and enums only; `/stats` returns percentiles, counts and histograms; label counts opt-in (`STATS_LABEL_COUNTS`) | TC-M3 |

## 4. Logging allow-list

**Allowed:** `ts`, `level`, `event`, `request_id`, `status`, `bytes`, `container`, `source_sr`, `duration_s`, `voiced_s`, `snr_db`, `audio_quality`, `quality_reasons`, `timings_ms`, `estimator`, `error_type`. Labels and confidences only when `LOG_PREDICTIONS=true`.

**Never:** audio bytes or samples, file names from the upload, request bodies, embeddings, client IP (left to the gateway), `contact_id` (the caller already knows it; correlation uses `request_id`).

## 5. Residual risks

| Risk | Notes and mitigation |
|---|---|
| Freed memory is not zeroed | Python and NumPy cannot reliably scrub memory. Data stays in RAM until it is overwritten, and is gone when the container stops. Accepted. |
| Host swap could page process memory to disk | Run on hosts without swap or with encrypted swap; operator responsibility (noted for deployment). |
| Transport | The service speaks plain HTTP inside the container; terminate TLS at the gateway or ingress in production. |
| Gemini backend (opt-in) | With `INFERENCE_BACKEND=gemini` the voiced speech window is sent over HTTPS to the Dialflo LLM gateway for that request. It is off by default; the local backend keeps all audio on the box. The service still stores nothing, and the key comes from the environment only. |
| Inferred attributes are personal data | They are returned only to the caller. The operator must have a lawful basis and a disclosed purpose (e.g. GDPR or India's DPDP Act). They are for personalisation, never for decisions with legal effect ([HLD §12](HLD.md#12-ethics-and-fairness)). |
| Eval datasets | Clips are read in place and never copied; the report contains only IDs, labels and metrics. |
