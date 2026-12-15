# API Contract

> **Status:** accepted · **Date:** 2026-12-15 · Version **1.1.0** (1.1.0 adds the metrics surface: `/stats`, `/reports/{name}`, `/portal`)

This page explains what the contract means. It does **not** restate every schema. When this page and the YAML files disagree, the YAML wins.

| Boundary | Authoritative artifact |
|---|---|
| REST: `POST /analyze`, `/healthz`, `/readyz` | [`openapi.yaml`](openapi.yaml) (OpenAPI 3.1) |
| Streaming: `WS /ws/analyze` | [`asyncapi.yaml`](asyncapi.yaml) (AsyncAPI 3.0; reuses `AnalyzeResponse` from the OpenAPI file) |

## 1. Consumers and owners

| Role | Who |
|---|---|
| Consumers | Voice agent platform (server to server); the bundled web UI; the eval harness (`--target` HTTP mode) |
| Provider owner | Service author (this repo); approves contract changes |
| Contract source | The files above. Code changes follow the contract, not the other way round (§7). |

## 2. Endpoints

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/analyze` | Analyse one clip (multipart) |
| `WS` | `/ws/analyze` | Progressive analysis of streamed PCM (bonus) |
| `GET` | `/healthz` | Liveness |
| `GET` | `/readyz` | Readiness (models loaded) |
| `GET` | `/stats` | Live metrics: aggregates over the rolling window (`Stats` schema; definitions in [METRICS.md](../METRICS.md)) |
| `GET` | `/reports/{name}` | Latest `bench-latest.json`, `eval-latest.json` or `load-latest.json` (`BenchReport` / `EvalReport` / `LoadReport`); 404 `not-found` if not produced yet |
| `GET` | `/portal` | Metrics portal. `/stats`, `/reports/*` and `/portal` exist only when `PORTAL_ENABLED=true` (the default) |
| `GET` | `/` | Minimal UI |

## 3. `POST /analyze`

### 3.1 Request

`multipart/form-data`:

| Part | Required | Notes |
|---|---|---|
| `audio` | yes | Any common container or codec (WAV, MP3, FLAC, OGG/Opus, WebM/Opus, MP4/AAC). The format is detected from the bytes. At most `MAX_UPLOAD_MB` (10 MB); only the first `MAX_AUDIO_SECONDS` (60 s) are decoded, and only the first `ANALYSIS_WINDOW_S` (8 s) of speech is analysed. |
| `contact_id` | no | UUID. Echoed back; generated when absent. |

```bash
curl -s -F "audio=@samples/sample.wav" -F "contact_id=3f1d2c9e-8a4b-4f61-9c2e-7d5b0a1e6f42" \
  http://localhost:8000/analyze
```

### 3.2 Response (200)

The shape is exactly the README contract:

```json
{
  "contact_id": "3f1d2c9e-8a4b-4f61-9c2e-7d5b0a1e6f42",
  "gender":      { "prediction": "female", "confidence": 0.94 },
  "age_bracket": { "prediction": "31-45",  "confidence": 0.56 },
  "language":    { "prediction": "en",     "confidence": 0.88 },
  "processing_ms": 214,
  "audio_quality": "good"
}
```

### 3.3 Field semantics

| Field | Meaning |
|---|---|
| `prediction` | The most likely class, or `unknown` when the service abstains |
| `confidence` | Calibrated probability that `prediction` is right, rounded to 2 dp. It is already reduced for `degraded` audio. **`unknown` always has `confidence: 0`.** |
| `gender.prediction` | `male` · `female` · `unknown`. Voices scored as a child return `unknown`. |
| `age_bracket.prediction` | `18-30` (18..30) · `31-45` (31..45) · `46-60` (46..60) · `60+` (61 and over) · `unknown`. **Age 60 belongs to `46-60`**, which settles the overlap in the README contract. |
| `language.prediction` | Lowercase BCP 47 primary subtag: ISO 639-1 where one exists (`en`, `hi`), otherwise ISO 639-3. `unknown` when not confident. |
| `processing_ms` | Server-side time from handler entry to response. It excludes the network and the multipart upload. |
| `audio_quality` | `good`: trust at face value · `degraded`: usable, confidences reduced · `insufficient`: every attribute is `unknown` |

### 3.4 Invariants

The schema enforces all of these, and both contract tests check them:

1. `prediction == "unknown"` ⇔ `confidence == 0`
2. `audio_quality == "insufficient"` ⇒ every `prediction == "unknown"`
3. No extra fields (`additionalProperties: false`)
4. `0 ≤ confidence ≤ 1`, and `processing_ms ≥ 0`

### 3.5 Errors

Every non-200 response is `application/problem+json` (RFC 9457) and includes a `request_id`.

| Situation | Status | `type` |
|---|---|---|
| Corrupt, empty, silent or speech-free audio | **200** with `insufficient` | n/a: not an error, by design |
| Body too large | 413 | `urn:vai:problem:payload-too-large` |
| Report not produced yet, or the metrics surface is disabled (`PORTAL_ENABLED=false`) | 404 | `urn:vai:problem:not-found` |
| Missing `audio` / bad `contact_id` | 422 | `urn:vai:problem:validation-error` |
| Models still loading | 503 + `Retry-After: 5` | `urn:vai:problem:model-loading` |
| Too many concurrent requests | 503 + `Retry-After: 1` | `urn:vai:problem:overloaded` |
| Unexpected failure | 500 | `urn:vai:problem:internal` |

### 3.6 Headers

| Header | Direction | Notes |
|---|---|---|
| `X-Request-ID` | in / out | Echoed if it matches `^[A-Za-z0-9._-]{1,64}$`, otherwise generated |
| `Server-Timing` | out | Per-stage ms. Diagnostic only; stage names are not covered by the versioning promise. |
| `Retry-After` | out (503) | Seconds |

## 4. `WS /ws/analyze` (bonus)

```text
client → {"type":"start","sample_rate":48000,"encoding":"pcm_s16le","channels":1}
server → {"type":"ready","session_id":"…","contact_id":"…","sample_rate":48000,"hop_ms":1000,"max_session_s":120}
client → <binary PCM16 LE mono frames …>
server → {"type":"partial","seq":1,"audio_ms":1000,"quality_reasons":["short_speech"],"result":{AnalyzeResponse}}
server → {"type":"partial","seq":2,…}
client → {"type":"stop"}
server → {"type":"final","seq":6,"audio_ms":5200,"quality_reasons":[],"result":{AnalyzeResponse}}
server → close 1000
```

- `result` is the same `AnalyzeResponse` schema, so the same invariants hold.
- Partials are **EMA-aggregated** across windows, so confidence usually rises as more speech arrives.
- Errors are sent as `{"type":"error","code":…,"message":…,"close_code":…}` and then the socket is closed. The codes and close codes are in [`asyncapi.yaml`](asyncapi.yaml).

## 5. Consumer guidance

- **Treat `unknown` as a first-class answer.** Do not personalise on it.
- Apply **your own threshold** on top if your use is riskier than greeting style. For example, only switch language when `language.confidence ≥ 0.7`.
- Read `audio_quality` before trusting any field. Under `degraded`, retry with a longer clip when you can.
- Use `/readyz` to decide when to send traffic. Retry 503s with jitter, honouring `Retry-After`.
- Ignore `Server-Timing` for business logic.

## 6. Non-goals of the contract

- Per-class probability distributions (they may be added later as an opt-in, additive change)
- Accent: a stretch goal. If built, it is an **additive** optional `language.accent` object, off by default (§7).
- Persisted results or lookup by `contact_id`: the service is stateless

## 7. Versioning and change policy

Follows the `contract-first` protocol:

1. Propose the consumer need and its compatibility impact.
2. Edit `openapi.yaml` / `asyncapi.yaml` **first**; bump `info.version` (semver).
3. Review the contract diff with the consumers.
4. Update the provider (Pydantic models) and consumers (UI, eval harness).
5. Both sides pass the contract tests against the same artifact before merging.

| Change | Version bump | Notes |
|---|---|---|
| New optional response field or opt-in query flag | minor | `additionalProperties: false` is relaxed only for the new field |
| New enum value in an existing field | **major** | Consumers may switch on the enum exhaustively |
| Removing or renaming a field; changing what a field or label means (e.g. bracket boundaries) | major | |
| Tuning default thresholds or calibration | none | Behavioural, not structural; noted in the changelog and eval report |

## 8. Verification

| Check | Where |
|---|---|
| Provider responses validate against `AnalyzeResponse` (good, degraded, insufficient, corrupt) | `tests/test_contract.py` (TC-C1…C4) |
| Problem responses validate against `Problem` for 413, 422 and 503 | `tests/test_contract.py` (TC-C5…C7) |
| The FastAPI-generated OpenAPI matches the authoritative schema for `AnalyzeResponse` | `tests/test_contract.py` (TC-C8) |
| WS `ready`, `partial`, `final` and `error` validate against `asyncapi.yaml` payloads | `tests/test_ws.py` (TC-W1…W5) |
| UI fixtures used in manual testing validate against `AnalyzeResponse` | `tests/test_contract.py` (TC-C9) |
| `/stats`, the portal's `mock-stats.json` and each report validate against `Stats` / `*Report` | `tests/test_metrics.py` (TC-M1, TC-M4, TC-M5) |
