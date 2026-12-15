# Requirements Traceability

> **Status:** accepted · **Date:** 2026-12-15 · Source: the root [README.md](../README.md) (the assessment brief)

Every requirement in the brief, mapped to its design, implementation and verification.

## Functional

| ID | Requirement (README) | Design | Implementation | Verification | Phase |
|---|---|---|---|---|---|
| FR-01 | Accept audio over HTTP (multipart) — *Task 1* | [HLD §5](HLD.md#5-request-flow-post-analyze), [LLD §9.2](LLD.md#92-post-analyze-appmainpy) | `app/main.py` | TC-API3 | P3 |
| FR-02 | Handle compressed codecs — *Task 1* | [ADR-0004](adr/0004-in-memory-decoding-pyav.md), [LLD §5](LLD.md#5-audio-ingestion-appaudiopy) | `app/audio.py` | TC-A1–A7 | P1 |
| FR-03 | Handle noisy environments — *Task 1* | [ADR-0005](adr/0005-quality-gate-and-abstention.md), [LLD §6](LLD.md#6-quality-gate-appqualitypy) | `app/audio.py`, `app/quality.py` | TC-Q*, eval `snr*` slices | P1 |
| FR-04 | Gender `male\|female\|unknown` + confidence — *Task 2* | [ADR-0002](adr/0002-age-gender-audeering-wav2vec2.md), [LLD §7.1, §8.2](LLD.md#71-agegenderestimator-audeeringwav2vec2-large-robust-6-ft-age-gender) | `app/estimators/age_gender.py`, `app/calibration.py` (`pitch.py` deferred) | TC-P3–4, TC-I6, eval | P2 |
| FR-05 | Age bracket `18-30\|31-45\|46-60\|60+\|unknown` — *Task 2 / bonus* | [ADR-0002](adr/0002-age-gender-audeering-wav2vec2.md), [ADR-0006](adr/0006-confidence-calibration.md), [LLD §8.3](LLD.md#83-age-bracket) | `app/calibration.py` | TC-P1–2, eval | P2 |
| FR-06 | Language / accent, best effort — *Task 2 / bonus* | [ADR-0003](adr/0003-language-id-voxlingua107-ecapa.md), [LLD §7.2, §8.4](LLD.md#72-languageestimator-speechbrainlang-id-voxlingua107-ecapa) | `app/estimators/language.py` | TC-P7, eval | P2 |
| FR-07 | Reason about the inference approach — *Task 2* | ADR-0002, ADR-0003, [HLD §7](HLD.md#7-model-selection) | root README "Approach" section | Review | P8 |
| FR-08 | `POST /analyze` returns the contract exactly — *Task 3* | [Contract](contract/API_CONTRACT.md), [`openapi.yaml`](contract/openapi.yaml) | `app/models.py`, `app/main.py` | TC-C*, `tests/test_analyze.py` | P3 |
| FR-09 | Confidence score + `audio_quality` flag — *Task 3* | [ADR-0005](adr/0005-quality-gate-and-abstention.md), [ADR-0006](adr/0006-confidence-calibration.md) | `app/quality.py`, `app/calibration.py` | TC-Q*, TC-P*, TC-C1–4 | P1–P3 |
| FR-10 | UI: record **or** upload, show prediction + confidence, wired front to back — *Task 4* | [LLD §11](LLD.md#11-ui-appstatic) | `app/static/*` | TC-API12, TC-E2E1–2 | P4 |
| FR-11 | Fail gracefully (bad upload → `insufficient`, not 500) — *Task 5* | [OPERATIONS §5](OPERATIONS.md#5-failure-matrix), [LLD §9.4](LLD.md#94-errors-apperrorspy) | `app/errors.py`, `app/inference.py` | TC-API4, TC-I2–3, TC-API11 | P3, P5 |
| FR-12 | Basic logging and timing — *Task 5* | [LLD §14](LLD.md#14-observability-appobservabilitypy) | `app/observability.py` | TC-O1, TC-API3 | P5 |
| FR-13 | Containerised; `docker compose up` with public weights only — *Task 5* | [ADR-0010](adr/0010-bake-weights-offline-runtime.md), [OPERATIONS §2](OPERATIONS.md#2-docker) | `Dockerfile`, `docker-compose.yml`, `scripts/download_models.py` | TC-D1–2 | P5 |
| FR-14 | **Bonus:** WebSocket with progressive predictions | [ADR-0009](adr/0009-streaming-pcm-websocket.md), [`asyncapi.yaml`](contract/asyncapi.yaml), [LLD §10](LLD.md#10-streaming-appstreamingpy) | `app/streaming.py`, `scripts/ws_client.py` (UI live mode deferred) | TC-W1–W2 | P7 |
| FR-15 | **Bonus:** a second attribute | FR-04 + FR-05 + FR-06 (all three built) | — | — | P2 |
| FR-16 | **Bonus:** eval harness on a public dataset: accuracy + calibration | [EVALUATION.md](EVALUATION.md) | `scripts/eval.py` | Eval report; ECE before vs after | P6 |
| FR-18 | **Reviewer request:** measure, quantify and justify the pipeline (latency and all major metrics) in a small portal in the repo | [METRICS.md](METRICS.md), [ADR-0011](adr/0011-metrics-portal-in-process.md), [LLD §15](LLD.md#15-metrics-registry-and-portal), [`openapi.yaml`](contract/openapi.yaml) `Stats`/`*Report` | `app/metrics.py`, `app/static/portal.*`, `scripts/bench.py`, `scripts/eval.py`, `scripts/loadgen.py` | TC-M1–M7 | P5, P6, P9 |
| FR-17 | *Stretch:* English accent | [LLD §7.4](LLD.md#74-accentestimator-stretch-enable_accenttrue) | `app/estimators/accent.py` | Contract change first | — |

## Non-functional

| ID | Requirement (README) | Design | Verification | Phase |
|---|---|---|---|---|
| NFR-01 | Under 500 ms end to end on a 5 s chunk | [PLAN §7](PLAN.md#7-latency-budget-5-s-clip-4-vcpu-x86), [ADR-0007](adr/0007-cpu-inference-concurrency.md) | TC-PERF1 (`scripts/bench.py`), `processing_ms` | P0, P8 |
| NFR-02 | Audio is PII, not persisted past the request, and documented | [PRIVACY.md](PRIVACY.md), [ADR-0008](adr/0008-privacy-request-scoped-memory.md) | TC-PR1–3 | P5 |
| NFR-03 | Portable: no external deps beyond public weights | [ADR-0010](adr/0010-bake-weights-offline-runtime.md) | TC-D2 (`--network none`) | P5 |
| NFR-04 | Real-world audio: degrade gracefully, surface quality | [ADR-0005](adr/0005-quality-gate-and-abstention.md) | TC-Q*, eval augmentation slices | P1, P6 |
| NFR-05 | Good tests are part of the signal | [TEST_PLAN.md](TEST_PLAN.md) | ≥ 80 % coverage on `app/` | all |
| NFR-07 | Use the provided key (Dialflo gateway) for AI usage, as the README's "A note" asks | [PLAN §12 A-001](PLAN.md#a-001-ai-workflow-opencode-implements-on-the-dialflo-gateway-claude-plans-and-reviews), [ADR-0012](adr/0012-opencode-on-dialflo-gateway.md) | `opencode.json` provider `dialflo/gemini-4-hydrogen`; per-ticket OpenCode reports | all |
| NFR-06 | Time box: **3 hours** (set by the reviewer; the README allows up to 6) | [PLAN §2, §5, §6, §9](PLAN.md#5-phases) | Phase checkpoints, parallel tracks, cut lines | all |
