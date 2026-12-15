# Architecture Decision Records

Lightweight Nygard-style ADRs. All were accepted when the plan was approved in Plan Canvas on 2026-12-15. P0 measurements may lead to amendments, noted in the ADR's *Consequences* section.

| ADR | Title | Status | Date |
|-----|-------|--------|------|
| [0001](0001-all-three-attributes-behind-estimator-interface.md) | Build all three attributes behind one Estimator interface | accepted | 2026-12-15 |
| [0002](0002-age-gender-audeering-wav2vec2.md) | Age and gender from audeering wav2vec2 6-layer, with an F0 fallback | accepted | 2026-12-15 |
| [0003](0003-language-id-voxlingua107-ecapa.md) | Language ID with SpeechBrain VoxLingua107 ECAPA | accepted | 2026-12-15 |
| [0004](0004-in-memory-decoding-pyav.md) | Decode all codecs in memory with PyAV | accepted | 2026-12-15 |
| [0005](0005-quality-gate-and-abstention.md) | Quality gate and abstention instead of guessing | accepted | 2026-12-15 |
| [0006](0006-confidence-calibration.md) | Confidence calibration: temperature, Gaussian age mass, quality cap | accepted | 2026-12-15 |
| [0007](0007-cpu-inference-concurrency.md) | CPU inference: one process, warm models, bounded concurrency | accepted | 2026-12-15 |
| [0008](0008-privacy-request-scoped-memory.md) | Privacy: audio lives only in request memory | accepted | 2026-12-15 |
| [0009](0009-streaming-pcm-websocket.md) | Streaming: raw PCM16 over WebSocket with EMA aggregation | accepted | 2026-12-15 |
| [0010](0010-bake-weights-offline-runtime.md) | Bake public weights into the image; offline at runtime | accepted | 2026-12-15 |
| [0011](0011-metrics-portal-in-process.md) | Metrics portal: in-process registry and a static portal page | accepted | 2026-12-15 |
| [0012](0012-opencode-on-dialflo-gateway.md) | Implementation by OpenCode on the Dialflo gateway; Claude plans and reviews | accepted | 2026-12-15 |

New ADRs use [template.md](template.md) and the next free number.
