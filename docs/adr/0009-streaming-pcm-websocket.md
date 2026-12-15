# ADR-0009: Streaming: raw PCM16 over WebSocket with EMA aggregation

**Date**: 2026-12-15
**Status**: accepted
**Deciders**: service author

## Context

The bonus asks for a WebSocket endpoint that emits progressive predictions as chunks arrive. Browser MediaRecorder WebM/Opus chunks are **not** independently decodable (only the first chunk has the container header). Call platforms usually expose raw PCM or μ-law frames. Inference costs about 200 ms, so running it on every 20 ms frame is impossible.

## Decision

- **Wire format:** a JSON `start` message (declaring `sample_rate` ∈ {8000, 16000, 44100, 48000}, `encoding: pcm_s16le`, mono), then **binary raw PCM16 LE frames** of any size, then `stop`. The server sends `ready`, `partial`… and `final`, or `error` plus a close code. The contract is `asyncapi.yaml`.
- **Server:** a per-session ring buffer (15 s) at the source rate. Every `WS_HOP_S=1 s` of new audio, if no inference is in flight, it resamples the latest window to 16 kHz and runs the same `Predictor.analyze_wave()` as REST, under the shared limiter. Busy hops are coalesced, never queued.
- **Aggregation:** an EMA of the per-attribute probability vectors (α = 0.5, halved for degraded windows, skipped for insufficient ones), then the same `decide()` policy. This makes partials stable and lets confidence grow with evidence.
- **Limits:** 120 s per session, 10 s idle timeout, and odd-byte carry-over between frames.

## Alternatives Considered

### Alternative 1: Stream MediaRecorder WebM chunks
- **Pros**: no AudioWorklet needed in the browser
- **Cons**: chunks after the first cannot be decoded alone; the server would re-decode an ever-growing blob
- **Why not**: CPU cost grows quadratically; fragile

### Alternative 2: Server-Sent Events plus chunked POSTs
- **Pros**: plain HTTP
- **Cons**: two channels; awkward session state; the README names WebSocket
- **Why not**: the requirement and its complexity

### Alternative 3: Last window only, no aggregation
- **Pros**: simplest
- **Cons**: predictions flicker between windows; ignores evidence already gathered
- **Why not**: poor UX and accuracy; an EMA is cheap

## Consequences

### Positive
- Same pipeline and policy as REST, so a final result is comparable with a REST result on the same audio
- Bounded CPU per session (at most one inference in flight) and bounded memory (ring buffer)

### Negative
- The client must produce PCM (an AudioWorklet in the browser; most telephony stacks already do)
- About 1 s of granularity between updates

### Risks
- Many concurrent sessions starve REST. Mitigation: the shared limiter; coalescing hops; future per-session rate limits.
