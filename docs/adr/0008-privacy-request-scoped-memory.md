# ADR-0008: Privacy: audio lives only in request memory

**Date**: 2026-12-15
**Status**: accepted
**Deciders**: service author

## Context

The README says to treat audio as PII, not to persist it beyond the request, and to note how we ensure that. Several common Python paths write audio to disk without anyone noticing. Starlette's `UploadFile` uses a `SpooledTemporaryFile` that rolls over to disk above 1 MB. `librosa` and `audioread` and the `ffmpeg` CLI use temp files for some formats. Debug logging can dump request bodies. Inferred attributes (gender, age) are personal data as well.

## Decision

- Raise Starlette's multipart spool threshold to `MAX_UPLOAD_MB`, so uploads stay in RAM. Close the `UploadFile` in a `finally` block.
- Decode only from `BytesIO` (ADR-0004); no temp files and no subprocesses.
- **Defence in depth:** the container runs `read_only: true` with `/tmp` as `tmpfs` (RAM-backed). Even an unexpected temp file never reaches persistent storage and disappears with the container.
- **Logs:** never log audio bytes, waveforms or file names. Predictions are logged only if `LOG_PREDICTIONS=true` (off by default). Logs carry metrics (sizes, durations, quality, timings) and a request ID.
- No caches, queues or databases. WebSocket ring buffers are cleared when the session closes.
- The runtime is offline (`HF_HUB_OFFLINE=1`, telemetry disabled), so nothing leaves the container.
- The UI keeps recordings in memory only and revokes object URLs after sending.
- A **privacy test** asserts that `/analyze` with a 3 MB upload creates no files in `/tmp` or the working directory.

## Alternatives Considered

### Alternative 1: Rely on `del` and garbage collection only
- **Pros**: no configuration
- **Cons**: does not address the spool-to-disk path or library temp files
- **Why not**: leaves the most likely leak open

### Alternative 2: Encrypt temp files
- **Pros**: protects data at rest
- **Cons**: complex key handling; still writes PII to disk
- **Why not**: not writing at all is simpler and stronger

## Consequences

### Positive
- A verifiable guarantee: tested in CI and enforced by the container's filesystem
- Logs are safe to ship to a central system

### Negative
- Uploads count fully against RAM: 10 MB × `MAX_CONCURRENCY` plus queued requests. The size cap and limiter bound this.
- Python cannot reliably zero freed memory; data persists in RAM until it is reused (documented as a residual risk in PRIVACY.md)

### Risks
- A dependency upgrade reintroduces temp-file use. Mitigation: the privacy test runs on every change; the read-only rootfs makes writes outside `/tmp` fail loudly.
