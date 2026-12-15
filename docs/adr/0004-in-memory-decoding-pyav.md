# ADR-0004: Decode all codecs in memory with PyAV

**Date**: 2026-12-15
**Status**: accepted
**Deciders**: service author

## Context

Uploads arrive as WAV, MP3, FLAC, OGG/Opus, WebM/Opus (Chrome and Firefox MediaRecorder), MP4/AAC (Safari), and 8 kHz μ-law telephony audio. We must decode them to mono float32 at 16 kHz quickly, and must not write audio to disk (PII). The skeleton's Dockerfile installs the `ffmpeg` CLI.

## Decision

We decode with **PyAV** (`av`, which bundles the FFmpeg libraries) from an `io.BytesIO`. We use `av.AudioResampler(format="flt", layout="mono", rate=16000)`, stop at `MAX_AUDIO_SECONDS`, and map every codec error to `DecodeError`, which the API turns into `audio_quality: insufficient`.

## Alternatives Considered

### Alternative 1: `ffmpeg` CLI over stdin/stdout pipes
- **Pros**: universal; no Python binding
- **Cons**: about 20–40 ms of process start-up per request; **MP4 files with a trailing `moov` atom cannot be decoded from a non-seekable pipe**, so they would need a temp file, which breaks the no-disk rule
- **Why not**: latency, and the Safari/MP4 problem

### Alternative 2: `soundfile` (libsndfile) / `librosa.load`
- **Pros**: fast for WAV and FLAC
- **Cons**: no WebM or MP4/AAC support; `librosa.load` falls back to `audioread`, which uses temp files or subprocesses
- **Why not**: misses the browser formats

## Consequences

### Positive
- One code path for every container, with no subprocess and no temp file
- A seekable `BytesIO` handles MP4 with the `moov` atom at the end
- The system `ffmpeg` package can be dropped from the image (about −80 MB)

### Negative
- PyAV wheels are large (~30 MB) and the API changes between major versions

### Risks
- A malicious file triggers an FFmpeg bug. Mitigation: size cap before decode, duration cap during decode, non-root read-only container, PyAV pinned to a current release.
- Decompression bombs. Mitigation: `MAX_AUDIO_SECONDS` stops decoding early.
