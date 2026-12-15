# ADR-0010: Bake public weights into the image; offline at runtime

**Date**: 2026-12-15
**Status**: accepted
**Deciders**: service author

## Context

`docker compose up` must work "with no external deps beyond public model weights". Downloading weights on first request adds 10–60 s of latency and a runtime dependency on Hugging Face. A download at container start delays readiness and fails in egress-restricted networks. The compose file hints at an optional cache volume.

## Decision

A Docker build step runs `python -m scripts.download_models --dest /models`. It uses `huggingface_hub.snapshot_download` for the two HF repos (audeering age/gender, SpeechBrain VoxLingua107), **pinned to commit SHAs** chosen in P0, downloading only what the service loads (safetensors, not the duplicate `pytorch_model.bin`; about 430 MB of weights in total). Silero VAD ships inside its pip wheel. The build ends with a smoke load of every model. At runtime the container sets `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` and `HF_HUB_DISABLE_TELEMETRY=1`, and mounts `/models` read-only as part of the image.

Install CPU-only torch from the PyTorch CPU index so the image does not carry CUDA libraries.

## Alternatives Considered

### Alternative 1: Download on first run into a named volume
- **Pros**: smaller image; weights cached across rebuilds
- **Cons**: the first start needs internet; slow readiness; mutable state outside the image
- **Why not**: portability and reproducibility; offline runs would fail

### Alternative 2: Commit weights to git (LFS)
- **Pros**: fully self-contained repo
- **Cons**: about 500 MB in the repo; licence redistribution concerns (NC-SA)
- **Why not**: repo hygiene and licence; fetching from the public source keeps attribution clean

## Consequences

### Positive
- `docker compose up` after a build works offline; deterministic weights via pinned revisions
- Readiness takes about 10–20 s (load plus warm-up), not minutes

### Negative
- Image is about 2 GB; the first build takes several minutes and needs internet
- Updating a model means rebuilding the image

### Risks
- A pinned HF revision is removed upstream. Mitigation: record SHA-256 sums; document a manual fallback path for `MODEL_DIR`.
