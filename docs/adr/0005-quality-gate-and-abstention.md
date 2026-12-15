# ADR-0005: Quality gate and abstention instead of guessing

**Date**: 2026-12-15
**Status**: accepted
**Deciders**: service author

## Context

The README says: "Degrade gracefully and surface `audio_quality` rather than silently returning garbage." Call audio has road and background noise, silence, clipping and narrowband codecs. Classifiers always output *some* softmax, even on pure noise, so honesty has to come from outside the model.

## Decision

Before inference we measure the clip and classify it as `good`, `degraded` or `insufficient`:

- **Silero VAD** gives voiced duration and the speech segments. Only the voiced window (up to 8 s) goes to the models.
- **Signal metrics**: SNR (speech vs non-speech frame energy, with a percentile fallback), overall level, clipping ratio, and effective bandwidth (99 % roll-off; the 3-hour build approximates it as `source_sr / 2`).
- **Rules** (configurable; LLD §6): `insufficient` skips the models entirely and returns all `unknown`. `degraded` multiplies confidences by 0.8. Below a per-attribute minimum confidence, the attribute becomes `unknown` with confidence 0.

We do **not** apply spectral denoising by default.

## Alternatives Considered

### Alternative 1: Denoise first (spectral gating, RNNoise, DeepFilterNet)
- **Pros**: cleaner audio to the eye and ear
- **Cons**: introduces artefacts the robust-trained models never saw; extra latency (DeepFilterNet ~50–100 ms); can erase pitch cues used for gender and age
- **Why not**: unproven benefit for these models; revisit with eval-harness evidence

### Alternative 2: A learned quality model (DNSMOS / NISQA)
- **Pros**: better correlation with perceived quality
- **Cons**: another model and its latency; perceived MOS is not the same as model reliability
- **Why not**: simple metrics are explainable and enough for the gate; thresholds are tuned against model accuracy in the eval harness

### Alternative 3: Always return the top class and let consumers threshold
- **Pros**: no information lost
- **Cons**: this is the "silently returning garbage" behaviour the README warns against
- **Why not**: the contract consumer is a real-time agent; `unknown` is the safe default

## Consequences

### Positive
- Bad inputs are cheap: models are skipped, giving about 20 ms responses
- VAD trimming improves both accuracy and latency
- Reason codes make the outcome explainable in the logs and the UI

### Negative
- The thresholds are heuristics until the eval harness tunes them
- Narrowband telephony is flagged `degraded` by default. This is deliberately conservative until a telephony eval slice measures accuracy (PLAN §11, decision 6); `NARROWBAND_HZ=0` flips it.

### Risks
- Over-abstention on real calls. Mitigation: the eval harness reports coverage alongside accuracy; thresholds are environment-configurable.
