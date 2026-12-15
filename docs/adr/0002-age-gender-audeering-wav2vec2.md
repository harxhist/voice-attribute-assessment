# ADR-0002: Age and gender from audeering wav2vec2 6-layer, with an F0 fallback

**Date**: 2026-12-15
**Status**: accepted
**Deciders**: service author

## Context

We need gender (male/female/unknown) and a 4-way adult age bracket from audio with background, road and environmental noise. The total latency budget is 500 ms on CPU. Classic acoustic features (F0, formants) separate gender reasonably well on clean adult speech but are weak for age and fragile in noise. Training a model ourselves does not fit in a 3-hour build.

## Decision

We use **`audeering/wav2vec2-large-robust-6-ft-age-gender`**: wav2vec2-large-robust pruned to 6 transformer layers, fine-tuned on aGender, Mozilla Common Voice, TIMIT and VoxCeleb2. One forward pass gives a 3-way gender softmax (female, male, child) and an age regression (about 0–1 for 0–100 years). We apply dynamic int8 quantisation to its linear layers if P0 shows no accuracy loss. When the model fails or times out, a **median-F0 heuristic** (`librosa.yin`) provides gender only, capped at 0.75 confidence. *The fallback is deferred in the 3-hour build. Until it is built, a model failure makes both gender and age `unknown`.*

## Alternatives Considered

### Alternative 1: The 24-layer audeering model
- **Pros**: somewhat better accuracy, per the model card
- **Cons**: about 4× the transformer compute; likely to exceed 500 ms on CPU
- **Why not**: the latency budget; the 6-layer variant exists for exactly this trade-off

### Alternative 2: ECAPA speaker embeddings + logistic heads trained on Common Voice
- **Pros**: licence-clean (Apache-2.0 model, CC0 labels); fast (~40 ms)
- **Cons**: needs a data pipeline and training inside the time box; CV age labels are decades, which do not align with the brackets
- **Why not**: time. It is the **production path** if the licence below rules out audeering.

### Alternative 3: Pitch and formant rules only
- **Pros**: tiny, explainable, no weights
- **Cons**: poor for age; degrades sharply in noise and on narrowband audio
- **Why not**: accuracy; kept only as the fallback

## Consequences

### Positive
- One model serves two attributes, which saves both latency and memory
- The noise-robust pre-training matches call conditions
- The continuous age output enables a principled bracket probability (ADR-0006)

### Negative
- **Licence: CC BY-NC-SA 4.0 (non-commercial).** That is acceptable for an assessment, not for Dialflo production use.
- The HF repo ships no modelling code, so the `AgeGenderModel` class is copied from the model card
- The model is trained on mostly European-language corpora, so age error may be higher for Indian-accented speech

### Risks
- Label order or age scaling is misread. Mitigation: P0 checks them on a known clip.
- CPU latency over budget. Mitigation: int8, 8 s window cap, ONNX (ADR-0007).
- Licence blocks commercial adoption. Mitigation: Alternative 2 is documented as the drop-in replacement behind the same `Estimator` interface.
