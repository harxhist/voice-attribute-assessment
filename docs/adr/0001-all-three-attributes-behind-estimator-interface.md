# ADR-0001: Build all three attributes behind one Estimator interface

**Date**: 2026-12-15
**Status**: accepted
**Deciders**: service author (reviewed in Plan Canvas)

## Context

The README asks for **one** attribute done well, with a second attribute as a bonus. Gender and age can come from one model and one forward pass (ADR-0002), and a language-ID model adds about 50 ms (ADR-0003). The contract already has all three fields. The risk is spreading the 3-hour box too thin, or tangling model code into the request path so that one model's failure breaks the whole response.

## Decision

We implement gender, age bracket **and** language. Each model wrapper implements a small `Estimator` protocol (`load`, `warmup`, `estimate`). A `Predictor` façade runs the estimators in parallel under a deadline, so a failure or timeout in one makes only that attribute `unknown`. Calibration and abstention live in pure functions, separate from the models (ADR-0006).

## Alternatives Considered

### Alternative 1: One attribute only (gender)
- **Pros**: least work; easiest to reach high accuracy
- **Cons**: leaves both the bonus and obvious product value unclaimed, since the age model comes free with gender
- **Why not**: the marginal cost of age (free) and language (one small model) is low next to the value

### Alternative 2: Monolithic `predict()` with every model inline
- **Pros**: fewer files
- **Cons**: one exception or slow model takes down every attribute; hard to unit-test the policy; streaming cannot reuse it
- **Why not**: the README weighs "fail gracefully" heavily; isolation is cheap with a protocol

## Consequences

### Positive
- Per-attribute isolation and deadlines; partial results are always possible
- Policy maths can be unit-tested with fake estimators, without loading weights
- Swapping a model (for example Whisper for language) touches one file

### Negative
- Two model runtimes (transformers and SpeechBrain) mean a larger image and more dependency pins
- More surface to test in three hours; absorbed by trimming depth rather than breadth (PLAN §2) and by parallel tracks (PLAN §6)

### Risks
- Time overrun. Mitigation: cut lines in PLAN §9; language is the first optional piece to defer if P2 slips.
