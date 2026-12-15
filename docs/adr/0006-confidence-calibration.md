# ADR-0006: Confidence calibration: temperature, Gaussian age mass, quality cap

**Date**: 2026-12-15
**Status**: accepted
**Deciders**: service author

## Context

The contract carries a single `confidence` per attribute. Raw softmax scores from deep models are usually over-confident, and the age model outputs a continuous age rather than bracket probabilities. Consumers need a number they can threshold, one that means roughly "the probability this label is right".

## Decision

- **Classifiers** (gender, language): use temperature scaling, `softmax(log p / T)`, with one `T` per attribute fitted by the eval harness to minimise NLL on held-out Common Voice. `T` is stored in `calibration.json` and defaults to 1.
- **Age**: treat the regressed age μ as the mean of N(μ, σ²), truncated to [18, 100], and integrate it over each bracket ([18,31), [31,46), [46,61), [61,100]). σ starts at 10 years (model MAE ≈ 8 ⇒ σ ≈ MAE / 0.8) and is refitted by maximum likelihood on CV decade labels.
- **Child mass** is a probability on its own label, and maps to `unknown` for both gender and age.
- **Quality**: `degraded` multiplies confidence by 0.8. Per-attribute minimums (gender 0.60, age 0.35, language 0.40) turn a low-confidence result into `unknown` with confidence 0.
- The two-stage API `to_probs()` → `decide()` lets streaming average probability vectors before deciding.

## Alternatives Considered

### Alternative 1: Raw softmax / raw distance to bracket edges
- **Pros**: zero work
- **Cons**: over-confident; a distance heuristic is not a probability
- **Why not**: consumers would threshold numbers that do not mean anything

### Alternative 2: Isotonic regression / Platt scaling per class
- **Pros**: more flexible than a single temperature
- **Cons**: needs more labelled data per class; risks overfitting a few hundred clips; more state to ship
- **Why not**: temperature scaling is the standard robust choice for small calibration sets

### Alternative 3: Re-train the age head as a 4-way classifier
- **Pros**: direct bracket probabilities
- **Cons**: training time; CV decade labels do not line up with the brackets
- **Why not**: time; the Gaussian approach uses the existing regression honestly

## Consequences

### Positive
- Calibration error is measurable (ECE, Brier score) and improvable without touching code
- Age confidence is honest: middle brackets rarely go above about 0.6, which is why their threshold is lower

### Negative
- **3-hour build:** temperature and σ fitting are deferred, so T = 1 and σ = 10 ship. Gender and language confidences are therefore raw (likely over-confident) until fitted. The eval harness reports ECE, so the gap is visible.
- Gaussian error is an assumption; real age error is skewed (older speakers tend to be under-estimated)
- Calibration fitted on Common Voice read speech may not transfer to spontaneous call speech

### Risks
- A miscalibrated file in production. Mitigation: `calibration.json` records its dataset, size and date; an invalid file falls back to defaults with a warning.
