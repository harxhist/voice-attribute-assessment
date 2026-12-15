# ADR-0003: Language ID with SpeechBrain VoxLingua107 ECAPA

**Date**: 2026-12-15
**Status**: accepted
**Deciders**: service author

## Context

The language field must return a best-effort language code (`en`, `hi`, …) with a confidence. Callers are likely to include Indian English, Hindi and other Indic languages, often code-switched. It has to fit in the latency budget next to the age/gender model, and run on CPU from public weights.

## Decision

We use **`speechbrain/lang-id-voxlingua107-ecapa`** (an ECAPA-TDNN trained on VoxLingua107, covering 107 languages, Apache-2.0). Its 107 log-posteriors go through temperature scaling, with an optional `LANGUAGE_CANDIDATES` prior (deferred in the 3-hour build) that restricts and renormalises the classes for a known deployment market. Labels are mapped to ISO 639-1, or ISO 639-3 when no 639-1 code exists.

## Alternatives Considered

### Alternative 1: Whisper language detection (`faster-whisper` tiny/base, int8)
- **Pros**: strong multilingual model; MIT licence; the same model could later transcribe
- **Cons**: the encoder always processes a 30 s padded window, so cost does not shrink for short clips; the tiny model's language ID is noticeably weaker; adds the CTranslate2 runtime
- **Why not**: latency and accuracy per millisecond on 5 s clips; documented as the swap-in alternative

### Alternative 2: MMS-LID (`facebook/mms-lid-126`)
- **Pros**: very wide coverage, wav2vec2-based
- **Cons**: about 1 B parameters, too slow on CPU for the budget
- **Why not**: latency

### Alternative 3: Text-based language ID after ASR
- **Pros**: very accurate on long text
- **Cons**: needs full ASR (slow), and transcripts add PII exposure
- **Why not**: latency and privacy

## Consequences

### Positive
- About 40–90 ms on CPU; fixed-size embedding; works on short clips
- 107 languages, including hi, bn, ta, te, mr, gu, kn, ml, pa and ur
- The same SpeechBrain stack supports the accent stretch goal (CommonAccent ECAPA)

### Negative
- Hindi/Urdu and other close pairs get confused (they are acoustically very similar)
- Code-switched speech gives a flat posterior, so the result is `unknown` more often
- Adds the SpeechBrain and torchaudio dependencies

### Risks
- SpeechBrain and HF Hub API drift. Mitigation: pin versions in P0; weights baked at build; a smoke load in the Docker build.
- Read-only filesystem breaks `from_hparams` symlinking. Mitigation: `source == savedir` pre-populated at build; verified in P0 under `read_only: true`.
