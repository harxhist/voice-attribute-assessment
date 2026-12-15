# ADR-0012: Implementation by OpenCode on the Dialflo gateway; Claude plans and reviews

**Date**: 2026-12-15
**Status**: accepted
**Deciders**: owner (instructed), service author

## Context

The assessment is an AI-assisted build. The README asks candidates to use the provided key (the Dialflo gateway, which serves only `gemini-4-hydrogen`) for their AI usage, "however you'd actually work". The owner wants the project finished end to end quickly, with OpenCode as the implementer and Claude Code as planner and reviewer, reusing the two-agent setup from their earlier projects. The first runs used other OpenCode models; the owner corrected that.

## Decision

OpenCode implements every ticket on `dialflo/gemini-4-hydrogen`: an OpenAI-compatible provider at `https://llm-gateway.dialflo.ai/v1`, with the key read from the environment. Claude Code writes the tickets, reviews each diff cold, reruns the tests and the real-model checks, and commits after review. At most two lanes run at once, each owning disjoint files. The key is loaded from `.env` into OpenCode's process only.

## Alternatives Considered

### Alternative 1: Gemini CLI as the implementer
- **Pros**: the tool the SETUP guide names; same gateway and key
- **Cons**: the owner's established loop (ticket briefs, permission allow-lists, per-lane file ownership, standalone runs) is built on OpenCode
- **Why not**: OpenCode on the same gateway meets the key requirement and keeps the proven workflow. The Gemini CLI remains a drop-in fallback.

### Alternative 2: Other OpenCode models (free tier, GLM)
- **Pros**: no budget or expiry limits on the assessment key
- **Cons**: breaks the assessment's instruction to use the provided key
- **Why not**: rejected by the owner.

### Alternative 3: Claude Code writes the code itself
- **Pros**: fewer hand-offs
- **Cons**: no independent reviewer; it does not use the assessment key
- **Why not**: the owner asked for the two-agent split.

## Consequences

### Positive
- All implementation AI usage goes through the assessment key, as required
- An independent review of every change; nothing is committed on the implementer's word
- Disjoint file ownership lets two lanes run in parallel without conflicts

### Negative
- Hand-off overhead per ticket (brief, run, review)
- The key's 6-hour expiry and its budget bound the build window

### Risks
- Key expiry or budget mid-ticket. Mitigation: the wrapper flags 401/402/429/expiry; the work stops and the owner gets a new key by email.
- Implementer drift from the LLD. Mitigation: tickets cite LLD sections; the reviewer checks the diff against them and the contract tests.
