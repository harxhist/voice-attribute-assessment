# ADR-0012: Implementation by OpenCode (GLM 5.3); Claude plans and reviews

**Date**: 2026-12-15
**Status**: accepted
**Deciders**: owner (instructed), service author

## Context

The assessment is an AI-assisted build. The owner wants the project finished end to end quickly, with OpenCode as the implementer and Claude Code as planner and reviewer, reusing the two-agent setup from their earlier projects. The Dialflo gateway key (`gemini-4-hydrogen`) was briefly used for OpenCode; the owner then reserved it for the **service's** inference (PLAN §12 A-007) and kept OpenCode on their own OpenCode Go plan.

## Decision

OpenCode implements every ticket on `opencode-go/glm-5.3`. Claude Code writes the tickets, reviews each diff cold, reruns the tests and the real-model checks, and commits after review. At most two lanes run at once, each owning disjoint files. The Dialflo key is never passed to OpenCode.

## Alternatives Considered

### Alternative 1: OpenCode on the Dialflo gateway (`gemini-4-hydrogen`)
- **Pros**: one AI provider for everything
- **Cons**: spends the expiring, budgeted assessment key on code generation instead of on the product
- **Why not**: the owner reserved the key for the service's inference backend

### Alternative 2: Gemini CLI as the implementer
- **Pros**: the tool the SETUP guide names
- **Cons**: the owner's loop (ticket briefs, permission allow-lists, per-lane file ownership, standalone runs) is built on OpenCode
- **Why not**: same reason as Alternative 1, and the OpenCode loop is proven

### Alternative 3: Claude Code writes the code itself
- **Pros**: fewer hand-offs
- **Cons**: no independent reviewer
- **Why not**: the owner asked for the two-agent split

## Consequences

### Positive
- Every change gets an independent review; nothing is committed on the implementer's word
- Disjoint file ownership lets two lanes run in parallel without conflicts
- The assessment key is spent where it shows in the product: the optional Gemini backend (A-007)

### Negative
- Hand-off overhead per ticket (brief, run, review)

### Risks
- OpenCode Go daily/weekly limits. Mitigation: at most two lanes; the wrapper flags 402/429; the work stops and the owner is told.
- Implementer drift from the LLD. Mitigation: tickets cite LLD sections; the reviewer checks the diff against them and the contract tests.
