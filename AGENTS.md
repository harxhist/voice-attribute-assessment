# AGENTS.md

Instructions for the implementing agent (OpenCode). Read this first, then the docs each ticket names.

## Roles
| Role | Who | Does |
|---|---|---|
| Owner | the human | sets priorities, answers questions |
| Planner and reviewer | Claude Code | writes the docs, the contract and the tickets; reviews every change cold; runs the tests itself; commits after review |
| Implementer | OpenCode | does one ticket at a time; never commits, pushes or edits `docs/`, `AGENTS.md` or `opencode.json` |

Two OpenCode lanes may run at the same time. Each ticket lists the files your lane **owns**. Do not edit any other file, because another lane may be editing it. If you need a change outside your files, say so in your report.

## Source of truth
- `docs/PLAN.md`: scope for the 3-hour build. §2 lists **deferred** items; do not build them.
- `docs/LLD.md`: module design, signatures, algorithms and thresholds. Follow it; the ticket cites the sections.
- `docs/contract/openapi.yaml` and `docs/contract/asyncapi.yaml`: the **authoritative** API contract. Responses must validate against it. If the contract looks wrong, stop and report; do not work around it.
- `docs/METRICS.md`: metric definitions for `/stats` and the reports.

## Rules
1. **Python 3.11 venv at `.venv`.** Run everything as `.venv/bin/python …` and `.venv/bin/python -m pytest …`. Do not add a package that is not in LLD §12 without asking.
2. **Privacy:** audio is PII. Never write audio to disk (decode from `io.BytesIO`; no temp files, no `ffmpeg` subprocess), and never log audio, file names or predicted labels.
3. **No work at import time.** Models load in `Predictor.load()`, which the FastAPI lifespan calls. No module-level globals with side effects.
4. **Fail gracefully:** a bad upload returns 200 with `audio_quality: "insufficient"` and all attributes `unknown` (confidence 0.0), never a 500. One estimator failing only makes its own attributes `unknown`.
5. **Tests are part of the work.** Every ticket adds tests, and the "Done when" commands must pass. Most tests must run **without model weights** (inject fakes); tests that need weights are marked `@pytest.mark.models`. Never weaken or skip a test to get green.
6. Type hints everywhere, small functions, files under 400 lines, `logging` (never `print` in `app/`), and no bare `except:`.
7. Runtime is offline: no network calls from `app/`. Only `scripts/download_models.py` downloads (public Hugging Face weights).
8. Do not touch `.git`, `.env*`, or anything outside this repository.

## Report format (end every run with this)
```
## Report
Ticket: <id>
Files changed: <list>
Commands run: <command> -> <result line, e.g. "14 passed">
Deviations from the ticket/LLD: <none | list with reason>
Open questions: <none | list>
```
Keep the report under 40 lines and do not paste whole files.
