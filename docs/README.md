# Docs: Caller Attribute Inference Service

Planning and design documents for the Dialflo voice-attribute assessment: gender, age bracket and language from caller audio, with Tasks 1–5 and the bonus tasks.

## Reading order

| # | Document | What it answers |
|---|---|---|
| 1 | [PLAN.md](PLAN.md) | What we build, in what order, in **3 hours**: scope, phases, parallel tracks, cut lines, risks, decisions |
| 2 | [REQUIREMENTS.md](REQUIREMENTS.md) | Every README requirement mapped to design, code and tests |
| 3 | [HLD.md](HLD.md) | Architecture, flows, model choices, deployment, NFRs, ethics |
| 4 | [LLD.md](LLD.md) | Modules, types, algorithms, thresholds, configuration, UI, streaming internals |
| 5 | [contract/API_CONTRACT.md](contract/API_CONTRACT.md) | What the API promises; [openapi.yaml](contract/openapi.yaml) and [asyncapi.yaml](contract/asyncapi.yaml) are authoritative |
| 6 | [METRICS.md](METRICS.md) | Every metric that quantifies the pipeline (latency, quality, accuracy, calibration, load), its target and the decision it justifies; the `/portal` design |
| 7 | [adr/](adr/README.md) | Twelve decision records: the alternatives and why they were rejected |
| 8 | [EVALUATION.md](EVALUATION.md) | Eval harness: datasets, label mapping, metrics, calibration fitting |
| 9 | [TEST_PLAN.md](TEST_PLAN.md) | Test strategy and case list per phase |
| 10 | [OPERATIONS.md](OPERATIONS.md) | Docker, configuration, health, portal, failure matrix, troubleshooting |
| 11 | [PRIVACY.md](PRIVACY.md) | How audio stays ephemeral, and how that is verified |
| 12 | [RUNBOOK.md](RUNBOOK.md) | Set up, run, verify, reproduce every number, operate, troubleshoot |
| 13 | [BUILD_SUMMARY.md](BUILD_SUMMARY.md) | What we built, timeline, how the agents worked, findings, and machine resources used |
| — | [ASSESSMENT_BRIEF.md](ASSESSMENT_BRIEF.md) | The original assessment brief |

## Conventions

- **Status:** every doc is *proposed* until the plan is approved, then *accepted*.
- **(P0)** marks a value the spike checks and may change. The final number goes into the relevant ADR.
- **Amendments** after the plan was approved are in [PLAN §12](PLAN.md#12-amendments-since-approval): how the build is done (OpenCode on the Dialflo gateway), eval data, sample clips and runtime corrections.
- **Deferred** marks parts of the target design that are fully specified but not built in the 3-hour core. [PLAN §2](PLAN.md#2-scope-for-the-3-hour-build) gives the back-fill order.
- Diagrams are Mermaid and render on GitHub and in Plan Canvas.
- Contract changes follow [API_CONTRACT §7](contract/API_CONTRACT.md#7-versioning-and-change-policy): change the YAML first, then the code.
