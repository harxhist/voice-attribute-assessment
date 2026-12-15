# ADR-0011: Metrics portal: in-process registry and a static portal page

**Date**: 2026-12-15
**Status**: accepted
**Deciders**: service author, with the reviewer's request in Plan Canvas

## Context

The reviewer wants every pipeline metric (latency, quality, accuracy, calibration, throughput) measured and quantified, so that each design choice is backed by numbers, and asked for a small portal in the repo. The numbers come from four places: live traffic, the benchmark, the eval harness and a load generator. Constraints: 3-hour build, `docker compose up` with no extra services, offline at runtime, no PII exposure.

## Decision

- An in-process **`MetricsRegistry`** (`app/metrics.py`). It is thread-safe, records one numeric record per request into a rolling window (`STATS_WINDOW=1000`) plus cumulative counters, and exposes aggregates at **`GET /stats`**, as specified in `openapi.yaml`.
- `scripts/bench.py`, `scripts/eval.py` and `scripts/loadgen.py` write **JSON reports** to `reports/`, served read-only at `GET /reports/{name}`.
- A **static portal** at `GET /portal` (`app/static/portal.html` + `portal.js`). It has no build step and no CDN; charts are inline SVG. It shows an SLO scorecard, live latency by stage, quality and coverage, eval accuracy and calibration, bench comparisons and startup/system info.
- The metric definitions and targets live in [METRICS.md](../METRICS.md).
- **Access:** the routes share the service port and sit behind `PORTAL_ENABLED` (default `true` for the assessment demo). Production sets it to `false` or restricts `/portal`, `/stats` and `/reports/*` at the gateway. A separate admin port was rejected as extra wiring for aggregate-only data.

## Alternatives Considered

### Alternative 1: Prometheus + Grafana in docker compose
- **Pros**: industry standard; time series; alerting
- **Cons**: two more containers and dashboard provisioning; heavier `docker compose up`; does not show offline eval or bench results without extra work
- **Why not**: too much setup for a 3-hour build. A Prometheus `/metrics` endpoint fed by the same registry stays in the hardening backlog.

### Alternative 2: Streamlit or Gradio dashboard
- **Pros**: quick charts in Python
- **Cons**: an extra heavy dependency and a second process or port; larger image
- **Why not**: a static page served by the same app is lighter and works offline

### Alternative 3: Notebook or markdown report only
- **Pros**: zero runtime code
- **Cons**: not live; cannot show the service's current latency or quality mix
- **Why not**: the reviewer asked for a portal that measures the running pipeline

## Consequences

### Positive
- One place to check and defend every SLO and design choice
- No new services or dependencies; works under `--network none`
- The UI is built against the `openapi.yaml` `Stats` example, so the portal and the service can be developed in parallel

### Negative
- In-memory only: metrics reset on restart, and there is no long-term history
- A rolling-window percentile is approximate under heavy load (bounded window)

### Risks
- The registry adds per-request overhead. Mitigation: it records about 15 numbers under a lock; snapshot work happens only when `/stats` is polled.
- Metrics could leak personal data. Mitigation: aggregates only; labels are opt-in; no per-request records are exposed (tested by TC-M3).
