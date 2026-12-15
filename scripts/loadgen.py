"""Closed-loop load test against a running service (LLD §15.2, METRICS §2.A).

Usage:
    python -m scripts.loadgen --url http://127.0.0.1:8000 --clip samples/sample.wav --requests 50 --steps 1,2,4,8

Each step keeps `concurrency` workers in a closed loop — a worker starts its
next request only after the previous one completes — until `requests`
requests are done, then reports achieved rps, client-side latency
percentiles, the 503 rate and status counts. Writes
``reports/load-latest.json`` (`LoadReport`); ``max_rps_at_slo`` is the highest
achieved rps with p95 < 500 ms and no 503s. The service must already be up
(checked through /readyz); this script never starts one itself.
"""

from __future__ import annotations

import argparse
import logging
import os
import threading
import uuid
from collections import Counter
from collections.abc import Mapping, Sequence
from itertools import count
from pathlib import Path
from time import perf_counter
from typing import Any

import httpx

from scripts.report_io import percentiles, write_report

log = logging.getLogger(__name__)

SLO_LATENCY_MS = 500.0


def run_step(
    base_url: str,
    audio: bytes,
    *,
    concurrency: int,
    requests: int,
    timeout_s: float,
) -> dict[str, Any]:
    """One closed-loop step; returns a `LoadReport` step object."""
    lock = threading.Lock()
    latencies: list[float] = []
    statuses: Counter[str] = Counter()
    transport_errors = 0
    taken = count()

    def worker() -> None:
        nonlocal transport_errors
        client = httpx.Client(base_url=base_url, timeout=timeout_s)
        try:
            while True:
                with lock:
                    i = next(taken)
                if i >= requests:
                    break
                t0 = perf_counter()
                try:
                    res = client.post(
                        "/analyze",
                        files={"audio": ("clip.wav", audio, "audio/wav")},
                        data={"contact_id": str(uuid.uuid4())},
                    )
                except httpx.HTTPError:
                    with lock:
                        transport_errors += 1
                    continue
                ms = (perf_counter() - t0) * 1000.0
                with lock:
                    latencies.append(ms)
                    statuses[str(res.status_code)] += 1
        finally:
            client.close()

    threads = [threading.Thread(target=worker) for _ in range(max(1, concurrency))]
    t0 = perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = max(perf_counter() - t0, 1e-6)
    completed = sum(statuses.values())
    log.info(
        "loadgen.step",
        extra={
            "concurrency": concurrency,
            "rps": round(completed / elapsed, 2),
            "statuses": dict(statuses),
            "transport_errors": transport_errors,
        },
    )
    return {
        "concurrency": concurrency,
        "requests": requests,
        "achieved_rps": completed / elapsed,
        "latency_ms": percentiles(latencies),
        "rejected_rate": statuses["503"] / requests if requests else 0.0,
        "status_counts": dict(statuses),
        "transport_errors": transport_errors,
    }


def max_rps_at_slo(steps: Sequence[Mapping[str, Any]]) -> float | None:
    """Highest achieved_rps among steps with p95 < 500 ms and no 503s (else None)."""
    best: float | None = None
    for step in steps:
        latencies = step["latency_ms"]
        p95 = latencies.get("p95") if isinstance(latencies, Mapping) else None
        if p95 is None or float(p95) >= SLO_LATENCY_MS or float(step["rejected_rate"]) != 0.0:
            continue
        rps = float(step["achieved_rps"])
        if best is None or rps > best:
            best = rps
    return best


def build_load_report(
    *, steps: Sequence[Mapping[str, Any]], config: Mapping[str, Any]
) -> dict[str, Any]:
    """Assemble the `LoadReport` payload (validated in tests/test_reports.py)."""
    return {
        "steps": [dict(s) for s in steps],
        "max_rps_at_slo": max_rps_at_slo(steps),
        "config": dict(config),
    }


def _clip_seconds(audio: bytes, target_sr: int = 16000) -> float | None:
    from app.audio import decode
    from app.types import DecodeError

    try:
        return decode(audio, target_sr=target_sr, max_seconds=60.0).duration_s
    except DecodeError:
        return None


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Closed-loop load test against a running service.")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--clip", default="samples/sample.wav", help="audio clip to send (read only)")
    parser.add_argument("--requests", type=int, default=50, help="requests per step")
    parser.add_argument("--steps", default="1,2,4,8", help="comma-separated concurrency levels")
    parser.add_argument("--timeout", type=float, default=60.0, help="per-request client timeout in s")
    parser.add_argument("--reports-dir", default=os.environ.get("REPORTS_DIR", "reports"))
    return parser.parse_args(argv)


def _await_ready(url: str, timeout_s: float) -> bool:
    with httpx.Client(base_url=url, timeout=timeout_s) as client:
        try:
            return client.get("/readyz").status_code == 200
        except httpx.HTTPError:
            return False


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    steps_spec = [int(s) for s in args.steps.split(",") if s.strip()]
    if not steps_spec or args.requests < 1:
        log.error("loadgen.bad_arguments")
        return 1

    if not _await_ready(args.url, timeout_s=5.0):
        print(f"no ready service at {args.url}; start one first (uvicorn app.main:app)")
        return 1

    audio = Path(args.clip).read_bytes()
    clip_s = _clip_seconds(audio)
    # One unmeasured warm-up request so the first step is not paying for
    # connection setup.
    try:
        with httpx.Client(base_url=args.url, timeout=args.timeout) as client:
            client.post(
                "/analyze",
                files={"audio": ("clip.wav", audio, "audio/wav")},
                data={"contact_id": str(uuid.uuid4())},
            )
    except httpx.HTTPError:
        log.warning("loadgen.warmup_failed")

    steps = [
        run_step(args.url, audio, concurrency=c, requests=args.requests, timeout_s=args.timeout)
        for c in steps_spec
    ]
    for step in steps:
        p = step["latency_ms"]
        p50 = "-" if p["p50"] is None else f"{p['p50']:.0f}"
        p95 = "-" if p["p95"] is None else f"{p['p95']:.0f}"
        print(
            f"concurrency={step['concurrency']}: {step['achieved_rps']:.2f} rps, "
            f"p50={p50} p95={p95} ms, "
            f"rejected={step['rejected_rate']:.3f}, statuses={step['status_counts']}"
        )

    config = {
        "url": args.url,
        "requests": args.requests,
        "steps": steps_spec,
        "clip_s": round(clip_s, 3) if clip_s else None,
        "mode": "closed-loop httpx threads",
        "slo": {"p95_ms": SLO_LATENCY_MS, "rejected_rate": 0.0},
    }
    payload = build_load_report(steps=steps, config=config)
    report = write_report("load", payload, args.reports_dir)
    print(f"max_rps_at_slo: {report['max_rps_at_slo']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
