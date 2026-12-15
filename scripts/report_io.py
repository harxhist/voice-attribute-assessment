"""Shared report I/O for the bench/eval/load scripts (LLD §15.2).

Reports are JSON files in `reports/` holding aggregates only — never audio,
clip paths or per-request records (METRICS §6, PRIVACY.md). Each file is
written atomically (temp file in the target directory + `os.replace`) so the
portal never reads a half-written report.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import tempfile
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

KINDS = ("bench", "eval", "load")
_QUANTILES = (("p50", 0.50), ("p95", 0.95), ("p99", 0.99))
_NAME_RE = re.compile(r"[a-z0-9][a-z0-9-]*")


def percentiles(xs: Iterable[float]) -> dict[str, float | int | None]:
    """Nearest-rank percentiles (LLD §15.1): ``sorted(xs)[ceil(q*n) - 1]``.

    Empty input returns ``{"n": 0, "p50": null, ...}`` per the `Percentiles`
    component in docs/contract/openapi.yaml.
    """
    values = sorted(xs)
    n = len(values)
    if n == 0:
        return {"n": 0, "p50": None, "p95": None, "p99": None, "max": None}
    out: dict[str, float | int | None] = {"n": n}
    for name, q in _QUANTILES:
        out[name] = values[max(0, math.ceil(q * n) - 1)]
    out["max"] = values[-1]
    return out


def utc_now_iso() -> str:
    """Current UTC time as ISO-8601 with a Z suffix (ReportEnvelope.created)."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def write_report(
    kind: str,
    payload: Mapping[str, Any],
    reports_dir: str | Path = "reports",
    *,
    name: str | None = None,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Envelope `payload` with kind/created/config and write it atomically.

    The file is ``reports/<name>-latest.json`` (``name`` defaults to ``kind``;
    the eval script passes ``eval-gemini`` for the gateway backend). `config`
    — script arguments and service settings, no audio paths — may be passed
    either as the keyword or as ``payload["config"]``. Returns the report dict
    that was written.
    """
    if kind not in KINDS:
        raise ValueError(f"unknown report kind: {kind!r} (expected one of {KINDS})")
    file_stem = name if name is not None else kind
    if not _NAME_RE.fullmatch(file_stem):
        raise ValueError(f"invalid report name: {file_stem!r}")

    body = dict(payload)
    body.pop("kind", None)
    body.pop("created", None)
    cfg = config if config is not None else body.pop("config", None)
    if cfg is None:
        cfg = {}
    if not isinstance(cfg, Mapping):
        raise TypeError("config must be a mapping")
    report: dict[str, Any] = {"kind": kind, "created": utc_now_iso(), "config": dict(cfg)}
    report.update(body)

    directory = Path(reports_dir)
    directory.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(directory), prefix=f".{file_stem}-", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
            fh.write("\n")
        os.replace(tmp, directory / f"{file_stem}-latest.json")
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise
    return report
