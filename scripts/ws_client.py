"""Streaming CLI client for WS /ws/analyze.

Usage:
    python -m scripts.ws_client samples/sample.wav [--url ws://127.0.0.1:8000/ws/analyze] [--fast]

Stands in for the deferred UI live mode (PLAN §2, LLD §13): decodes the
file in memory with PyAV (no temp files, PRIVACY §3), sends `start`
(16 kHz, pcm_s16le) and 100 ms PCM16 LE frames at real-time pace (skip
the pacing with --fast), then `stop`, printing each `partial` and the
`final`. Socket library: the `websockets` package's sync client — it is
already installed (uvicorn[standard]); httpx-ws is not installed.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from pathlib import Path
from time import monotonic, sleep
from typing import Any

import numpy as np
from websockets.exceptions import ConnectionClosed, WebSocketException
from websockets.sync.client import connect

from app.audio import decode
from app.types import DecodeError

DEFAULT_URL = "ws://127.0.0.1:8000/ws/analyze"
TARGET_SR = 16_000
FRAME_MS = 100
#: Matches WS_MAX_SESSION_S; longer files are refused by the server anyway.
MAX_SECONDS = 120.0
RECV_TIMEOUT_S = 30.0


def load_pcm16(path: Path) -> np.ndarray:
    """Decode any PyAV-supported file to mono 16 kHz int16 samples in memory."""
    wave = decode(path.read_bytes(), target_sr=TARGET_SR, max_seconds=MAX_SECONDS)
    return (np.clip(wave.samples, -1.0, 1.0) * 32767.0).astype("<i2")


def _describe(payload: dict[str, Any]) -> str:
    """One line per result frame: seq, audio_ms, quality, labels, confidences."""
    result = payload.get("result") or {}
    attrs = " ".join(
        f"{name}={result.get(name, {}).get('prediction')}"
        f"({result.get(name, {}).get('confidence')})"
        for name in ("gender", "age_bracket", "language")
    )
    return (
        f"seq={payload.get('seq')} audio_ms={payload.get('audio_ms')} "
        f"quality={result.get('audio_quality')} {attrs}"
    )


def stream_file(path: Path, url: str, *, fast: bool) -> int:
    """Stream one file over one WS session; returns a process exit code."""
    pcm = load_pcm16(path)
    data = pcm.tobytes()
    frame_bytes = TARGET_SR * FRAME_MS // 1000 * 2
    state: dict[str, Any] = {"final": None}

    with connect(url, open_timeout=10) as ws:

        def reader() -> None:
            """Print server messages as they arrive; sets state on close."""
            while True:
                try:
                    message = ws.recv()
                except ConnectionClosed:
                    return
                if isinstance(message, bytes):
                    continue
                payload = json.loads(message)
                kind = payload.get("type")
                if kind == "partial":
                    print(f"partial  {_describe(payload)}", flush=True)
                elif kind == "final":
                    state["final"] = payload
                    print(f"final    {_describe(payload)}", flush=True)
                elif kind == "ready":
                    print(
                        f"ready     session={payload.get('session_id')} "
                        f"hop_ms={payload.get('hop_ms')} "
                        f"max_session_s={payload.get('max_session_s')}",
                        flush=True,
                    )
                elif kind == "error":
                    state["error"] = payload
                    print(
                        f"error     code={payload.get('code')} "
                        f"close_code={payload.get('close_code')} "
                        f"{payload.get('message')}",
                        file=sys.stderr,
                        flush=True,
                    )

        thread = threading.Thread(target=reader, daemon=True)
        thread.start()

        ws.send(json.dumps({"type": "start", "sample_rate": TARGET_SR,
                            "encoding": "pcm_s16le", "channels": 1}))
        pace = 0.0 if fast else FRAME_MS / 1000.0
        next_send = monotonic()
        try:
            for offset in range(0, len(data), frame_bytes):
                ws.send(data[offset : offset + frame_bytes])
                if pace:
                    next_send += pace
                    delay = next_send - monotonic()
                    if delay > 0:
                        sleep(delay)
            ws.send(json.dumps({"type": "stop"}))
        except ConnectionClosed:
            pass  # the server closed early; the reader prints the reason

        thread.join(RECV_TIMEOUT_S)
        if thread.is_alive():
            print(f"timeout: no final within {RECV_TIMEOUT_S:g} s", file=sys.stderr)
            ws.close()
            return 2

    if state.get("error") is not None:
        return 1
    if state.get("final") is not None:
        return 0
    print("closed without a final result", file=sys.stderr)
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stream a local audio file through WS /ws/analyze."
    )
    parser.add_argument("file", type=Path, help="audio file to stream (any PyAV format)")
    parser.add_argument("--url", default=DEFAULT_URL, help="WebSocket endpoint")
    parser.add_argument(
        "--fast", action="store_true", help="send frames without real-time pacing"
    )
    args = parser.parse_args(argv)
    try:
        return stream_file(args.file, args.url, fast=args.fast)
    except DecodeError as exc:
        print(f"cannot decode {args.file.name}: {exc.code}", file=sys.stderr)
        return 2
    except (OSError, WebSocketException) as exc:
        print(f"cannot reach {args.url}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
