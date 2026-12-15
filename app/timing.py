"""Stage timing helpers.

See docs/LLD.md §14.
"""

from __future__ import annotations

from contextlib import contextmanager
from time import perf_counter
from typing import Iterator


class StageTimer:
    """Records integer millisecond timings per named stage.

    Usage:
        timer = StageTimer()
        with timer("decode"):
            ...
        timer.as_dict()      # {"decode": 14, ...}
        timer.server_timing()  # "decode;dur=14, ..."
    """

    def __init__(self) -> None:
        self._stages: dict[str, int] = {}

    @contextmanager
    def timer(self, name: str) -> Iterator[None]:
        start = perf_counter()
        try:
            yield
        finally:
            elapsed_ms = int((perf_counter() - start) * 1000)
            self._stages[name] = elapsed_ms

    # Allow `with timer("decode"):` as written in LLD §9.1.
    __call__ = timer

    def record(self, name: str, ms: int) -> None:
        self._stages[name] = int(ms)

    def as_dict(self) -> dict[str, int]:
        return dict(self._stages)

    def server_timing(self) -> str:
        # Format: "decode;dur=14, quality;dur=12"
        parts: list[str] = []
        for name, ms in self._stages.items():
            parts.append(f"{name};dur={int(ms)}")
        return ", ".join(parts)
