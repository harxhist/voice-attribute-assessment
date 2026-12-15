"""Base protocol for attribute estimators.

See docs/LLD.md §7.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from app.config import Settings


@runtime_checkable
class Estimator(Protocol):
    name: str

    def load(self, model_dir: Path, settings: Settings) -> None: ...

    def warmup(self) -> None: ...

    def estimate(self, speech: np.ndarray, sr: int) -> object: ...
