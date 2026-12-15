"""Language estimator using SpeechBrain VoxLingua107 ECAPA-TDNN.

See docs/LLD.md §7.2 and docs/adr/0003-language-id-voxlingua107-ecapa.md.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from app.config import Settings
from app.types import LanguageRaw

log = logging.getLogger(__name__)


class LanguageEstimator:
    """Estimator returning LanguageRaw (107 ISO codes and log-posteriors)."""

    name: str = "language"

    def __init__(self) -> None:
        self._clf: Any = None
        self._codes: tuple[str, ...] = ()

    def load(self, model_dir: Path, settings: Settings) -> None:
        from speechbrain.inference.classifiers import EncoderClassifier

        weights_dir = str(model_dir / "voxlingua107")
        clf = EncoderClassifier.from_hparams(
            source=weights_dir,
            savedir=weights_dir,
            run_opts={"device": "cpu"},
        )
        clf.eval()
        label_encoder = clf.hparams.label_encoder
        codes = tuple(
            str(label_encoder.ind2lab[i]).split(":")[0].strip()
            for i in range(len(label_encoder))
        )
        self._threads = max(1, int(settings.torch_threads))
        self._clf = clf
        self._codes = codes
        log.info("estimator.loaded", extra={"estimator": self.name, "classes": len(codes)})

    def warmup(self) -> None:
        rng = np.random.default_rng(0)
        noise = rng.standard_normal(16000).astype(np.float32) * 0.1
        self.estimate(noise, 16000)

    def estimate(self, speech: np.ndarray, sr: int) -> LanguageRaw:
        if self._clf is None:
            raise RuntimeError("LanguageEstimator is not loaded")

        x = np.ascontiguousarray(speech, dtype=np.float32).reshape(-1)
        tensor = torch.from_numpy(x)[None, :]

        # torch thread limits are per-thread under OpenMP (macOS/Linux): set them in the worker
        # thread that runs inference, or each estimator spawns one thread per core and they contend.
        torch.set_num_threads(getattr(self, "_threads", 1))
        with torch.inference_mode():
            out_prob, _, _, _ = self._clf.classify_batch(tensor)

        log_probs = out_prob[0].detach().cpu().numpy().astype(np.float64)
        return LanguageRaw(codes=self._codes, log_probs=log_probs)
