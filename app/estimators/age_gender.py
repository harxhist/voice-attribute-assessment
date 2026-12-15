"""Age and gender estimator using audeering wav2vec2-large-robust-6-ft-age-gender.

See docs/LLD.md §7.1 and docs/adr/0002-age-gender-audeering-wav2vec2.md.
The default runtime is an int8 ONNX Runtime session exported by
``scripts/export_onnx.py`` (ADR-0007 last mitigation, README < 500 ms);
PyTorch — optionally dynamically quantised — is the fallback.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from transformers import Wav2Vec2Config
from transformers.models.wav2vec2.modeling_wav2vec2 import (
    Wav2Vec2Model,
    Wav2Vec2PreTrainedModel,
)

from app.config import Settings
from app.types import AgeGenderRaw

log = logging.getLogger(__name__)

ONNX_FILENAME = "model.int8.onnx"


class ModelHead(nn.Module):
    """Classification/regression head from the audeering model card."""

    def __init__(self, config: Wav2Vec2Config, num_labels: int) -> None:
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.final_dropout)
        self.out_proj = nn.Linear(config.hidden_size, num_labels)

    def forward(self, features: torch.Tensor, **kwargs: object) -> torch.Tensor:
        x = self.dropout(features)
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        x = self.out_proj(x)
        return x


class AgeGenderModel(Wav2Vec2PreTrainedModel):
    """6-layer wav2vec2 model with regression age head and 3-way gender head.

    Verified label order against models/age_gender/config.json and real clips:
    index 0 = female, index 1 = male, index 2 = child; age scaled by 100.
    """

    def __init__(self, config: Wav2Vec2Config) -> None:
        super().__init__(config)
        self.config = config
        self.wav2vec2 = Wav2Vec2Model(config)
        self.age = ModelHead(config, 1)
        self.gender = ModelHead(config, 3)
        self.post_init()

    def forward(
        self, input_values: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        outputs = self.wav2vec2(input_values)
        hidden_states = torch.mean(outputs[0], dim=1)
        logits_age = self.age(hidden_states)
        logits_gender = torch.softmax(self.gender(hidden_states), dim=1)
        return hidden_states, logits_age, logits_gender


def _ensure_quantized_engine() -> None:
    if torch.backends.quantized.engine != "none":
        return
    supported = torch.backends.quantized.supported_engines
    for candidate in ("fbgemm", "qnnpack"):
        if candidate in supported:
            torch.backends.quantized.engine = candidate
            return


def _normalise(speech: np.ndarray) -> np.ndarray:
    """Per-clip zero-mean/unit-variance, as in the audeering model card."""
    x = np.asarray(speech, dtype=np.float32).reshape(-1)
    mean = float(np.mean(x))
    var = float(np.var(x))
    x_norm = ((x - mean) / np.sqrt(var + 1e-7)).astype(np.float32, copy=False)
    return np.ascontiguousarray(x_norm)


def _create_onnx_session(weights_dir: Path, threads: int) -> Any:
    """Create the int8 ONNX Runtime session (CPUExecutionProvider only).

    Imported lazily so environments without onnxruntime keep the torch path.
    """
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = max(1, threads)
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(weights_dir / ONNX_FILENAME), options, providers=["CPUExecutionProvider"]
    )


class AgeGenderEstimator:
    """Estimator returning AgeGenderRaw from a 16 kHz mono speech array."""

    name: str = "age_gender"

    def __init__(self) -> None:
        self._model: nn.Module | None = None
        self._session: Any = None
        self._runtime: str = "torch"

    def load(self, model_dir: Path, settings: Settings) -> None:
        weights_dir = model_dir / "age_gender"
        self._threads = max(1, int(settings.torch_threads))
        if settings.age_gender_runtime == "onnx" and (weights_dir / ONNX_FILENAME).is_file():
            try:
                self._session = _create_onnx_session(weights_dir, self._threads)
                self._runtime = "onnx"
            except Exception as exc:  # corrupted file or missing onnxruntime
                self._session = None
                self._runtime = "torch"
                log.warning(
                    "estimator.onnx_unavailable",
                    extra={"estimator": self.name, "error": type(exc).__name__},
                )
        if self._runtime != "onnx":
            model = AgeGenderModel.from_pretrained(str(weights_dir), local_files_only=True)
            model.eval()
            if settings.quantize_int8:
                _ensure_quantized_engine()
                model = torch.ao.quantization.quantize_dynamic(
                    model, {nn.Linear}, dtype=torch.qint8
                )
            self._model = model
        log.info(
            "estimator.loaded",
            extra={
                "estimator": self.name,
                "int8": settings.quantize_int8 or self._runtime == "onnx",
                "runtime": self._runtime,
            },
        )

    def warmup(self) -> None:
        rng = np.random.default_rng(0)
        noise = rng.standard_normal(16000).astype(np.float32) * 0.1
        self.estimate(noise, 16000)

    def estimate(self, speech: np.ndarray, sr: int) -> AgeGenderRaw:
        if self._runtime == "onnx" and self._session is not None:
            return self._estimate_onnx(speech)
        return self._estimate_torch(speech)

    def _estimate_onnx(self, speech: np.ndarray) -> AgeGenderRaw:
        x_norm = _normalise(speech)
        age_out, gender_out = self._session.run(
            None, {"input_values": x_norm[None, :]}
        )
        age_val = float(np.asarray(age_out).reshape(-1)[0])
        gender_probs = np.asarray(gender_out, dtype=np.float32).reshape(-1)
        age_years = float(np.clip(100.0 * age_val, 0.0, 100.0))

        return AgeGenderRaw(
            p_female=float(gender_probs[0]),
            p_male=float(gender_probs[1]),
            p_child=float(gender_probs[2]),
            age_years=age_years,
        )

    def _estimate_torch(self, speech: np.ndarray) -> AgeGenderRaw:
        if self._model is None:
            raise RuntimeError("AgeGenderEstimator is not loaded")

        tensor = torch.from_numpy(_normalise(speech))[None, :]

        # torch thread limits are per-thread under OpenMP (macOS/Linux): set them in the worker
        # thread that runs inference, or each estimator spawns one thread per core and they contend.
        torch.set_num_threads(getattr(self, "_threads", 1))
        with torch.inference_mode():
            _, logits_age, logits_gender = self._model(tensor)

        age_val = float(logits_age[0, 0].item())
        gender_probs = logits_gender[0].detach().cpu().numpy()
        age_years = float(np.clip(100.0 * age_val, 0.0, 100.0))

        return AgeGenderRaw(
            p_female=float(gender_probs[0]),
            p_male=float(gender_probs[1]),
            p_child=float(gender_probs[2]),
            age_years=age_years,
        )
