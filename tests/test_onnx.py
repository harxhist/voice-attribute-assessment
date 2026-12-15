"""ONNX Runtime age/gender path: runtime selection and fp32 parity.

Unit tests inject fakes (no weights); the ``models``-marked test compares the
int8 ONNX session with the PyTorch fp32 path on real sample clips.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest
import torch

from app.config import Settings
from app.estimators import age_gender as age_gender_mod
from app.estimators.age_gender import AgeGenderEstimator
from app.types import AgeGenderRaw

_CLIPS = ("samples/en_gb_male.wav", "samples/sample.wav")


class _FakeSession:
    """Stands in for an ort.InferenceSession in weight-free unit tests."""

    def run(self, output_names: object, feeds: dict) -> list[np.ndarray]:
        return [np.array([[0.42]], dtype=np.float32), np.array([[0.1, 0.8, 0.1]], dtype=np.float32)]


class _StubModel(torch.nn.Module):
    """Stands in for the loaded PyTorch model in weight-free unit tests."""

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        age = x.new_zeros((1, 1))
        gender = torch.softmax(x.new_zeros((1, 3)), dim=1)
        return x, age, gender


def _loaded_runtime(caplog: pytest.LogCaptureFixture) -> str:
    for record in caplog.records:
        if record.message == "estimator.loaded":
            return str(getattr(record, "runtime", ""))
    return ""


def test_falls_back_to_torch_when_onnx_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """AGE_GENDER_RUNTIME=onnx but no model.int8.onnx -> the PyTorch path loads."""
    stub = _StubModel()
    monkeypatch.setattr(
        age_gender_mod.AgeGenderModel,
        "from_pretrained",
        lambda path, local_files_only=True: stub,
    )
    est = AgeGenderEstimator()
    with caplog.at_level(logging.INFO):
        est.load(tmp_path, Settings(age_gender_runtime="onnx"))

    assert est._runtime == "torch"
    assert est._session is None
    assert est._model is stub
    assert _loaded_runtime(caplog) == "torch"


def test_uses_onnx_session_when_int8_file_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """With the int8 file present, load() uses the session and skips torch weights."""
    weights_dir = tmp_path / "age_gender"
    weights_dir.mkdir()
    (weights_dir / "model.int8.onnx").write_bytes(b"fake-onnx")

    def _fail_from_pretrained(path: str, local_files_only: bool = True) -> None:
        raise AssertionError("torch weights must not load in onnx mode")

    monkeypatch.setattr(age_gender_mod.AgeGenderModel, "from_pretrained", _fail_from_pretrained)
    monkeypatch.setattr(age_gender_mod, "_create_onnx_session", lambda weights_dir, threads: _FakeSession())

    est = AgeGenderEstimator()
    with caplog.at_level(logging.INFO):
        est.load(tmp_path, Settings(age_gender_runtime="onnx"))

    assert est._runtime == "onnx"
    assert isinstance(est._session, _FakeSession)
    assert _loaded_runtime(caplog) == "onnx"

    raw = est.estimate(np.zeros(16000, dtype=np.float32), 16000)
    assert isinstance(raw, AgeGenderRaw)
    assert raw.p_female == pytest.approx(0.1)
    assert raw.p_male == pytest.approx(0.8)
    assert raw.p_child == pytest.approx(0.1)
    assert raw.age_years == pytest.approx(42.0)


def _load_clip(path: str) -> np.ndarray:
    """Decode a sample clip exactly like the service pipeline does."""
    from app.audio import decode, preprocess

    wave = decode(Path(path).read_bytes(), target_sr=16000, max_seconds=60.0)
    return preprocess(wave)


@pytest.mark.models
def test_onnx_matches_torch_fp32_on_sample_clips() -> None:
    """int8 ONNX vs torch fp32 on real clips: same gender argmax, age within 8 years."""
    settings = Settings()
    weights_dir = settings.model_dir / "age_gender"
    if not (weights_dir / "model.safetensors").is_file():
        pytest.skip("age/gender weights not present in MODEL_DIR")
    if not (weights_dir / "model.int8.onnx").is_file():
        pytest.skip("model.int8.onnx not present (run scripts/export_onnx first)")

    onnx_est = AgeGenderEstimator()
    onnx_est.load(settings.model_dir, Settings(age_gender_runtime="onnx"))
    torch_est = AgeGenderEstimator()
    torch_est.load(
        settings.model_dir, Settings(age_gender_runtime="torch", quantize_int8=False)
    )
    assert onnx_est._runtime == "onnx" and torch_est._runtime == "torch"

    labels = ("female", "male", "child")
    for clip in _CLIPS:
        speech = _load_clip(clip)
        a = onnx_est.estimate(speech, 16000)
        b = torch_est.estimate(speech, 16000)
        a_argmax = int(np.argmax([a.p_female, a.p_male, a.p_child]))
        b_argmax = int(np.argmax([b.p_female, b.p_male, b.p_child]))
        assert labels[a_argmax] == labels[b_argmax]
        assert abs(a.age_years - b.age_years) <= 8.0
