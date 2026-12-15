"""Export the age/gender model to an int8 ONNX Runtime graph.

Usage:
    python -m scripts.export_onnx --model-dir ./models

Loads models/age_gender with ``AgeGenderModel``, exports a fp32 ONNX graph
(opset 17, dynamic sample axis), quantises it with dynamic QInt8 weights and
deletes the fp32 file, keeping only ``models/age_gender/model.int8.onnx`` —
the graph ``AgeGenderEstimator`` loads when ``AGE_GENDER_RUNTIME=onnx`` (the
default; ADR-0007's last latency mitigation, README < 500 ms target).

Parity is checked against the PyTorch fp32 model on a fixed seeded voice-like
input (``scripts.smoke._synth_voice``: deterministic, and its gender posterior
is decisive, so the argmax comparison is robust to int8 noise). Exits 1 when
|age diff| >= 0.1 (10 years) or the gender argmax differs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

# Parity thresholds on the fixed seeded input (age is scaled by 100).
_AGE_MAX_DIFF = 0.1
_INPUT_F0_HZ = 140.0


class _AgeGenderWrap(torch.nn.Module):
    """Export wrapper: forward(input_values) -> (age, gender)."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.m = model

    def forward(self, input_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, age, gender = self.m(input_values)
        return age, gender


def _mb(path: Path) -> float:
    return path.stat().st_size / (1024.0 * 1024.0)


def _check_parity(model: torch.nn.Module, int8_path: Path) -> bool:
    """Compare the int8 ONNX graph with the fp32 PyTorch model on seeded input."""
    import onnxruntime as ort

    from app.estimators.age_gender import _normalise
    from scripts.smoke import _synth_voice

    x = np.asarray(_synth_voice(sr=16000, f0=_INPUT_F0_HZ), dtype=np.float32)
    x_norm = _normalise(x)

    with torch.inference_mode():
        _, age_t, gender_t = model(torch.from_numpy(x_norm)[None, :])
    age_torch = float(age_t[0, 0].item())
    probs_torch = gender_t[0].detach().cpu().numpy().astype(np.float64)

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(int8_path), options, providers=["CPUExecutionProvider"]
    )
    age_out, gender_out = session.run(None, {"input_values": x_norm[None, :]})
    age_onnx = float(np.asarray(age_out).reshape(-1)[0])
    probs_onnx = np.asarray(gender_out, dtype=np.float64).reshape(-1)

    age_diff = abs(age_torch - age_onnx)
    argmax_torch = int(probs_torch.argmax())
    argmax_onnx = int(probs_onnx.argmax())
    ok = age_diff < _AGE_MAX_DIFF and argmax_torch == argmax_onnx

    print("Parity on the fixed seeded voice-like input:")
    print(
        f"  age_years: torch={100.0 * age_torch:.2f} onnx={100.0 * age_onnx:.2f} "
        f"|diff|={100.0 * age_diff:.2f} (threshold {_AGE_MAX_DIFF * 100.0:.0f})"
    )
    print(f"  gender torch: probs={np.round(probs_torch, 4).tolist()} argmax={argmax_torch}")
    print(f"  gender onnx:  probs={np.round(probs_onnx, 4).tolist()} argmax={argmax_onnx}")
    print(f"  parity: {'OK' if ok else 'FAILED'}")
    return ok


def export(model_dir: Path) -> int:
    from app.estimators.age_gender import AgeGenderModel

    weights_dir = model_dir / "age_gender"
    if not (weights_dir / "model.safetensors").is_file():
        print(f"ERROR: {weights_dir / 'model.safetensors'} not found", file=sys.stderr)
        return 1

    fp32_path = weights_dir / "model.onnx"
    int8_path = weights_dir / "model.int8.onnx"

    model = AgeGenderModel.from_pretrained(str(weights_dir), local_files_only=True)
    model.eval()

    print(f"Exporting {weights_dir} -> {fp32_path.name} (opset 17, dynamic sample axis)")
    torch.onnx.export(
        _AgeGenderWrap(model),
        (torch.randn(1, 80000),),
        str(fp32_path),
        input_names=["input_values"],
        output_names=["age", "gender"],
        dynamic_axes={"input_values": {1: "samples"}},
        opset_version=17,
        dynamo=False,
    )

    from onnxruntime.quantization import QuantType, quantize_dynamic

    print(f"Quantising -> {int8_path.name} (dynamic QInt8 weights)")
    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8)

    print(f"Sizes: {fp32_path.name}={_mb(fp32_path):.1f} MB {int8_path.name}={_mb(int8_path):.1f} MB")
    ok = _check_parity(model, int8_path)

    fp32_path.unlink()  # keep only the int8 graph
    print(f"Deleted {fp32_path.name}; kept {int8_path.name} ({_mb(int8_path):.1f} MB)")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export the age/gender model to int8 ONNX.")
    parser.add_argument(
        "--model-dir", default="./models", help="Directory holding age_gender/ (default: ./models)"
    )
    args = parser.parse_args(argv)
    return export(Path(args.model_dir))


if __name__ == "__main__":
    raise SystemExit(main())
