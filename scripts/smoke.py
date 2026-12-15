"""Offline smoke test: load every model, then exercise the full HTTP path.

Usage:
    python -m scripts.smoke [--load-only]

`--load-only` loads the Predictor from MODEL_DIR and exits 1 when it is not
ready (used in the Docker build, LLD §13). The default mode additionally
drives the app in-process: it waits for `/readyz`, POSTs a generated 4 s
voice-like WAV to `/analyze` and validates the response (and `/stats`)
against docs/contract/openapi.yaml — skipped with a printed note when the
contract file is not shipped in the image.
"""

from __future__ import annotations

import argparse
import io
import math
import wave
from pathlib import Path
from time import monotonic, sleep
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:  # numpy is imported lazily inside the synth helpers
    import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CONTRACT_CANDIDATES = (
    _REPO_ROOT / "docs" / "contract" / "openapi.yaml",
    Path("docs") / "contract" / "openapi.yaml",
)
_READY_TIMEOUT_S = 120.0
_SECONDS = 4.0


def _synth_voice(sr: int = 16000, f0: float = 140.0) -> "np.ndarray":
    """A 4 s voice-like clip: glottal pulses through slowly-moving formants.

    Silero VAD accepts it as speech (about 3.4 s voiced, quality `degraded`),
    so the smoke test exercises decode, the quality gate and both estimators
    while shipping no real audio (PRIVACY).
    """
    import numpy as np
    from scipy.signal import lfilter

    n = int(_SECONDS * sr)
    t = np.arange(n, dtype=np.float64) / sr
    # Vibrato plus jitter in the glottal pulse train.
    vib = f0 * (1.0 + 0.03 * np.sin(2 * np.pi * 5.5 * t))
    phase = 2 * np.pi * np.cumsum(vib) / sr
    pulses = lfilter([1.0], [1.0, -0.97], (np.sin(phase) > 0.98).astype(np.float64))

    # Formants drift like a moving mouth; each is a time-varying resonator.
    out = np.zeros(n)
    formants = (
        (500.0 + 150.0 * np.sin(2 * np.pi * 1.1 * t), 90.0, 1.0),
        (1500.0 + 400.0 * np.sin(2 * np.pi * 0.7 * t + 0.5), 120.0, 0.6),
        (2600.0 + 300.0 * np.sin(2 * np.pi * 0.5 * t + 1.0), 180.0, 0.3),
    )
    chunk = 1600  # formants move slowly: one centre frequency per chunk
    for centers, bandwidth, gain in formants:
        for start in range(0, n, chunk):
            end = min(n, start + chunk)
            fc = float(centers[start:end].mean())
            radius = math.exp(-math.pi * bandwidth / sr)
            theta = 2 * math.pi * fc / sr
            denominator = [1.0, -2 * radius * math.cos(theta), radius * radius]
            out[start:end] += gain * lfilter(
                [1.0], denominator, pulses[start:end]
            )

    # Syllable envelope plus a little breath noise.
    env = 0.3 + 0.7 * np.clip(np.sin(2 * np.pi * 2.5 * t - math.pi / 2), 0.0, 1.0) ** 0.5
    rng = np.random.default_rng(0)
    out = out * env + rng.standard_normal(n) * 0.008
    out = out / (np.max(np.abs(out)) + 1e-9) * 0.7
    return out.astype(np.float32)


def _wav_bytes(samples: "np.ndarray", sr: int = 16000) -> bytes:
    """Encode mono float samples as a PCM16 WAV, entirely in memory."""
    import numpy as np

    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sr)
        wav.writeframes(pcm)
    return buf.getvalue()


def _contract_validator() -> Callable[[str, Any], None] | None:
    """validate(component, instance) against openapi.yaml, or None."""
    path = next((p for p in _CONTRACT_CANDIDATES if p.is_file()), None)
    if path is None:
        return None
    try:
        import yaml
        from jsonschema import Draft202012Validator
        from referencing import Registry, Resource
        from referencing.jsonschema import DRAFT202012
    except ImportError:  # pragma: no cover - deps are pinned
        return None

    with path.open("r", encoding="utf-8") as fh:
        document = yaml.safe_load(fh)
    uri = "urn:vai:contract"
    resource = Resource.from_contents(document, default_specification=DRAFT202012)
    registry = Registry().with_resource(uri, resource)

    def validate(component: str, instance: Any) -> None:
        validator = Draft202012Validator(
            {"$ref": f"{uri}{component}"}, registry=registry
        )
        validator.validate(instance)

    return validate


def _load_only() -> int:
    from app.config import get_settings
    from app.inference import Predictor

    settings = get_settings()
    print(f"MODEL_DIR={settings.model_dir}")
    predictor = Predictor(settings)
    try:
        predictor.load()
        if not predictor.ready:
            print("FAIL: predictor is not ready after load()")
            return 1
        print(f"OK: models loaded: {dict(predictor.load_ms)}")
        return 0
    finally:
        predictor.close()


def _wait_until_ready(client: Any) -> bool:
    deadline = monotonic() + _READY_TIMEOUT_S
    while monotonic() < deadline:
        if client.get("/readyz").status_code == 200:
            return True
        sleep(0.5)
    return False


def _http_check() -> int:
    from fastapi.testclient import TestClient

    from app.config import get_settings
    from app.main import create_app

    settings = get_settings()
    print(f"MODEL_DIR={settings.model_dir}")
    clip = _wav_bytes(_synth_voice(sr=settings.target_sr))
    validate = _contract_validator()
    if validate is None:
        print("NOTE: docs/contract/openapi.yaml not found; skipping schema validation")

    with TestClient(create_app()) as client:
        if not _wait_until_ready(client):
            print(f"FAIL: service did not become ready within {_READY_TIMEOUT_S:.0f} s")
            return 1
        print("OK: /readyz is 200")

        res = client.post(
            "/analyze", files={"audio": ("smoke.wav", clip, "audio/wav")}
        )
        if res.status_code != 200:
            print(f"FAIL: /analyze returned {res.status_code}: {res.text[:200]}")
            return 1
        body = res.json()
        print(
            f"OK: /analyze -> audio_quality={body['audio_quality']}, "
            f"processing_ms={body['processing_ms']}, "
            f"server-timing={res.headers.get('server-timing', '')}"
        )
        if validate is not None:
            validate("#/components/schemas/AnalyzeResponse", body)
            print("OK: /analyze body validates against AnalyzeResponse")

        stats = client.get("/stats")
        if stats.status_code != 200:
            print(f"NOTE: /stats returned {stats.status_code}; skipped")
        else:
            if validate is not None:
                validate("#/components/schemas/Stats", stats.json())
                print("OK: /stats validates against Stats")
            print(
                f"OK: /stats window={stats.json().get('window')} "
                f"latency={stats.json().get('latency_ms', {}).get('total')}"
            )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline smoke test.")
    parser.add_argument(
        "--load-only",
        action="store_true",
        help="Only load the models from MODEL_DIR (used in the Docker build)",
    )
    args = parser.parse_args(argv)
    return _load_only() if args.load_only else _http_check()


if __name__ == "__main__":
    raise SystemExit(main())
