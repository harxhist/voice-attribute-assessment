"""Download model weights into a local directory, at pinned revisions.

Usage:
    python -m scripts.download_models --dest /models

Both repos are pinned to the commit SHAs below so every build gets the same
weights (ADR-0010). The SHAs were resolved once with::

    from huggingface_hub import HfApi
    HfApi().model_info("audeering/wav2vec2-large-robust-6-ft-age-gender").sha
    HfApi().model_info("speechbrain/lang-id-voxlingua107-ecapa").sha

and are hard-coded so the download is reproducible without a prior API
call. Silero VAD ships inside its pip wheel and needs no download.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

# Resolved 2026-12-15 via HfApi().model_info(repo).sha (see module docstring).
AGE_GENDER_SHA = "a681b720dafd12b9dd7b6d13fb437c7b6b197fd3"
VOXLINGUA_SHA = "0253049ae131d6a4be1c4f0d8b0ff483a0f8c8e9"

# Only what the service loads: safetensors (not the duplicate
# pytorch_model.bin), no sample audio.
IGNORE_PATTERNS: list[str] = ["*.bin", "*.wav", "*.h5", "*.msgpack", "*.onnx", "*.ot"]


@dataclass(frozen=True)
class ModelSpec:
    repo_id: str
    revision: str
    folder: str
    main_weights: tuple[str, ...]


MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        repo_id="audeering/wav2vec2-large-robust-6-ft-age-gender",
        revision=AGE_GENDER_SHA,
        folder="age_gender",
        main_weights=("model.safetensors",),
    ),
    ModelSpec(
        repo_id="speechbrain/lang-id-voxlingua107-ecapa",
        revision=VOXLINGUA_SHA,
        folder="voxlingua107",
        main_weights=("embedding_model.ckpt", "classifier.ckpt", "label_encoder.txt"),
    ),
)


def _dir_size_mb(path: Path) -> float:
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total / (1024 * 1024)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _print_sha256(path: Path) -> None:
    if not path.is_file():
        print(f"  MISSING: {path.name}")
        return
    print(f"  sha256 {path.name}: {_sha256(path)}")


def _materialize_label_encoder(target: Path) -> None:
    """Copy label_encoder.txt to label_encoder.ckpt inside the model dir.

    SpeechBrain's Pretrainer collects the label encoder as `label_encoder.ckpt`
    but takes its source from the repo id baked into hyperparams.yaml
    (`pretrained_path: speechbrain/lang-id-voxlingua107-ecapa`): it would fetch
    from the hub at every load and symlink into the HF cache. Materialising
    the file keeps model loads fully offline (`HF_HUB_OFFLINE=1`, empty
    cache), verified against speechbrain 1.1.2.
    """
    source = target / "label_encoder.txt"
    destination = target / "label_encoder.ckpt"
    if source.is_file() and not destination.exists():
        shutil.copy2(source, destination)
        print("  materialised label_encoder.ckpt (offline SpeechBrain load)")


def download_all(dest: Path) -> None:
    from huggingface_hub import snapshot_download

    dest.mkdir(parents=True, exist_ok=True)
    for spec in MODELS:
        target = dest / spec.folder
        target.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {spec.repo_id}@{spec.revision[:12]} -> {target}")
        snapshot_download(
            repo_id=spec.repo_id,
            revision=spec.revision,
            local_dir=str(target),
            ignore_patterns=IGNORE_PATTERNS,
        )
        if spec.folder == "voxlingua107":
            _materialize_label_encoder(target)
        print(f"  size: {_dir_size_mb(target):.1f} MB")
        for name in spec.main_weights:
            _print_sha256(target / name)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download model weights.")
    parser.add_argument(
        "--dest", default="./models", help="Destination directory (default: ./models)"
    )
    args = parser.parse_args(argv)
    dest = Path(args.dest)
    try:
        download_all(dest)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    # Sanity check: every folder must exist and hold its main weight files.
    ok = True
    for spec in MODELS:
        target = dest / spec.folder
        size_mb = _dir_size_mb(target)
        if not target.exists() or size_mb <= 0:
            print(f"ERROR: {target} is missing or empty", file=sys.stderr)
            ok = False
            continue
        missing = [
            name for name in spec.main_weights if not (target / name).is_file()
        ]
        if missing:
            print(f"ERROR: {target} is missing {', '.join(missing)}", file=sys.stderr)
            ok = False
        else:
            print(f"OK: {target} ({size_mb:.1f} MB)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
