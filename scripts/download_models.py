"""Download model weights into a local directory.

Usage:
    python -m scripts.download_models --dest ./models
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


# Only what the service loads: safetensors (not the duplicate pytorch_model.bin), no sample audio.
IGNORE_PATTERNS: list[str] = ["*.bin", "*.wav", "*.h5", "*.msgpack", "*.onnx", "*.ot"]

MODELS: dict[str, str] = {
    "audeering/wav2vec2-large-robust-6-ft-age-gender": "age_gender",
    "speechbrain/lang-id-voxlingua107-ecapa": "voxlingua107",
}


def _dir_size_mb(path: Path) -> float:
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total / (1024 * 1024)


def download_all(dest: Path) -> None:
    from huggingface_hub import snapshot_download

    dest.mkdir(parents=True, exist_ok=True)
    for repo_id, folder_name in MODELS.items():
        target = dest / folder_name
        target.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {repo_id} -> {target}")
        snapshot_download(repo_id=repo_id, local_dir=str(target), ignore_patterns=IGNORE_PATTERNS)
        size_mb = _dir_size_mb(target)
        print(f"  size: {size_mb:.1f} MB")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download model weights.")
    parser.add_argument("--dest", default="./models", help="Destination directory (default: ./models)")
    args = parser.parse_args(argv)
    dest = Path(args.dest)
    try:
        download_all(dest)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    # Basic sanity check: both folders should exist and be non-empty.
    ok = True
    for folder_name in MODELS.values():
        target = dest / folder_name
        size_mb = _dir_size_mb(target)
        if not target.exists() or size_mb <= 0:
            print(f"ERROR: {target} is missing or empty", file=sys.stderr)
            ok = False
        else:
            print(f"OK: {target} ({size_mb:.1f} MB)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
