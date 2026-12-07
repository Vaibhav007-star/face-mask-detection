"""Download Kaggle `andrewmvd/face-mask-detection` via kagglehub."""

from __future__ import annotations

import shutil
from pathlib import Path

import kagglehub

KAGGLE_SLUG = "andrewmvd/face-mask-detection"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "masks"


def fetch_masks(force: bool = False) -> Path:
    if RAW_DIR.exists() and (RAW_DIR / "images").exists() and not force:
        print(f"Dataset already present at {RAW_DIR}")
        return RAW_DIR

    cached_path = Path(kagglehub.dataset_download(KAGGLE_SLUG))
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for sub in ("images", "annotations"):
        src = cached_path / sub
        dst = RAW_DIR / sub
        if src.exists():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
    print(f"Dataset ready at {RAW_DIR}")
    return RAW_DIR


if __name__ == "__main__":
    fetch_masks()
