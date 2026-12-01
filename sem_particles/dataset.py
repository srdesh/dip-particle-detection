"""Dataset discovery and loading for the DeCost & Holm synthetic SEM powder dataset.

Expected layout (as distributed with the Data in Brief article):

    dataset/
      a-lognormal-loc0.1-shape0.5/
        particles/particles1.json ... particles256.json   (3D ground truth)
        renders/particles1.png   ... particles256.png    (512x512 SEM-like renders)
      b-lognormal-loc0.1-shape0.6/
      ... (8 size-distribution classes, 256 images each = 2048 images)
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

CLASS_PATTERN = re.compile(r"^(?P<label>[a-z])-(?P<dist>[a-z_]+)-loc(?P<loc>[\d.]+)-shape(?P<shape>[\d.]+)$")


def default_dataset_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "dataset"


def discover(dataset_dir: str | Path | None = None) -> pd.DataFrame:
    """Return one row per image with its class metadata and file paths."""
    root = Path(dataset_dir) if dataset_dir else default_dataset_dir()
    rows = []
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        m = CLASS_PATTERN.match(class_dir.name)
        if not m:
            continue
        for png in (class_dir / "renders").glob("*.png"):
            js = class_dir / "particles" / (png.stem + ".json")
            num = int(re.sub(r"\D", "", png.stem) or 0)
            rows.append({
                "class": class_dir.name,
                "class_label": m["label"],
                "distribution": m["dist"],
                "dist_loc": float(m["loc"]),
                "dist_shape": float(m["shape"]),
                "image_id": f"{m['label']}{num:03d}",
                "image_num": num,
                "image_path": str(png),
                "json_path": str(js) if js.exists() else None,
            })
    if not rows:
        raise FileNotFoundError(f"No dataset images found under {root}")
    return pd.DataFrame(rows).sort_values(["class", "image_num"]).reset_index(drop=True)


def sample(index: pd.DataFrame, per_class: int, seed: int = 0) -> pd.DataFrame:
    """Stratified random sample: `per_class` images from each distribution class."""
    n = min(per_class, int(index.groupby("class").size().min()))
    return (index.groupby("class").sample(n=n, random_state=seed)
                 .sort_values(["class", "image_num"]).reset_index(drop=True))


def load_image(path: str | Path) -> np.ndarray:
    """Load a render as 3-channel BGR uint8 (the PNGs carry an unused alpha channel)."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Could not read image {path}")
    return img


def load_particles(path: str | Path) -> dict:
    with open(path) as f:
        return json.load(f)
