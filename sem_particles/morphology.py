"""Stage 3 - Morphological processing: opening, closing, hole filling, small-object removal."""

from __future__ import annotations

import cv2
import numpy as np

from .config import PipelineConfig


def structuring_element(size: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill background regions not connected to the image border."""
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood = padded.copy()
    ff_mask = np.zeros((padded.shape[0] + 2, padded.shape[1] + 2), np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)[1:-1, 1:-1]
    return cv2.bitwise_or(mask, holes)


def remove_small_objects(mask: np.ndarray, min_area: int) -> np.ndarray:
    if min_area <= 1:
        return mask
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(n, np.uint8)
    keep[1:] = (stats[1:, cv2.CC_STAT_AREA] >= min_area) * 255
    return keep[labels]


def clean(mask: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    se = structuring_element(cfg.morph_ksize)
    out = mask
    if cfg.morphology in ("open", "open_close"):
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, se)   # removes specks, smooths edges
    if cfg.morphology == "open_close":
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, se)  # closes small gaps / dark texture pits
    elif cfg.morphology not in ("none", "open"):
        raise ValueError(f"Unknown morphology option: {cfg.morphology}")
    if cfg.fill_holes:
        out = fill_holes(out)
    return remove_small_objects(out, cfg.min_area)
