"""Stage 1 - Image processing: grayscale conversion and median filtering.

Grayscale   Y = 0.299 R + 0.587 G + 0.114 B  (OpenCV's luminance weights)
Median      each pixel is replaced by the median of its k x k neighbourhood,
            which removes isolated noisy pixels while keeping particle edges sharp.
"""

from __future__ import annotations

import cv2
import numpy as np

from .config import PipelineConfig


def to_grayscale(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def denoise(gray: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    if cfg.filter == "none":
        return gray.copy()
    if cfg.filter == "median":
        return cv2.medianBlur(gray, cfg.filter_ksize | 1)  # kernel size must be odd
    raise ValueError(f"Unknown filter: {cfg.filter} (use 'none' or 'median')")


def preprocess(img: np.ndarray, cfg: PipelineConfig) -> tuple[np.ndarray, np.ndarray]:
    """Return (grayscale, filtered) images."""
    gray = to_grayscale(img)
    return gray, denoise(gray, cfg)
