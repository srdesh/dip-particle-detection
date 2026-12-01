"""Stage 2 - Segmentation: thresholding into a particle / background binary mask.

Particles are bright on a dark background, so foreground = intensity above threshold.
Two methods are used:

Otsu (global)
    One threshold T for the whole image, chosen automatically from the histogram so
    that it maximises the between-class variance of background and particles:
        sigma_B^2(T) = w0(T) * w1(T) * (mu0(T) - mu1(T))^2
    where w0, w1 are the fractions of pixels below / above T and mu0, mu1 their means.

Adaptive (local)
    A separate threshold for every pixel, computed from its neighbourhood:
        T(x, y) = Gaussian-weighted mean of the block x block window around (x, y) - C
    With C < 0 a pixel must be brighter than its local mean by |C| to count as particle.
"""

from __future__ import annotations

import cv2
import numpy as np

from .config import PipelineConfig


def otsu(gray: np.ndarray) -> tuple[np.ndarray, float]:
    t, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask, float(t)


def adaptive(gray: np.ndarray, block: int, c: float) -> np.ndarray:
    block = max(3, block | 1)  # block size must be odd
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, c)


def threshold(gray: np.ndarray, cfg: PipelineConfig) -> tuple[np.ndarray, float]:
    """Return (binary mask with values 0/255, threshold value used).

    For adaptive thresholding there is no single value; NaN is returned.
    """
    if cfg.threshold == "otsu":
        return otsu(gray)
    if cfg.threshold == "adaptive":
        return adaptive(gray, cfg.adaptive_block, cfg.adaptive_c), float("nan")
    raise ValueError(f"Unknown threshold method: {cfg.threshold} (use 'otsu' or 'adaptive')")
