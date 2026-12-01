"""Stage 4 - Particle detection by connected component analysis.

Every group of foreground pixels that touch each other becomes one particle.
With 4-connectivity, pixels belong together only if they share an edge; with
8-connectivity, diagonal neighbours are joined as well. Particles that touch in
the binary mask are therefore counted as one object.
"""

from __future__ import annotations

import cv2
import numpy as np

from .config import PipelineConfig


def connected_components(mask: np.ndarray, connectivity: int = 8) -> np.ndarray:
    _, labels = cv2.connectedComponents(mask, connectivity=connectivity)
    return labels.astype(np.int32)


def detect(mask: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    """Return an int32 label image (0 = background, 1..N = particles)."""
    if cfg.connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, not {cfg.connectivity}")
    return connected_components(mask, cfg.connectivity)


def contours_from_labels(labels: np.ndarray) -> list[np.ndarray]:
    """External contour of every labelled particle (for drawing)."""
    out = []
    for lab, (y0, y1, x0, x1) in _bboxes(labels).items():
        crop = (labels[y0:y1, x0:x1] == lab).astype(np.uint8)
        cnts, _ = cv2.findContours(crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if cnts:
            out.append(max(cnts, key=cv2.contourArea) + np.array([x0, y0]))
    return out


def _bboxes(labels: np.ndarray) -> dict[int, tuple[int, int, int, int]]:
    """Bounding box (y0, y1, x0, x1) for each label, computed in one pass."""
    from scipy import ndimage
    slices = ndimage.find_objects(labels)
    return {i + 1: (s[0].start, s[0].stop, s[1].start, s[1].stop)
            for i, s in enumerate(slices) if s is not None}
