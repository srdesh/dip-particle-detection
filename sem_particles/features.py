#Stage 5 - Feature extraction: Area, Radius, Perimeter, Diameter, Circularity

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from .detection import _bboxes

FEATURES = ["area", "perimeter", "equiv_diameter", "circularity"]
COLUMNS = ["particle_id", "centroid_x", "centroid_y", "radius", *FEATURES, "touches_border"]


def area(mask: np.ndarray) -> int:
    return int(np.count_nonzero(mask))


def mean_radius(contour: np.ndarray, cx: float, cy: float) -> float:
    pts = contour.reshape(-1, 2).astype(float)
    return float(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy).mean()) + 0.5


def perimeter(r: float) -> float:
    return 2 * np.pi * r


def equivalent_diameter(a: float) -> float:
    return float(np.sqrt(4 * a / np.pi))


def circularity(a: float, p: float) -> float:
    return min(4 * np.pi * a / p ** 2, 1.0) if p > 0 else 1.0


def extract_features(labels: np.ndarray, gray: np.ndarray | None = None) -> pd.DataFrame:
    h, w = labels.shape
    rows = []
    for lab, (y0, y1, x0, x1) in _bboxes(labels).items():
        crop = labels[y0:y1, x0:x1] == lab
        a = area(crop)
        if a == 0:
            continue
        ys, xs = np.nonzero(crop)
        cx, cy = xs.mean(), ys.mean()
        cnts, _ = cv2.findContours(crop.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        r = mean_radius(max(cnts, key=len), cx, cy)
        p = perimeter(r)
        rows.append({
            "particle_id": lab,
            "centroid_x": x0 + cx,
            "centroid_y": y0 + cy,
            "radius": r,
            "area": a,
            "perimeter": p,
            "equiv_diameter": equivalent_diameter(a),
            "circularity": circularity(a, p),
            "touches_border": bool(y0 == 0 or x0 == 0 or y1 == h or x1 == w),
        })
    return pd.DataFrame(rows, columns=COLUMNS)
