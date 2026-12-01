"""End-to-end pipeline tying the five methodology stages together."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import PipelineConfig
from .detection import detect
from .features import extract_features
from .morphology import clean
from .preprocessing import preprocess
from .segmentation import threshold


@dataclass
class PipelineResult:
    gray: np.ndarray          # grayscale input
    processed: np.ndarray     # after filtering / enhancement
    binary_raw: np.ndarray    # thresholded mask (0/255)
    threshold_value: float
    binary: np.ndarray        # after morphological processing (0/255)
    labels: np.ndarray        # int32 particle label image
    features: pd.DataFrame | None
    timings_ms: dict = field(default_factory=dict)

    @property
    def n_particles(self) -> int:
        return int(self.labels.max())


def run_pipeline(img: np.ndarray, cfg: PipelineConfig | None = None, with_features: bool = True) -> PipelineResult:
    cfg = cfg or PipelineConfig()
    t = {}

    t0 = time.perf_counter()
    gray, processed = preprocess(img, cfg)
    t["preprocess"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    binary_raw, tval = threshold(processed, cfg)
    t["segmentation"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    binary = clean(binary_raw, cfg)
    t["morphology"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    labels = detect(binary, cfg)
    t["detection"] = time.perf_counter() - t0

    feats = None
    if with_features:
        t0 = time.perf_counter()
        feats = extract_features(labels, gray)
        t["features"] = time.perf_counter() - t0

    return PipelineResult(gray, processed, binary_raw, tval, binary, labels, feats,
                          {k: v * 1000 for k, v in t.items()})
