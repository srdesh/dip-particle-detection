"""Pipeline configuration: every tunable parameter of the method lives here."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

# Valid choices for the categorical parameters (used by the method comparison).
FILTERS = ("none", "median")          # none = grayscale only
THRESHOLDS = ("otsu", "adaptive")
MORPHOLOGY = ("none", "open", "open_close")
CONNECTIVITY = (4, 8)                 # connected-component neighbourhood


@dataclass
class PipelineConfig:
    # --- 1. Image processing: grayscale + median filter ---------------------
    filter: str = "median"            # none | median
    filter_ksize: int = 5             # median kernel size (odd)

    # --- 2. Segmentation (thresholding) -------------------------------------
    threshold: str = "otsu"           # otsu (global) | adaptive (local)
    adaptive_block: int = 51          # odd block size for adaptive threshold
    adaptive_c: float = -5.0          # constant C (negative => must be brighter than local mean)

    # --- 3. Morphological processing ----------------------------------------
    morphology: str = "open_close"    # none | open | open_close
    morph_ksize: int = 3              # elliptical structuring element size
    fill_holes: bool = True
    min_area: int = 10                # remove objects smaller than this (px)

    # --- 4. Particle detection: connected components ------------------------
    connectivity: int = 8             # 4 (edge neighbours) | 8 (edge + diagonal neighbours)

    def to_dict(self) -> dict:
        return asdict(self)

    def short_name(self) -> str:
        return f"{self.filter}|{self.threshold}|{self.morphology}|cc{self.connectivity}"

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "PipelineConfig":
        data = json.loads(Path(path).read_text())
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in valid})
