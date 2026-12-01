"""Particle detection and size analysis of powder materials in synthetic SEM images.

GACS-7205 Digital Image Processing project (Salman Rahman Desh, 3200370).

Pipeline stages (one module each):
    preprocessing -> segmentation -> morphology -> detection -> features
plus ground_truth (2D masks projected from the dataset's 3D particle data) and
evaluation (pixel- and object-level metrics against that ground truth).
"""

from .config import PipelineConfig
from .pipeline import run_pipeline, PipelineResult

__all__ = ["PipelineConfig", "run_pipeline", "PipelineResult"]
