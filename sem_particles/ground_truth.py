"""2D ground truth projected from the dataset's 3D particle structures.

The dataset stores, for every image, the radius and 3D position of each spherical
particle. The renders were produced by `blender_powder.py` with:

  * particle positions on [0,1]^3 scaled to a box of 11 x 11 x 2 Blender units,
    centred on the origin;
  * Blender's default perspective camera (35 mm lens, 32 mm sensor) at z = 10,
    looking straight down;
  * 1024 x 1024 output at the default 50 % resolution scale => 512 x 512 pixels.

Projecting each sphere through that camera gives its image position and radius.
Drawing the spheres far-to-near (painter's algorithm) yields a visible-instance
label map, i.e. per-pixel ground truth for both foreground/background
segmentation and individual particle detection.

Approximation: a sphere off the optical axis projects to a slightly elongated
ellipse (up to ~10 % at the image corners); we draw circles. This is accurate to
about one pixel for most particles and is documented as a limitation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import cv2

SENSOR_MM = 32.0
LENS_MM = 35.0
CAMERA_Z = 10.0
BOX_SCALE = np.array([11.0, 11.0, 2.0])
SHIFT = 4  # sub-pixel precision bits for cv2.circle


def project_particles(particles: dict, shape=(512, 512)) -> pd.DataFrame:
    """Project the 3D spheres into the image; returns one row per particle."""
    h, w = shape
    fpx = LENS_MM / SENSOR_MM * w  # focal length in pixels
    p = pd.DataFrame(particles["particles"])
    xyz = p[["x", "y", "z"]].to_numpy() * BOX_SCALE - BOX_SCALE / 2
    depth = CAMERA_Z - xyz[:, 2]
    r = p["size"].to_numpy()  # Blender uv-sphere 'size' is the radius
    out = pd.DataFrame({
        "gt_id": np.arange(1, len(p) + 1),
        "u": w / 2 + fpx * xyz[:, 0] / depth,
        "v": h / 2 - fpx * xyz[:, 1] / depth,
        "radius_px": fpx * r / np.sqrt(depth ** 2 - r ** 2),
        "depth": depth,
        "radius_3d": r,
    })
    out["diameter_px"] = 2 * out["radius_px"]
    return out


def render_instances(proj: pd.DataFrame, shape=(512, 512)) -> np.ndarray:
    """Visible-instance label map (int32, 0 = background) via painter's algorithm."""
    labels = np.zeros(shape, np.int32)
    s = 1 << SHIFT
    for row in proj.sort_values("depth", ascending=False).itertuples():
        rad = int(round(row.radius_px * s))
        if rad < s // 2:  # sub-half-pixel particles are invisible
            continue
        cv2.circle(labels, (int(round(row.u * s)), int(round(row.v * s))), rad,
                   int(row.gt_id), thickness=-1, lineType=cv2.LINE_8, shift=SHIFT)
    return labels


def ground_truth(particles: dict, shape=(512, 512)):
    """Return (instance_labels, particle_table).

    The table gains visibility columns:
      visible_area     pixels of the particle not hidden by nearer particles
      full_area        pi * r^2 (projected disk area, ignoring occlusion and borders)
      visible_fraction visible_area / full_area
      touches_border   the projected disk crosses the image edge
    """
    proj = project_particles(particles, shape)
    labels = render_instances(proj, shape)
    counts = np.bincount(labels.ravel(), minlength=len(proj) + 1)
    proj["visible_area"] = counts[proj["gt_id"].to_numpy()]
    proj["full_area"] = np.pi * proj["radius_px"] ** 2
    proj["visible_fraction"] = (proj["visible_area"] / proj["full_area"]).clip(upper=1.0)
    h, w = shape
    r = proj["radius_px"]
    proj["touches_border"] = ((proj["u"] - r < 0) | (proj["u"] + r > w - 1) |
                              (proj["v"] - r < 0) | (proj["v"] + r > h - 1))
    return labels, proj
