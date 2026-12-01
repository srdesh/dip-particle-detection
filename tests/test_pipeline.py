"""Sanity tests on a synthetic image with known particles (run: pytest -q)."""

import cv2
import numpy as np

from sem_particles import PipelineConfig, run_pipeline
from sem_particles import evaluation as ev
from sem_particles import ground_truth as gt
from sem_particles.morphology import fill_holes


def synthetic_image():
    """Dark background, five bright disks, two of them touching."""
    img = np.full((200, 200), 20, np.uint8)
    labels = np.zeros((200, 200), np.int32)
    disks = [(40, 40, 15), (150, 50, 10), (60, 150, 20), (120, 140, 12), (141, 140, 12)]
    for i, (x, y, r) in enumerate(disks, 1):
        cv2.circle(img, (x, y), r, 200, -1)
        cv2.circle(labels, (x, y), r, i, -1)
    noise = np.random.default_rng(0).normal(0, 8, img.shape)
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), labels


def test_segmentation_matches_truth():
    img, labels = synthetic_image()
    res = run_pipeline(img, PipelineConfig())
    m = ev.pixel_metrics(res.binary, labels)
    assert m["px_iou"] > 0.9 and m["px_precision"] > 0.95 and m["px_recall"] > 0.9
    assert "px_f1" not in m


def test_connected_components_merge_touching_pair():
    img, _ = synthetic_image()
    assert run_pipeline(img, PipelineConfig()).n_particles == 4  # the touching pair is one component


def test_connectivity_4_vs_8():
    from sem_particles.detection import connected_components
    m = np.zeros((6, 6), np.uint8)
    m[1:3, 1:3] = 255
    m[3:5, 3:5] = 255  # touches the first square only at a corner
    assert connected_components(m, 4).max() == 2
    assert connected_components(m, 8).max() == 1


def test_features_of_disk():
    img, _ = synthetic_image()
    res = run_pipeline(img, PipelineConfig())
    big = res.features.sort_values("area").iloc[-1]
    assert abs(big["equiv_diameter"] - 40) < 3
    assert big["circularity"] > 0.85
    assert abs(big["area"] - np.pi * 20 ** 2) / (np.pi * 20 ** 2) < 0.1
    assert abs(big["perimeter"] - 2 * np.pi * 20) / (2 * np.pi * 20) < 0.05  # P = 2 pi R
    assert abs(big["perimeter"] - 2 * np.pi * big["radius"]) < 1e-9
    assert list(res.features.columns[4:8]) == ["area", "perimeter", "equiv_diameter", "circularity"]


def test_adaptive_threshold_segments():
    img, labels = synthetic_image()
    res = run_pipeline(img, PipelineConfig(threshold="adaptive"))
    assert ev.pixel_metrics(res.binary, labels)["px_iou"] > 0.75


def test_fill_holes():
    m = np.zeros((20, 20), np.uint8)
    cv2.circle(m, (10, 10), 6, 255, 2)
    assert fill_holes(m)[10, 10] == 255


def test_object_metrics_perfect():
    _, labels = synthetic_image()
    om, matches = ev.object_metrics(labels, labels)
    assert om["obj_precision"] == 1.0 and om["obj_recall"] == 1.0 and len(matches) == 5


def test_ground_truth_projection_centre():
    # A particle at the box centre must project to the image centre.
    parts = {"particles": [{"size": 0.1, "x": 0.5, "y": 0.5, "z": 0.5}]}
    labels, table = gt.ground_truth(parts)
    assert abs(table.loc[0, "u"] - 256) < 1e-6 and abs(table.loc[0, "v"] - 256) < 1e-6
    assert labels[256, 256] == 1
