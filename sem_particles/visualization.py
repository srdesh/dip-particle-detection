"""Figures for the report: pipeline steps, overlays, error maps, distributions, comparisons."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .detection import contours_from_labels
from .pipeline import PipelineResult

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
                     "axes.spines.top": False, "axes.spines.right": False})


def random_label_colors(labels: np.ndarray, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    lut = rng.integers(60, 255, size=(labels.max() + 1, 3), dtype=np.uint8)
    lut[0] = 0
    return lut[labels]


def contour_overlay(img_bgr: np.ndarray, labels: np.ndarray, color=(0, 255, 255)) -> np.ndarray:
    out = img_bgr.copy()
    cv2.drawContours(out, contours_from_labels(labels), -1, color, 1)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def error_map(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """RGB map: white = TP, red = FP (extra), blue = FN (missed), black = TN."""
    p, g = pred > 0, gt > 0
    out = np.zeros(p.shape + (3,), np.uint8)
    out[p & g] = (235, 235, 235)
    out[p & ~g] = (230, 60, 50)
    out[~p & g] = (50, 110, 230)
    return out


def plot_pipeline_steps(img_bgr, res: PipelineResult, gt_labels=None, title="", save=None):
    panels = [
        ("1. Input (grayscale)", res.gray, "gray"),
        ("2. Median filtered", res.processed, "gray"),
        (f"3. Threshold (T={res.threshold_value:.0f})" if not np.isnan(res.threshold_value)
         else "3. Threshold (adaptive)", res.binary_raw, "gray"),
        ("4. Morphology", res.binary, "gray"),
        (f"5. Detected particles (n={res.n_particles})", random_label_colors(res.labels), None),
        ("6. Contours on input", contour_overlay(img_bgr, res.labels), None),
    ]
    if gt_labels is not None:
        panels += [
            ("Ground truth (projected 3D)", random_label_colors(gt_labels), None),
            ("Error map: TP white, FP red, FN blue", error_map(res.binary, gt_labels), None),
        ]
    cols = 4
    rows = int(np.ceil(len(panels) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4.1 * rows))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (name, im, cmap) in zip(axes.ravel(), panels):
        ax.imshow(im, cmap=cmap, vmin=0 if cmap else None, vmax=255 if cmap else None)
        ax.set_title(name, fontsize=10)
    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    _save(fig, save)
    return fig


def plot_histogram(gray: np.ndarray, thresholds: dict[str, float], save=None):
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.hist(gray.ravel(), bins=256, range=(0, 256), color="#555", log=True)
    for (name, t), c in zip(thresholds.items(), plt.cm.tab10.colors):
        if not np.isnan(t):
            ax.axvline(t, color=c, lw=1.5, label=f"{name} = {t:.0f}")
    ax.set_xlabel("Gray level"); ax.set_ylabel("Pixel count (log)")
    ax.set_title("Intensity histogram and global thresholds")
    ax.legend(frameon=False)
    _save(fig, save)
    return fig


def plot_method_comparison(summary: pd.DataFrame, factor: str, metrics=("px_iou", "circularity"), save=None):
    """Mean +- std of metrics for each level of one pipeline factor."""
    g = summary.groupby(factor)[list(metrics)]
    mean, std = g.mean(), g.std()
    fig, ax = plt.subplots(figsize=(1.8 + 1.4 * len(mean), 3.6))
    width = 0.8 / len(metrics)
    x = np.arange(len(mean))
    for i, m in enumerate(metrics):
        ax.bar(x + i * width - 0.4 + width / 2, mean[m], width, yerr=std[m], capsize=2, label=m)
    ax.set_xticks(x, mean.index)
    ax.set_ylim(0, 1)
    ax.set_title(f"Effect of {factor}", pad=24)
    ax.legend(frameon=False, ncol=len(metrics), fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.02))
    _save(fig, save)
    return fig


def plot_metric_by_class(per_image: pd.DataFrame, metrics=("px_iou", "px_precision", "px_recall"), save=None):
    classes = sorted(per_image["class"].unique())
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.5 * len(metrics), 4), sharey=True)
    for ax, m in zip(np.atleast_1d(axes), metrics):
        ax.boxplot([per_image.loc[per_image["class"] == c, m].dropna() for c in classes],
                   tick_labels=[c.split("-")[0] for c in classes], showfliers=False)
        ax.set_title(m); ax.set_xlabel("Distribution class"); ax.set_ylim(0, 1)
    fig.tight_layout()
    _save(fig, save)
    return fig


def plot_size_distributions(features: pd.DataFrame, gt_sizes: pd.DataFrame | None = None, save=None):
    """Measured equivalent-diameter distributions per class (optionally vs ground truth)."""
    classes = sorted(features["class"].unique())
    cols = 4
    rows = int(np.ceil(len(classes) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.2 * rows), sharex=True)
    bins = np.linspace(0, 40, 41)
    for ax, c in zip(axes.ravel(), classes):
        ax.hist(features.loc[features["class"] == c, "equiv_diameter"], bins=bins, density=True,
                alpha=0.75, color="#3b75af", label="measured")
        if gt_sizes is not None:
            ax.hist(gt_sizes.loc[gt_sizes["class"] == c, "visible_equiv_diameter"], bins=bins,
                    density=True, histtype="step", lw=1.8, color="#e0702a", label="ground truth (visible)")
        ax.set_title(c, fontsize=9)
        ax.set_xlabel("Equivalent diameter (px)")
    for ax in axes.ravel()[len(classes):]:
        ax.axis("off")
    axes.ravel()[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    _save(fig, save)
    return fig


def plot_shape_features(features: pd.DataFrame, save=None):
    cols = ["area", "perimeter", "equiv_diameter", "circularity"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
    for ax, c in zip(axes.ravel(), cols):
        data = features[c]
        if c in ("area", "perimeter"):
            ax.hist(data, bins=np.logspace(np.log10(max(data.min(), 1)), np.log10(data.max()), 50), color="#3b75af")
            ax.set_xscale("log")
        else:
            ax.hist(data, bins=50, color="#3b75af")
        ax.set_title(c)
    fig.tight_layout()
    _save(fig, save)
    return fig


def plot_measured_vs_true(matches: pd.DataFrame, save=None):
    d_pred = np.sqrt(4 * matches["pred_area"] / np.pi)
    d_gt = np.sqrt(4 * matches["gt_area"] / np.pi)
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.scatter(d_gt, d_pred, s=4, alpha=0.3)
    lim = max(d_gt.max(), d_pred.max()) * 1.05
    ax.plot([0, lim], [0, lim], "k--", lw=1)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("True visible equivalent diameter (px)")
    ax.set_ylabel("Measured equivalent diameter (px)")
    ax.set_title("Matched particles: measured vs true size")
    _save(fig, save)
    return fig


def _save(fig, path):
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        plt.close(fig)
