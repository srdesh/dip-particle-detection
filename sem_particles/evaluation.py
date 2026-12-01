"""Evaluation against the projected ground truth.

Pixel level  (answers the research question directly: particle vs background)
    precision, recall, IoU (Jaccard), accuracy.

Object level (how well individual particles are detected)
    Predicted and ground-truth particles are matched one-to-one, greedily by
    IoU, and a pair counts as a true positive when IoU >= 0.5.
    Ground-truth particles whose visible area is below `min_area` are ignored,
    since they are effectively invisible (the same limit the pipeline uses).

Size level
    For matched pairs, the error between measured and true visible
    equivalent diameters.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def pixel_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    p, g = pred > 0, gt > 0
    tp = int(np.sum(p & g)); fp = int(np.sum(p & ~g)); fn = int(np.sum(~p & g)); tn = int(np.sum(~p & ~g))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {
        "px_precision": prec,
        "px_recall": rec,
        "px_iou": tp / (tp + fp + fn) if tp + fp + fn else 1.0,
        "px_accuracy": (tp + tn) / p.size,
        "fg_fraction_pred": (tp + fp) / p.size,
        "fg_fraction_gt": (tp + fn) / p.size,
    }


def _overlaps(pred_labels: np.ndarray, gt_labels: np.ndarray):
    """Sparse overlap table between predicted and GT instances."""
    m = (pred_labels > 0) & (gt_labels > 0)
    pairs = pred_labels[m].astype(np.int64) * (gt_labels.max() + 1) + gt_labels[m]
    keys, inter = np.unique(pairs, return_counts=True)
    pi = keys // (gt_labels.max() + 1)
    gi = keys % (gt_labels.max() + 1)
    return pi, gi, inter


def match_instances(pred_labels: np.ndarray, gt_labels: np.ndarray, valid_gt: np.ndarray | None = None,
                    iou_threshold: float = 0.5) -> pd.DataFrame:
    """Greedy one-to-one matching by IoU. Returns matched pairs with their IoU."""
    pred_area = np.bincount(pred_labels.ravel())
    gt_area = np.bincount(gt_labels.ravel())
    pi, gi, inter = _overlaps(pred_labels, gt_labels)
    if valid_gt is not None:
        keep = valid_gt[gi]
        pi, gi, inter = pi[keep], gi[keep], inter[keep]
    iou = inter / (pred_area[pi] + gt_area[gi] - inter)
    order = np.argsort(-iou)
    used_p, used_g, rows = set(), set(), []
    for k in order:
        if iou[k] < iou_threshold:
            break
        if pi[k] in used_p or gi[k] in used_g:
            continue
        used_p.add(pi[k]); used_g.add(gi[k])
        rows.append((int(pi[k]), int(gi[k]), float(iou[k]), int(pred_area[pi[k]]), int(gt_area[gi[k]])))
    return pd.DataFrame(rows, columns=["pred_id", "gt_id", "iou", "pred_area", "gt_area"])


def object_metrics(pred_labels: np.ndarray, gt_labels: np.ndarray, min_area: int = 10,
                   iou_threshold: float = 0.5) -> tuple[dict, pd.DataFrame]:
    gt_area = np.bincount(gt_labels.ravel())
    valid_gt = gt_area >= min_area
    valid_gt[0] = False
    n_gt = int(valid_gt.sum())
    n_pred = int(len(np.unique(pred_labels)) - (1 if (pred_labels == 0).any() else 0))
    matches = match_instances(pred_labels, gt_labels, valid_gt, iou_threshold)
    tp = len(matches)
    prec = tp / n_pred if n_pred else 0.0
    rec = tp / n_gt if n_gt else 0.0
    if tp:
        d_pred = np.sqrt(4 * matches["pred_area"] / np.pi)
        d_gt = np.sqrt(4 * matches["gt_area"] / np.pi)
        size_mae = float(np.mean(np.abs(d_pred - d_gt)))
        size_mape = float(np.mean(np.abs(d_pred - d_gt) / d_gt) * 100)
        mean_iou = float(matches["iou"].mean())
    else:
        size_mae = size_mape = mean_iou = float("nan")
    return {
        "n_pred": n_pred,
        "n_gt": n_gt,
        "obj_tp": tp,
        "obj_precision": prec,
        "obj_recall": rec,
        "count_error_pct": (n_pred - n_gt) / n_gt * 100 if n_gt else float("nan"),
        "matched_mean_iou": mean_iou,
        "diameter_mae_px": size_mae,
        "diameter_mape_pct": size_mape,
    }, matches


def evaluate(binary: np.ndarray, labels: np.ndarray, gt_labels: np.ndarray, min_area: int = 10,
             gt_table: pd.DataFrame | None = None) -> dict:
    """All metrics for one image.

    If the ground-truth particle table is given, also reports recall restricted to
    particles that are at least 50 % visible (not hidden behind nearer particles),
    which separates detection failures from unavoidable occlusion.
    """
    out = pixel_metrics(binary, gt_labels)
    obj, matches = object_metrics(labels, gt_labels, min_area)
    out.update(obj)
    if gt_table is not None:
        vis = gt_table[(gt_table["visible_fraction"] >= 0.5) & (gt_table["visible_area"] >= min_area)]
        out["n_gt_visible50"] = len(vis)
        out["obj_recall_visible50"] = (vis["gt_id"].isin(matches["gt_id"]).mean() if len(vis) else float("nan"))
    return out
