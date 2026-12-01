#!/usr/bin/env python
"""Particle Detection and Size Analysis of Powder Materials Using Synthetic SEM Images.

Research question: How effectively can digital image processing techniques segment
powder particles from the background in synthetic SEM images?

Commands
--------
  demo     Run the pipeline on one image and save step-by-step figures + feature table.
  compare  Evaluate every combination of filter x threshold x morphology x connectivity
           on a stratified sample and pick the best configuration.
  batch    Run the chosen configuration over the dataset (default: all 2,048 images),
           saving per-image metrics, per-particle features and ground-truth sizes.
  report   Build figures and a markdown summary from the batch / compare tables.
  all      compare -> batch -> report.

Examples
--------
  python main.py demo
  python main.py compare --per-class 4
  python main.py batch                # all images, best config from `compare`
  python main.py batch --per-class 16 # quicker run
  python main.py report
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output only; the notebook uses the inline backend
import numpy as np
import pandas as pd

from sem_particles import PipelineConfig, run_pipeline
from sem_particles import dataset as ds
from sem_particles import evaluation as ev
from sem_particles import ground_truth as gt
from sem_particles import visualization as viz
from sem_particles.config import CONNECTIVITY, FILTERS, MORPHOLOGY, THRESHOLDS

FACTORS = ("filter", "threshold", "morphology", "connectivity")

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIG = RESULTS / "figures"
TAB = RESULTS / "tables"
BEST_CONFIG = RESULTS / "best_config.json"


def load_config(path: str | None) -> PipelineConfig:
    if path:
        return PipelineConfig.load(path)
    if BEST_CONFIG.exists():
        print(f"Using best configuration from {BEST_CONFIG.relative_to(ROOT)}")
        return PipelineConfig.load(BEST_CONFIG)
    print("No best_config.json yet; using default configuration")
    return PipelineConfig()


def load_sample(row) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    img = ds.load_image(row["image_path"])
    gt_labels, gt_table = gt.ground_truth(ds.load_particles(row["json_path"]), img.shape[:2])
    return img, gt_labels, gt_table


def n_workers(arg: int | None) -> int:
    return arg or max(1, (os.cpu_count() or 2) - 1)


# --------------------------------------------------------------------------- demo
def cmd_demo(args):
    index = ds.discover(args.dataset)
    if args.image:
        row = index[index["image_path"].str.endswith(args.image) | (index["image_id"] == args.image)]
        if row.empty:
            sys.exit(f"Image '{args.image}' not found (use a path suffix or an id like a001)")
        row = row.iloc[0]
    else:
        row = index.iloc[0]
    cfg = load_config(args.config)
    img, gt_labels, gt_table = load_sample(row)
    res = run_pipeline(img, cfg)
    metrics = ev.evaluate(res.binary, res.labels, gt_labels, cfg.min_area, gt_table)

    out = FIG / "demo"
    viz.plot_pipeline_steps(img, res, gt_labels, title=f"{row['image_id']} ({row['class']})  |  {cfg.short_name()}",
                            save=out / f"{row['image_id']}_pipeline.png")
    from sem_particles.segmentation import threshold as thr
    ts = {"otsu": thr(res.processed, PipelineConfig(threshold="otsu"))[1]}
    viz.plot_histogram(res.processed, ts, save=out / f"{row['image_id']}_histogram.png")
    _, matches = ev.object_metrics(res.labels, gt_labels, cfg.min_area)
    if len(matches):
        viz.plot_measured_vs_true(matches, save=out / f"{row['image_id']}_size_scatter.png")
    TAB.mkdir(parents=True, exist_ok=True)
    res.features.to_csv(TAB / f"demo_{row['image_id']}_features.csv", index=False)

    print(f"\nImage {row['image_id']}  ({row['class']})")
    print(f"Config: {cfg.short_name()}")
    print(f"Particles detected: {res.n_particles}   ground truth (visible >= {cfg.min_area}px): {metrics['n_gt']}")
    for k in ("px_precision", "px_recall", "px_iou", "obj_precision", "obj_recall",
              "obj_recall_visible50", "diameter_mape_pct"):
        print(f"  {k:22s} {metrics[k]:.3f}")
    print("Timings (ms):", {k: round(v, 1) for k, v in res.timings_ms.items()})
    print(f"Figures -> {out.relative_to(ROOT)}/")


# ------------------------------------------------------------------------ compare
def all_configs(base: PipelineConfig) -> list[PipelineConfig]:
    out = []
    for f, t, m, c in itertools.product(FILTERS, THRESHOLDS, MORPHOLOGY, CONNECTIVITY):
        d = base.to_dict() | {"filter": f, "threshold": t, "morphology": m, "connectivity": c}
        out.append(PipelineConfig(**d))
    return out


def _compare_worker(job):
    row, configs = job
    try:
        img, gt_labels, gt_table = load_sample(row)
    except (ValueError, KeyError, OSError) as e:
        print(f"Skipping {row['image_id']}: {e}")
        return []
    rows = []
    for cfg in configs:
        t0 = time.perf_counter()
        res = run_pipeline(img, cfg)
        ms = (time.perf_counter() - t0) * 1000
        m = ev.evaluate(res.binary, res.labels, gt_labels, cfg.min_area, gt_table)
        f = res.features
        rows.append({"image_id": row["image_id"], "class": row["class"], "filter": cfg.filter,
                     "threshold": cfg.threshold, "morphology": cfg.morphology, "connectivity": cfg.connectivity,
                     "config": cfg.short_name(), "threshold_value": res.threshold_value, "runtime_ms": ms,
                     "circularity": f["circularity"].mean(), "circularity_median": f["circularity"].median(),
                     "mean_area": f["area"].mean(), **m})
    return rows


def cmd_compare(args):
    index = ds.sample(ds.discover(args.dataset), args.per_class, seed=args.seed)
    configs = all_configs(PipelineConfig())
    print(f"Comparing {len(configs)} configurations on {len(index)} images "
          f"({args.per_class} per class) = {len(configs) * len(index)} runs")
    jobs = [(r, configs) for r in index.to_dict("records")]
    rows = _run_parallel(_compare_worker, jobs, args.workers)
    df = pd.DataFrame([r for chunk in rows for r in chunk])
    TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB / "method_comparison_runs.csv", index=False)

    metrics = ["px_precision", "px_recall", "px_iou", "obj_precision", "obj_recall",
               "obj_recall_visible50", "count_error_pct", "diameter_mape_pct", "circularity",
               "mean_area", "runtime_ms"]
    summary = (df.groupby(["config", *FACTORS])[metrics].mean().reset_index())
    # Ranked by pixel IoU (the research question); object recall breaks near-ties.
    summary = summary.sort_values(["px_iou", "obj_recall"], ascending=False)
    summary.to_csv(TAB / "method_comparison_summary.csv", index=False)

    best = summary.iloc[0]
    best_cfg = PipelineConfig(**(PipelineConfig().to_dict() | {k: (int(best[k]) if k == "connectivity" else best[k])
                                                              for k in FACTORS}))
    best_cfg.save(BEST_CONFIG)

    for factor in FACTORS:
        viz.plot_method_comparison(df, factor, save=FIG / "comparison" / f"effect_of_{factor}.png")

    pd.set_option("display.width", 160)
    print("\nTop 10 configurations (mean over sample):")
    print(summary.head(10)[["config", "px_iou", "px_precision", "px_recall", "obj_recall",
                            "circularity", "runtime_ms"]].round(3).to_string(index=False))
    print(f"\nBest: {best_cfg.short_name()}  -> saved to {BEST_CONFIG.relative_to(ROOT)}")


# -------------------------------------------------------------------------- batch
def _batch_worker(job):
    row, cfg = job
    try:
        img, gt_labels, gt_table = load_sample(row)
    except (ValueError, KeyError, OSError) as e:  # e.g. a corrupt ground-truth JSON
        return {"skipped": row["image_id"], "reason": f"{type(e).__name__}: {e}"}
    res = run_pipeline(img, cfg)
    m = ev.evaluate(res.binary, res.labels, gt_labels, cfg.min_area, gt_table)
    _, matches = ev.object_metrics(res.labels, gt_labels, cfg.min_area)
    meta = {"image_id": row["image_id"], "class": row["class"], "distribution": row["distribution"]}

    metrics = {**meta, "threshold_value": res.threshold_value, **m,
               **{f"t_{k}_ms": v for k, v in res.timings_ms.items()}}
    feats = res.features.assign(**meta)
    vis = gt_table[gt_table["visible_area"] >= cfg.min_area].copy()
    vis["visible_equiv_diameter"] = np.sqrt(4 * vis["visible_area"] / np.pi)
    vis["diameter_3d"] = 2 * vis["radius_3d"]
    vis = vis.assign(**meta)
    matches = matches.assign(**meta)
    return metrics, feats, vis, matches


def cmd_batch(args):
    index = ds.discover(args.dataset)
    if args.per_class:
        index = ds.sample(index, args.per_class, seed=args.seed)
    cfg = load_config(args.config)
    print(f"Processing {len(index)} images with {cfg.short_name()} using {n_workers(args.workers)} workers")
    t0 = time.time()
    out = _run_parallel(_batch_worker, [(r, cfg) for r in index.to_dict("records")], args.workers)
    skipped = [o for o in out if isinstance(o, dict)]
    out = [o for o in out if not isinstance(o, dict)]
    for sk in skipped:
        print(f"Skipped {sk['skipped']}: {sk['reason'][:100]}")
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(skipped, columns=["skipped", "reason"]).to_csv(RESULTS / "skipped_images.csv", index=False)
    per_image = pd.DataFrame([o[0] for o in out])
    features = pd.concat([o[1] for o in out], ignore_index=True)
    gt_vis = pd.concat([o[2] for o in out], ignore_index=True)
    matches = pd.concat([o[3] for o in out], ignore_index=True)

    TAB.mkdir(parents=True, exist_ok=True)
    per_image.to_csv(TAB / "per_image_metrics.csv", index=False)
    features.to_csv(TAB / "particle_features.csv.gz", index=False)
    gt_vis.to_csv(TAB / "ground_truth_particles.csv.gz", index=False)
    matches.to_csv(TAB / "matched_particles.csv.gz", index=False)
    cfg.save(RESULTS / "batch_config.json")
    print(f"Done in {time.time() - t0:.1f}s: {len(per_image)} images, {len(features)} particles measured")
    print(per_image[["px_iou", "px_precision", "px_recall", "obj_recall_visible50"]].describe().round(3))
    if not args.no_report:
        cmd_report(args)


# ------------------------------------------------------------------------- report
def cmd_report(args):
    from scipy.stats import ks_2samp

    path = TAB / "per_image_metrics.csv"
    if not path.exists():
        sys.exit("Run `python main.py batch` first.")
    per_image = pd.read_csv(path)
    features = pd.read_csv(TAB / "particle_features.csv.gz")
    gt_vis = pd.read_csv(TAB / "ground_truth_particles.csv.gz")
    matches = pd.read_csv(TAB / "matched_particles.csv.gz")
    cfg = PipelineConfig.load(RESULTS / "batch_config.json")

    viz.plot_metric_by_class(per_image, save=FIG / "metrics_by_class.png")
    viz.plot_size_distributions(features, gt_vis, save=FIG / "size_distributions.png")
    viz.plot_shape_features(features, save=FIG / "shape_features.png")
    viz.plot_measured_vs_true(matches.sample(min(len(matches), 20000), random_state=0),
                              save=FIG / "measured_vs_true_diameter.png")

    m_cols = ["px_precision", "px_recall", "px_iou", "px_accuracy",
              "obj_precision", "obj_recall", "obj_recall_visible50",
              "count_error_pct", "matched_mean_iou", "diameter_mae_px", "diameter_mape_pct"]
    overall = per_image[m_cols].agg(["mean", "std", "min", "max"]).T
    by_class = per_image.groupby("class")[["px_iou", "px_precision", "px_recall", "obj_recall_visible50",
                                           "n_pred", "n_gt", "diameter_mape_pct"]].mean()

    psd_rows = []
    for c in sorted(features["class"].unique()):
        meas = features.loc[features["class"] == c, "equiv_diameter"]
        true = gt_vis.loc[gt_vis["class"] == c, "visible_equiv_diameter"]
        ks = ks_2samp(meas, true)
        psd_rows.append({"class": c, "measured_median_px": meas.median(), "true_visible_median_px": true.median(),
                         "measured_mean_px": meas.mean(), "true_visible_mean_px": true.mean(),
                         "ks_statistic": ks.statistic})
    psd = pd.DataFrame(psd_rows).set_index("class")
    feat_cols = ["area", "perimeter", "equiv_diameter", "circularity"]
    feat_summary = features.groupby("class")[feat_cols].mean()
    feat_summary.loc["all"] = features[feat_cols].mean()
    feat_summary.to_csv(TAB / "feature_summary.csv")
    psd.to_csv(TAB / "size_distribution_comparison.csv")
    by_class.to_csv(TAB / "metrics_by_class.csv")
    overall.to_csv(TAB / "metrics_overall.csv")

    lines = [
        "# Results summary", "",
        f"Configuration: `{cfg.short_name()}`  ",
        f"Images: {len(per_image)}  |  particles measured: {len(features):,}  |  "
        f"ground-truth particles (visible >= {cfg.min_area} px): {len(gt_vis):,}", "",
        "## Overall metrics (per-image mean ± std)", "",
        "| metric | mean | std | min | max |", "|---|---|---|---|---|",
        *[f"| {k} | {r['mean']:.3f} | {r['std']:.3f} | {r['min']:.3f} | {r['max']:.3f} |" for k, r in overall.iterrows()],
        "", "## By size-distribution class", "", _md_table(by_class),
        "", "## Particle size distribution: measured vs ground truth", "", _md_table(psd), "",
        "Both columns compare 2D visible equivalent diameters (px). Measured sizes run larger than the truth "
        "because touching particles merge into one connected component and small, mostly hidden particles are missed.", "",
        "## Particle features (mean per class)", "",
        "Area A (px²) = pixel count · Perimeter P = 2πR (px), R = mean centre-to-edge distance · "
        "Diameter d = √(4A/π) (px) · Circularity C = 4πA/P²", "", _md_table(feat_summary), "",
        "## Figures", "",
        *[f"![{p.stem}](figures/{p.relative_to(FIG).as_posix()})" for p in sorted(FIG.rglob("*.png"))
          if "demo" not in p.parts],
    ]
    comp = TAB / "method_comparison_summary.csv"
    if comp.exists():
        c = pd.read_csv(comp).head(10).set_index("config")
        lines[5:5] = ["## Method comparison (top 10, from `compare`)", "",
                      _md_table(c[["px_iou", "px_precision", "px_recall", "obj_recall", "circularity", "runtime_ms"]]), ""]
    (RESULTS / "summary.md").write_text("\n".join(lines))
    print(f"Report written to {(RESULTS / 'summary.md').relative_to(ROOT)} and {FIG.relative_to(ROOT)}/")


def _md_table(df: pd.DataFrame) -> str:
    cols = [df.index.name or ""] + list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, r in df.iterrows():
        vals = [f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v) for v in r.values]
        out.append("| " + " | ".join([str(idx)] + vals) + " |")
    return "\n".join(out)


# ------------------------------------------------------------------------ helpers
def _run_parallel(fn, jobs, workers):
    w = n_workers(workers)
    results = []
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = lambda x, **_: x
    if w == 1:
        return [fn(j) for j in tqdm(jobs)]
    with ProcessPoolExecutor(max_workers=w) as ex:
        for r in tqdm(ex.map(fn, jobs, chunksize=4), total=len(jobs)):
            results.append(r)
    return results


def cmd_all(args):
    cmd_compare(args)
    args.config = None
    args.per_class = None  # batch runs on the full dataset
    cmd_batch(args)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default=None, help="dataset folder (default: ./dataset)")
    p.add_argument("--workers", type=int, default=None, help="parallel processes (default: CPUs - 1)")
    p.add_argument("--seed", type=int, default=0)
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="run the pipeline on one image")
    d.add_argument("--image", help="image id (e.g. a001, c042) or path suffix")
    d.add_argument("--config", help="config JSON (default: results/best_config.json if present)")

    c = sub.add_parser("compare", help="compare method combinations")
    c.add_argument("--per-class", type=int, default=4, help="images per class to sample (default 4)")

    b = sub.add_parser("batch", help="run over the dataset")
    b.add_argument("--per-class", type=int, default=None, help="limit images per class (default: all)")
    b.add_argument("--config")
    b.add_argument("--no-report", action="store_true")

    sub.add_parser("report", help="build figures and summary.md from batch results")

    a = sub.add_parser("all", help="compare, then batch and report")
    a.add_argument("--per-class", type=int, default=4, help="images per class for compare")
    a.add_argument("--no-report", action="store_true")

    args = p.parse_args()
    {"demo": cmd_demo, "compare": cmd_compare, "batch": cmd_batch, "report": cmd_report, "all": cmd_all}[args.cmd](args)


if __name__ == "__main__":
    main()
