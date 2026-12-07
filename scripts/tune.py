#!/usr/bin/env python3
"""Fit the decision thresholds on the DEV split (never the test split).

Every dev image is measured once (alignment, edges, contours - the slow part). The thresholds are
then searched on a grid using only those cached numbers, so the search itself takes a second.

Two detectors are fitted independently, each maximising balanced accuracy (mean of its true-positive
and true-negative rate, so a class imbalance cannot fool it):
   missing-part detector : coverage_min, shape_max, density_min
   solder-bridge detector: span_min, gap_diff_max
When several settings tie, the one in the middle of the tied region is chosen (more robust than
the first one found).

Usage:
   python scripts/tune.py --config config/aoi_config.json --images data/images --labels data/labels.csv --write
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aoi import Inspector, load_config, save_config  # noqa: E402
from aoi.dataset import read_labels  # noqa: E402
from aoi.metrics import format_report, summarize  # noqa: E402


def balanced_accuracy(flag: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """flag: (N, ...) bool predictions; truth: (N,) bool. Returns (...) balanced accuracy."""
    pos, neg = truth, ~truth
    tpr = flag[pos].mean(axis=0) if pos.any() else np.ones(flag.shape[1:])
    tnr = (~flag[neg]).mean(axis=0) if neg.any() else np.ones(flag.shape[1:])
    return (tpr + tnr) / 2


def pick_center(score: np.ndarray, grids: list[np.ndarray]):
    """Among all grid points tied for the best score, pick the one nearest the middle of the tie set."""
    best = np.argwhere(score >= score.max() - 1e-9)
    norm = best / np.maximum(np.array([len(g) - 1 for g in grids]), 1)
    centre = norm.mean(axis=0)
    idx = best[np.argmin(((norm - centre) ** 2).sum(axis=1))]
    return tuple(int(i) for i in idx), float(score.max()), len(best)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/aoi_config.json")
    ap.add_argument("--images", default="data/images")
    ap.add_argument("--labels", default="data/labels.csv")
    ap.add_argument("--split", default="dev", choices=["dev", "unassigned"],
                    help="the test split is deliberately not allowed here")
    ap.add_argument("--write", action="store_true", help="save the fitted thresholds into the config file")
    args = ap.parse_args()

    cfg = load_config(args.config)
    insp = Inspector(cfg)
    for w in insp.warnings:
        print("WARNING:", w)
    rows = read_labels(args.labels, args.split)
    if not rows:
        sys.exit(f"No '{args.split}' rows in {args.labels}. Run scripts/split_dataset.py first.")

    img_dir = Path(args.images)
    feats, truths, used = [], [], []
    n_nb = 0
    for r in rows:
        img = cv2.imread(str(img_dir / r["filename"]), cv2.IMREAD_COLOR)
        if img is None:
            sys.exit(f"Cannot read {img_dir / r['filename']}")
        m = insp.measure(img)
        if m.status != "ok":
            n_nb += 1
            continue
        feats.append((
            min((c.coverage for c in m.components), default=1.0),
            min((c.density_ratio for c in m.components), default=9.9),
            max((c.shape_dist for c in m.components), default=0.0),
            max((g.span for g in m.groups), default=0.0),
            max((g.gap_diff for g in m.groups), default=0.0),
        ))
        truths.append(r["label"])
        used.append(m)
    if not feats:
        sys.exit("No image could be aligned to the golden image - check the reference and camera setup.")
    F = np.array(feats)
    truths = np.array(truths)
    mc, md, ms, sp, gd = F.T
    t_missing, t_bridge = truths == "missing", truths == "bridge"
    print(f"Measured {len(F)} dev images ({n_nb} could not be aligned and are skipped).")
    print("\nMedian measurement per class (this is what the thresholds separate):")
    print(f"{'class':<9}{'min coverage':>14}{'min density':>13}{'max shape':>11}{'max span':>10}{'max gapdiff':>13}")
    for lab in ("good", "bridge", "missing"):
        sel = truths == lab
        if sel.any():
            med = np.median(F[sel], axis=0)
            print(f"{lab:<9}{med[0]:>14.3f}{med[1]:>13.3f}{med[2]:>11.3f}{med[3]:>10.3f}{med[4]:>13.3f}")

    thr = dict(cfg["thresholds"])

    # ---- missing-part detector ----------------------------------------------------------
    if t_missing.any() and (~t_missing).any():
        g_cov = np.round(np.arange(0.20, 0.99, 0.02), 2)
        g_shp = np.array([0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0, 1e9])
        g_den = np.array([0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
        flag = ((mc[:, None, None, None] < g_cov[None, :, None, None])
                | (ms[:, None, None, None] > g_shp[None, None, :, None])
                | (md[:, None, None, None] < g_den[None, None, None, :]))
        (i, j, k), score, ties = pick_center(balanced_accuracy(flag, t_missing), [g_cov, g_shp, g_den])
        thr.update(coverage_min=float(g_cov[i]), shape_max=float(g_shp[j]), density_min=float(g_den[k]))
        print(f"\nMissing-part detector: balanced accuracy {100 * score:.1f}%  ({ties} tied settings)")
    else:
        print("\nWARNING: need both 'missing' and non-missing dev images to tune the missing-part detector.")

    # ---- solder-bridge detector -----------------------------------------------------------
    if t_bridge.any() and (~t_bridge).any():
        g_span = np.concatenate([np.round(np.arange(0.20, 1.001, 0.05), 2), [1.01]])      # 1.01 = disabled
        g_gap = np.concatenate([np.round(np.arange(0.02, 0.601, 0.02), 2), [1.01]])       # 1.01 = disabled
        flag = (sp[:, None, None] >= g_span[None, :, None]) | (gd[:, None, None] > g_gap[None, None, :])
        (i, j), score, ties = pick_center(balanced_accuracy(flag, t_bridge), [g_span, g_gap])
        thr.update(span_min=float(g_span[i]), gap_diff_max=float(g_gap[j]))
        print(f"Solder-bridge detector: balanced accuracy {100 * score:.1f}%  ({ties} tied settings)")
    else:
        print("WARNING: need both 'bridge' and non-bridge dev images to tune the bridge detector.")

    print("\nFitted thresholds:")
    for k, v in thr.items():
        print(f"  {k:<14}= {v}")

    # ---- report on the dev set with these thresholds -------------------------------------------
    out_rows = []
    for lab, m in zip(truths, used):
        v = insp.judge(m, thr)
        out_rows.append({"truth": lab, "pred": v.label, "types": v.types, "result": v.result})
    print("\n" + format_report(summarize(out_rows), f"DEV-set result (thresholds were fitted on this data, "
                                                    "so this is optimistic)"))

    if args.write:
        cfg["thresholds"] = thr
        save_config(cfg, cfg["_path"])
        print(f"\nThresholds written to {cfg['_path']}")
    else:
        print("\n(not saved - re-run with --write to store these thresholds)")


if __name__ == "__main__":
    main()
