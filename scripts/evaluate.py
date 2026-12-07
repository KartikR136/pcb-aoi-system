#!/usr/bin/env python3
"""Evaluate the pipeline on a labelled split and report accuracy, precision, recall, confusion matrix.

Run it on the held-out TEST split once, at the very end, after thresholds and ROIs are final:
   python scripts/evaluate.py --config config/aoi_config.json --images data/images \\
                              --labels data/labels.csv --split test

Outputs (in --out, default results/):
   eval_<split>.csv     one row per image (truth, prediction, defects, processing time)
   report_<split>.txt   the summary printed on screen
   errors_<split>/      annotated images of every wrong decision (with --save-errors)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aoi import Inspector, load_config  # noqa: E402
from aoi.dataset import read_labels  # noqa: E402
from aoi.metrics import format_report, summarize  # noqa: E402
from aoi.viz import annotate  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/aoi_config.json")
    ap.add_argument("--images", default="data/images")
    ap.add_argument("--labels", default="data/labels.csv")
    ap.add_argument("--split", default="test", choices=["dev", "test", "unassigned", "all"])
    ap.add_argument("--out", default="results")
    ap.add_argument("--save-errors", action="store_true", help="save annotated images of wrong decisions")
    args = ap.parse_args()

    cfg = load_config(args.config)
    insp = Inspector(cfg)
    for w in insp.warnings:
        print("WARNING:", w)
    rows = read_labels(args.labels, None if args.split == "all" else args.split)
    if not rows:
        sys.exit(f"No '{args.split}' rows in {args.labels}. Run scripts/split_dataset.py first.")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.split == "test":
        counter = out / ".test_runs.json"
        n = (json.loads(counter.read_text())["runs"] if counter.exists() else 0) + 1
        counter.write_text(json.dumps({"runs": n}))
        if n > 1:
            print(f"NOTE: this is run #{n} on the test split. If you changed thresholds, ROIs or code "
                  "based on earlier test results, this number is no longer an unbiased estimate; "
                  "say so when you report it.\n")

    img_dir = Path(args.images)
    results, csv_rows, times = [], [], []
    err_dir = out / f"errors_{args.split}"
    if args.save_errors:
        err_dir.mkdir(parents=True, exist_ok=True)

    for i, r in enumerate(rows, 1):
        img = cv2.imread(str(img_dir / r["filename"]), cv2.IMREAD_COLOR)
        if img is None:
            sys.exit(f"Cannot read {img_dir / r['filename']}")
        v = insp.inspect(img)
        times.append(v.time_ms)
        results.append({"truth": r["label"], "pred": v.label, "types": v.types, "result": v.result})
        csv_rows.append({"filename": r["filename"], "truth": r["label"], "pred": v.label, "result": v.result,
                         "defects": "; ".join(f"{d['type']}:{d['name']}" for d in v.defects),
                         "inliers": v.meas.inliers, "ms": f"{v.time_ms:.1f}"})
        if args.save_errors and v.label != r["label"]:
            cv2.imwrite(str(err_dir / f"{r['label']}_as_{v.label}_{r['filename']}"), annotate(insp, v))
        if i % 25 == 0 or i == len(rows):
            print(f"  processed {i}/{len(rows)}", end="\r", flush=True)
    print()

    with open(out / f"eval_{args.split}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    summary = summarize(results)
    report = format_report(summary, f"AOI evaluation - split '{args.split}'")
    t = np.array(times)
    report += (f"\n\nProcessing time per image (this machine): mean {t.mean():.0f} ms, "
               f"median {np.median(t):.0f} ms, 95th percentile {np.percentile(t, 95):.0f} ms")
    wrong = [c for c in csv_rows if c["truth"] != c["pred"]]
    if wrong:
        report += "\n\nMisclassified images:\n" + "\n".join(
            f"  {c['filename']:<22} truth={c['truth']:<8} predicted={c['pred']:<9} {c['defects']}" for c in wrong[:40])
        if len(wrong) > 40:
            report += f"\n  ... and {len(wrong) - 40} more (see eval_{args.split}.csv)"
    print(report)
    (out / f"report_{args.split}.txt").write_text(report + "\n", encoding="utf-8")
    print(f"\nSaved: {out / f'eval_{args.split}.csv'}, {out / f'report_{args.split}.txt'}")


if __name__ == "__main__":
    main()
