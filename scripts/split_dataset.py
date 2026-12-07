#!/usr/bin/env python3
"""Assign dev / test splits to unassigned images (stratified by label) and lock them.

    python scripts/split_dataset.py --labels data/labels.csv --test-size 150

Images that already have a split are never moved, so running this again after adding more images
cannot leak old test images into development. --test-size is the number of TEST images wanted in
total (including any already locked); the rest of the unassigned images go to dev.
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aoi.dataset import read_labels, write_labels  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default="data/labels.csv")
    ap.add_argument("--test-size", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = read_labels(args.labels)
    if not rows:
        sys.exit(f"{args.labels} is empty or missing")
    pool = [r for r in rows if r["split"] == "unassigned"]
    locked_test = sum(r["split"] == "test" for r in rows)
    need = max(0, args.test_size - locked_test)
    if not pool:
        print("Nothing unassigned.")
    else:
        need = min(need, len(pool))
        by = defaultdict(list)
        for r in pool:
            by[r["label"]].append(r)
        rng = random.Random(args.seed)
        for g in by.values():
            g.sort(key=lambda r: r["filename"])
            rng.shuffle(g)
        # Allocate test slots to each class in proportion to its size (largest-remainder rounding).
        quota = {k: need * len(v) / len(pool) for k, v in by.items()}
        take = {k: int(q) for k, q in quota.items()}
        for k in sorted(quota, key=lambda k: quota[k] - take[k], reverse=True)[: need - sum(take.values())]:
            take[k] += 1
        for k, g in by.items():
            for i, r in enumerate(g):
                r["split"] = "test" if i < take[k] else "dev"
        write_labels(args.labels, rows)

    c = Counter((r["split"], r["label"]) for r in rows)
    print(f"{'split':<12}{'good':>7}{'bridge':>8}{'missing':>9}{'total':>8}")
    for sp in ("dev", "test", "unassigned"):
        g, b, m = (c[(sp, k)] for k in ("good", "bridge", "missing"))
        print(f"{sp:<12}{g:>7}{b:>8}{m:>9}{g + b + m:>8}")
    print("\nThe TEST split is now locked. Do not tune thresholds, ROIs or code against it.")


if __name__ == "__main__":
    main()
