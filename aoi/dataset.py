"""Dataset bookkeeping: a labels.csv with columns  filename,label,split

label : good | bridge | missing
split : dev | test | unassigned
"""
from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path

LABELS = ("good", "bridge", "missing")
SPLITS = ("dev", "test", "unassigned")
FIELDS = ["filename", "label", "split"]


def read_labels(path: str | Path, split: str | None = None) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)]
    for r in rows:
        r["label"] = r["label"].strip().lower()
        r["split"] = (r.get("split") or "unassigned").strip().lower()
        if r["label"] not in LABELS:
            raise ValueError(f"{path}: unknown label {r['label']!r} for {r['filename']} (use {LABELS})")
    return [r for r in rows if split is None or r["split"] == split]


def write_labels(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in FIELDS})


def append_label(path: str | Path, filename: str, label: str, split: str = "unassigned") -> None:
    path = Path(path)
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({"filename": filename, "label": label, "split": split})


def stratified_split(rows: list[dict], dev_fraction: float = 0.5, seed: int = 42) -> int:
    """Assign dev/test to rows whose split is 'unassigned', stratified by label. Returns #rows assigned.

    Rows that already have a split are never touched, so the test set stays locked.
    """
    rng = random.Random(seed)
    by_label = defaultdict(list)
    for r in rows:
        if r["split"] == "unassigned":
            by_label[r["label"]].append(r)
    n = 0
    for label in sorted(by_label):
        group = by_label[label]
        group.sort(key=lambda r: r["filename"])
        rng.shuffle(group)
        n_dev = int(round(len(group) * dev_fraction))
        for i, r in enumerate(group):
            r["split"] = "dev" if i < n_dev else "test"
            n += 1
    return n
