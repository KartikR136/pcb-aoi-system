#!/usr/bin/env python3
"""Interactively mark component ROIs and pad pairs on the golden image and save them to the config.

Needs a display (run it on your laptop, or on the Pi with a monitor / VNC). If you have no display,
edit the "components" and "pad_groups" lists in the config by hand (see README) using any image
viewer to read pixel coordinates.

Usage:
    python scripts/select_rois.py --config config/aoi_config.json
    python scripts/select_rois.py --config config/aoi_config.json --reset     # start from scratch

Workflow
  1. COMPONENTS: drag a TIGHT box around each part body (plus a few px margin). Keep silkscreen lines
     and neighbouring pads out of the box. After each box, type a name (e.g. R1) in the terminal.
  2. Press ESC / Enter on an empty selection to finish components.
  3. PAD PAIRS: for every pair of neighbouring pads that could get bridged, drag a box around pad A,
     then around pad B. The gap between them is computed automatically. Name the pair in the terminal.
  4. The preview shows everything you drew; the config is saved when you finish.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aoi.config import load_config, new_config, resolve_path, save_config  # noqa: E402
from aoi.vision import gap_between  # noqa: E402

WIN = "Select ROI  (drag, ENTER/SPACE = accept, C = cancel this box)"


def draw_all(img, cfg):
    out = img.copy()
    for c in cfg["components"]:
        x, y, w, h = c["roi"]
        cv2.rectangle(out, (x, y), (x + w, y + h), (60, 200, 60), 2)
        cv2.putText(out, c["name"], (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 200, 60), 1, cv2.LINE_AA)
    for g in cfg["pad_groups"]:
        for p in g["pads"]:
            x, y, w, h = p
            cv2.rectangle(out, (x, y), (x + w, y + h), (220, 160, 40), 1)
        gap = gap_between(*[tuple(p) for p in g["pads"]])
        if gap:
            x, y, w, h = gap
            cv2.rectangle(out, (x, y), (x + w, y + h), (40, 40, 230), 1)
    return out


def pick(img, prompt):
    print(prompt)
    r = cv2.selectROI(WIN, img, showCrosshair=False, fromCenter=False)
    return [int(v) for v in r] if r[2] > 3 and r[3] > 3 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/aoi_config.json")
    ap.add_argument("--reset", action="store_true", help="discard existing ROIs")
    args = ap.parse_args()

    path = Path(args.config)
    cfg = load_config(path) if path.exists() else new_config(path.resolve().parent)
    cfg["_path"] = str(path.resolve())
    if args.reset:
        cfg["components"], cfg["pad_groups"] = [], []
    ref_path = resolve_path(cfg, cfg["reference"])
    ref = cv2.imread(str(ref_path))
    if ref is None:
        sys.exit(f"Golden image not found: {ref_path}\nCapture it first:  python scripts/capture_dataset.py --golden")

    print(f"Golden image: {ref_path}  ({ref.shape[1]}x{ref.shape[0]})")
    print(f"Existing: {len(cfg['components'])} components, {len(cfg['pad_groups'])} pad pairs\n")

    print("=== STEP 1: components (missing-part checks) ===")
    while True:
        r = pick(draw_all(ref, cfg), "Drag a box around a component (ENTER to accept, ESC / empty to finish).")
        if r is None:
            break
        name = input(f"  name for this component [C{len(cfg['components']) + 1}]: ").strip() or f"C{len(cfg['components']) + 1}"
        cfg["components"].append({"name": name, "roi": r})

    print("\n=== STEP 2: pad pairs (solder-bridge checks) ===")
    while True:
        a = pick(draw_all(ref, cfg), "Drag a box around PAD A (ESC / empty to finish).")
        if a is None:
            break
        b = pick(draw_all(ref, cfg), "Now drag a box around the neighbouring PAD B.")
        if b is None:
            break
        if gap_between(tuple(a), tuple(b)) is None:
            print("  ! those pads overlap or are not side by side; skipped")
            continue
        name = input(f"  name for this pair [G{len(cfg['pad_groups']) + 1}]: ").strip() or f"G{len(cfg['pad_groups']) + 1}"
        cfg["pad_groups"].append({"name": name, "pads": [a, b]})

    cv2.destroyAllWindows()
    save_config(cfg, path)
    preview = path.with_name("rois_preview.png")
    cv2.imwrite(str(preview), draw_all(ref, cfg))
    print(f"\nSaved {len(cfg['components'])} components and {len(cfg['pad_groups'])} pad pairs to {path}")
    print(f"Preview image: {preview}")


if __name__ == "__main__":
    main()
