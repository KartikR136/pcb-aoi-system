#!/usr/bin/env python3
"""Capture the golden reference and build the labelled dataset from the live camera.

Golden reference (one good board, best lighting, sharp focus):
    python scripts/capture_dataset.py --golden

Dataset capture (press a key to save each image):
    python scripts/capture_dataset.py --out data --camera pi
      g = save as GOOD        b = save as BRIDGE        m = save as MISSING
      q = quit                (a live preview window opens if a display is available)

    No display (SSH)?  Add --no-preview: the terminal then asks for a label per capture and you press
    ENTER to take the picture (type g / b / m, then ENTER; q to quit).

Images go to  <out>/images/<label>_NNNN.png  and are logged in <out>/labels.csv with split
'unassigned'. Run scripts/split_dataset.py afterwards to lock the dev/test split.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aoi.camera import open_camera  # noqa: E402
from aoi.config import load_config, new_config, resolve_path  # noqa: E402
from aoi.dataset import append_label  # noqa: E402

KEYS = {ord("g"): "good", ord("b"): "bridge", ord("m"): "missing"}


def next_index(img_dir: Path, label: str) -> int:
    nums = [int(p.stem.split("_")[-1]) for p in img_dir.glob(f"{label}_*.png") if p.stem.split("_")[-1].isdigit()]
    return max(nums, default=-1) + 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/aoi_config.json")
    ap.add_argument("--out", default="data")
    ap.add_argument("--camera", default=None, help="override: pi | usb:0 | folder:path")
    ap.add_argument("--golden", action="store_true", help="capture the golden reference and exit")
    ap.add_argument("--no-preview", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config) if Path(args.config).exists() else new_config(Path(args.config).resolve().parent)
    out = Path(args.out)
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    with open_camera(cfg, args.camera) as cam:
        if args.golden:
            dst = resolve_path(cfg, cfg["reference"])
            dst.parent.mkdir(parents=True, exist_ok=True)
            if args.no_preview:
                input("Place the GOOD board in the jig and press ENTER to capture...")
            else:
                print("Live preview. Press SPACE to capture the golden image, q to cancel.")
                while True:
                    f = cam.read()
                    cv2.imshow("golden", cv2.resize(f, None, fx=0.6, fy=0.6))
                    k = cv2.waitKey(30) & 0xFF
                    if k == ord(" "):
                        break
                    if k == ord("q"):
                        return
                cv2.destroyAllWindows()
            frame = cam.read()
            cv2.imwrite(str(dst), frame)
            print(f"Golden image saved: {dst}  ({frame.shape[1]}x{frame.shape[0]})")
            return

        counts = {}
        print("Capturing. g=good  b=bridge  m=missing  q=quit")
        while True:
            if args.no_preview:
                k = input("label [g/b/m/q] then ENTER to capture: ").strip().lower()[:1]
                key = ord(k) if k else 0
            else:
                f = cam.read()
                if f is None:
                    break
                view = cv2.resize(f, None, fx=0.6, fy=0.6)
                cv2.putText(view, "g=good b=bridge m=missing q=quit  " +
                            "  ".join(f"{k}:{v}" for k, v in counts.items()), (8, 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
                cv2.imshow("capture", view)
                key = cv2.waitKey(30) & 0xFF
            if key == ord("q"):
                break
            if key in KEYS:
                label = KEYS[key]
                frame = cam.read()
                name = f"{label}_{next_index(img_dir, label):04d}.png"
                cv2.imwrite(str(img_dir / name), frame)
                append_label(out / "labels.csv", name, label)
                counts[label] = counts.get(label, 0) + 1
                print(f"saved {name}   totals: {counts}")
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
