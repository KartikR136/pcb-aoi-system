#!/usr/bin/env python3
"""Generate a synthetic PCB dataset so the whole software stack can be tested without hardware.

It draws a small fake board (6 chip components, one 8-pin IC, a 6-pad header), then creates:
  good     boards      (placement jitter, lighting changes, noise, dust, glare, small solder balls)
  bridge   boards      (a solder blob joining two neighbouring pads)
  missing  boards      (one component not populated)

Output layout (everything relative to --out):
  reference/golden.png    the golden image
  aoi_config.json         config with all ROIs already filled in
  images/*.png            samples
  labels.csv              filename,label,split  (stratified dev/test split)
  defect_details.csv      which component/pad group is defective (for debugging only)

IMPORTANT: accuracy measured on this data says nothing about your real boards. It only proves the
code works. Your real result must come from your own 150-image test set.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aoi.config import new_config, save_config  # noqa: E402
from aoi.dataset import stratified_split, write_labels  # noqa: E402
from aoi.vision import gap_between  # noqa: E402

W, H = 800, 600
MASK = (58, 108, 32)       # solder mask (BGR)
TRACE = (70, 128, 42)
JIG = (38, 38, 38)
SILVER = (196, 204, 208)
SILVER_HI = (228, 234, 238)
BODY = (34, 34, 38)
SILK = (225, 225, 225)


# ---------------------------------------------------------------------------------------
# layout
# ---------------------------------------------------------------------------------------
def build_layout() -> dict:
    comps, groups = [], []
    for name, (cx, cy) in {"R1": (140, 120), "R2": (140, 200), "R3": (140, 280),
                           "C1": (260, 120), "C2": (260, 200), "C3": (260, 280)}.items():
        comps.append({"name": name, "kind": "chip", "cx": cx, "cy": cy,
                      "roi": [cx - 34, cy - 15, 68, 30],        # tight: body + end caps only
                      "pads": [(cx - 43, cy - 17, 26, 34), (cx + 17, cy - 17, 26, 34)]})

    ic_cx, ic_cy = 540, 230
    xs = [ic_cx + d for d in (-48, -16, 16, 48)]
    top = [(x - 7, 160, 14, 30) for x in xs]
    bot = [(x - 7, 270, 14, 30) for x in xs]
    comps.append({"name": "U1", "kind": "ic", "cx": ic_cx, "cy": ic_cy, "roi": [462, 188, 156, 84],          # tight: inside the silkscreen box
                  "pads": top + bot, "xs": xs})
    for row, pads in (("T", top), ("B", bot)):
        for i in range(3):
            groups.append({"name": f"U1_{row}{i + 1}-{i + 2}", "pads": [pads[i], pads[i + 1]]})

    header = [(420 + 34 * i - 10, 460, 20, 20) for i in range(6)]
    for i in range(5):
        groups.append({"name": f"J1_{i + 1}-{i + 2}", "pads": [header[i], header[i + 1]]})
    for g in groups:
        g["gap"] = list(gap_between(*g["pads"]))
    return {"components": comps, "groups": groups, "header": header}


# ---------------------------------------------------------------------------------------
# drawing
# ---------------------------------------------------------------------------------------
def _rect(img, r, color, dx=0, dy=0):
    x, y, w, h = r
    cv2.rectangle(img, (x + dx, y + dy), (x + dx + w - 1, y + dy + h - 1), color, -1)


def _pad(img, r):
    _rect(img, r, SILVER)
    x, y, w, h = r
    cv2.rectangle(img, (x + 2, y + 2), (x + w - 3, y + h - 3), SILVER_HI, 1)


def base_board() -> np.ndarray:
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = JIG
    tex_rng = np.random.default_rng(1234)                    # same texture for every image
    tex = cv2.GaussianBlur(tex_rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 3) * 14
    board = np.zeros((H, W, 3), np.float32)
    board[:] = MASK
    board += tex[..., None]
    img[40:560, 40:760] = np.clip(board, 0, 255).astype(np.uint8)[40:560, 40:760]

    for pts in ([(60, 100), (100, 100), (100, 330), (230, 330), (230, 410)],
                [(320, 120), (360, 120), (360, 400), (700, 400), (700, 330)],
                [(660, 90), (660, 200), (720, 200)],
                [(60, 430), (400, 430), (400, 500), (700, 500)]):
        cv2.polylines(img, [np.array(pts, np.int32)], False, TRACE, 5, cv2.LINE_AA)

    for cx, cy in ((62, 62), (738, 62), (62, 538), (738, 538)):
        cv2.circle(img, (cx, cy), 17, SILVER, -1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), 8, JIG, -1, cv2.LINE_AA)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, "AOI-TEST REV A", (300, 372), font, 0.9, SILK, 2, cv2.LINE_AA)
    cv2.putText(img, "2026 PCB-01", (70, 548), font, 0.6, SILK, 1, cv2.LINE_AA)
    cv2.putText(img, "J1", (405, 452), font, 0.55, SILK, 1, cv2.LINE_AA)
    cv2.putText(img, "U1", (505, 142), font, 0.65, SILK, 2, cv2.LINE_AA)
    cv2.rectangle(img, (452, 184), (628, 276), SILK, 2)
    return img


def render(layout: dict, missing: str | None = None, rng: np.random.Generator | None = None) -> np.ndarray:
    img = base_board()
    font = cv2.FONT_HERSHEY_SIMPLEX
    for c in layout["components"]:
        if c["kind"] == "chip":
            cv2.putText(img, c["name"], (c["cx"] - 14, c["cy"] - 30), font, 0.5, SILK, 1, cv2.LINE_AA)
        for p in c["pads"]:
            _pad(img, p)
    for p in layout["header"]:
        _pad(img, p)
        cv2.circle(img, (p[0] + p[2] // 2, p[1] + p[3] // 2), 4, JIG, -1, cv2.LINE_AA)

    for c in layout["components"]:
        if c["name"] == missing:
            continue
        dx = dy = 0
        if rng is not None:                                   # assembly tolerance
            dx, dy = int(rng.integers(-1, 2)), int(rng.integers(-1, 2))
        cx, cy = c["cx"] + dx, c["cy"] + dy
        if c["kind"] == "chip":
            _rect(img, (cx - 30, cy - 11, 60, 22), BODY)
            cv2.line(img, (cx - 24, cy - 8), (cx + 24, cy - 8), (70, 70, 76), 1)
            _rect(img, (cx - 30, cy - 11, 8, 22), SILVER)
            _rect(img, (cx + 22, cy - 11, 8, 22), SILVER)
        else:
            for x in c["xs"]:
                _rect(img, (x - 5 + dx, 182 + dy, 10, 10), SILVER)
                _rect(img, (x - 5 + dx, 268 + dy, 10, 10), SILVER)
            _rect(img, (470, 190, 140, 80), BODY, dx, dy)
            cv2.rectangle(img, (474 + dx, 194 + dy), (606 + dx, 266 + dy), (62, 62, 68), 1)
            cv2.circle(img, (484 + dx, 204 + dy), 4, (90, 90, 96), -1, cv2.LINE_AA)
            cv2.putText(img, "AOI-88", (508 + dx, 236 + dy), font, 0.5, (120, 120, 126), 1, cv2.LINE_AA)
    return img


def _blob_mask(shape, cx, cy, rx, ry, rng) -> np.ndarray:
    ang = np.linspace(0, 2 * np.pi, 28, endpoint=False)
    wob = 1 + rng.normal(0, 0.07, ang.size)
    pts = np.stack([cx + rx * wob * np.cos(ang), cy + ry * wob * np.sin(ang)], 1).astype(np.int32)
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [pts], 255)
    return cv2.GaussianBlur(m, (0, 0), 1.1).astype(np.float32) / 255.0


def _composite(img, alpha, color):
    a = alpha[..., None]
    img[:] = np.clip(img.astype(np.float32) * (1 - a) + np.array(color, np.float32) * a, 0, 255).astype(np.uint8)


def draw_bridge(img, group, rng):
    gx, gy, gw, gh = group["gap"]
    cx = gx + gw / 2 + rng.uniform(-1.5, 1.5)
    cy = gy + gh / 2 + rng.uniform(-gh * 0.15, gh * 0.15)
    rx = gw / 2 + rng.uniform(5, 9)                           # overlaps both pads
    ry = rng.uniform(5.0, min(9.0, gh / 2 - 1))
    a = _blob_mask(img.shape, cx, cy, rx, ry, rng)
    _composite(img, a, SILVER)
    a2 = _blob_mask(img.shape, cx - rx * 0.2, cy - ry * 0.3, rx * 0.5, ry * 0.4, rng)
    _composite(img, a2 * a, SILVER_HI)


def draw_solder_ball(img, group, rng):
    """Cosmetic blob in a gap that does NOT bridge (hard negative for 'good' boards)."""
    gx, gy, gw, gh = group["gap"]
    r = rng.uniform(2.2, 3.2)
    cx = gx + gw / 2 + rng.uniform(-1, 1)
    cy = gy + rng.uniform(r + 2, gh - r - 2)
    _composite(img, _blob_mask(img.shape, cx, cy, r, r, rng), SILVER)


def add_dust(img, rng):
    for _ in range(int(rng.integers(0, 7))):
        x, y = int(rng.integers(45, 755)), int(rng.integers(45, 555))
        col = (230, 230, 230) if rng.random() < 0.5 else (20, 20, 20)
        cv2.circle(img, (x, y), int(rng.integers(1, 3)), col, -1, cv2.LINE_AA)


def add_glare(img, rng):
    cx, cy = rng.uniform(100, 700), rng.uniform(80, 520)
    s = rng.uniform(60, 140)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    g = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s)))
    img[:] = np.clip(img.astype(np.float32) + (g * rng.uniform(20, 55))[..., None], 0, 255).astype(np.uint8)


def camera_effects(img, rng):
    ang = rng.uniform(-3, 3)
    scale = rng.uniform(0.98, 1.02)
    M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, scale)
    M[:, 2] += (rng.uniform(-14, 14), rng.uniform(-14, 14))
    img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=JIG)
    alpha, beta = rng.uniform(0.85, 1.15), rng.uniform(-12, 12)
    img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255)
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.7, 1.2))
    img += rng.normal(0, rng.uniform(1.5, 4.0), img.shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def make_sample(layout, label: str, rng):
    """Return (image, detail) where detail names the defective component / pad group."""
    missing, detail = None, ""
    if label == "missing":
        missing = layout["components"][int(rng.integers(len(layout["components"])))]["name"]
        detail = missing
    img = render(layout, missing=missing, rng=rng)
    if label == "bridge":
        g = layout["groups"][int(rng.integers(len(layout["groups"])))]
        draw_bridge(img, g, rng)
        detail = g["name"]
    if label == "good" and rng.random() < 0.15:
        g = layout["groups"][int(rng.integers(len(layout["groups"])))]
        draw_solder_ball(img, g, rng)
        detail = "solder_ball_" + g["name"]
    add_dust(img, rng)
    if rng.random() < 0.25:
        add_glare(img, rng)
    return camera_effects(img, rng), detail


# ---------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data_synthetic", help="output folder")
    ap.add_argument("--per-class", type=int, default=100, help="images per class (100 -> 300 images)")
    ap.add_argument("--dev-fraction", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "reference").mkdir(parents=True, exist_ok=True)
    layout = build_layout()

    golden = render(layout)                                   # clean, untransformed good board
    cv2.imwrite(str(out / "reference" / "golden.png"), golden)

    cfg = new_config(out)
    cfg["camera"].update({"type": "folder", "folder": "images"})
    cfg["components"] = [{"name": c["name"], "roi": c["roi"]} for c in layout["components"]]
    cfg["pad_groups"] = [{"name": g["name"], "pads": [list(p) for p in g["pads"]]} for g in layout["groups"]]
    save_config(cfg, out / "aoi_config.json")

    rng = np.random.default_rng(args.seed)
    rows, details = [], []
    for label in ("good", "bridge", "missing"):
        for i in range(args.per_class):
            name = f"{label}_{i:03d}.png"
            img, detail = make_sample(layout, label, rng)
            cv2.imwrite(str(out / "images" / name), img)
            rows.append({"filename": name, "label": label, "split": "unassigned"})
            details.append((name, detail))
    with open(out / "defect_details.csv", "w", encoding="utf-8") as f:   # only for debugging the algorithm
        f.write("filename,detail\n" + "".join(f"{n},{d}\n" for n, d in details))
    stratified_split(rows, args.dev_fraction, seed=args.seed)
    write_labels(out / "labels.csv", rows)

    n_dev = sum(r["split"] == "dev" for r in rows)
    print(f"Wrote {len(rows)} images to {out}/images  (dev={n_dev}, test={len(rows) - n_dev})")
    print(f"Config : {out / 'aoi_config.json'}")
    print(f"Labels : {out / 'labels.csv'}")


if __name__ == "__main__":
    main()
