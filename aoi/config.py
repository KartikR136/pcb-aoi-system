"""Configuration loading and saving.

All tunable numbers live in one JSON file (default: config/aoi_config.json) so that the
vision pipeline, the tuning script, the evaluation script and the live loop all agree.
Anything missing from the JSON file falls back to DEFAULTS.
"""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

DEFAULTS: dict = {
    # Golden reference image: a photo of a known-good board taken with the final rig.
    "reference": "reference/golden.png",

    "preprocess": {"blur": 5, "clahe": True, "clahe_clip": 2.0, "clahe_grid": 8},

    "align": {
        "mode": "orb",            # "orb" = feature homography to the golden image, "none" = fixed jig only
        "n_features": 3000,
        "match_ratio": 0.75,      # Lowe ratio test
        "ransac_thresh": 3.0,     # px
        "min_inliers": 30,        # fewer inliers -> treated as "no board / cannot align"
        "max_scale_change": 0.25, # reject homographies that scale the board by more than +-25 %
        "max_rotation_deg": 20.0,
        "max_perspective": 5e-4,
    },

    "canny": {
        "low": 50,
        "high": 150,
        "adaptive": True,         # rank-matched thresholds: robust to blur / exposure drift
        "close_kernel": 3,        # morphological close before contour extraction
        "tolerance_px": 3,        # edge matching tolerance (absorbs small alignment error)
    },

    "bridge": {
        "gap_inset": 2,           # px trimmed from each side of a gap before the photometric diff
        "gap_diff_level": 0.8,    # local-contrast difference (in golden-image std units) counted as "changed"
    },

    # Missing-part checks: one rectangle per component, in golden-image pixels.
    # Draw it TIGHT around the part body (plus a few px margin) and keep silkscreen lines and
    # neighbouring pads out of it: edges that stay behind when the part is gone dilute the signal.
    #   {"name": "R1", "roi": [x, y, w, h]}
    "components": [],

    # Solder-bridge checks: two neighbouring pads; the gap between them is derived automatically.
    #   {"name": "U1_1-2", "pads": [[x, y, w, h], [x, y, w, h]]}
    "pad_groups": [],

    # Decision thresholds. scripts/tune.py fits these on the DEV split.
    "thresholds": {
        "coverage_min": 0.60,     # fraction of golden edges found in the sample; lower -> part missing
        "shape_max": 1.0,         # cv2.matchShapes (I3) distance; higher -> part missing / wrong
        "density_min": 0.40,      # sample edge count / golden edge count; lower -> part missing
        "span_min": 0.60,         # fraction of a gap crossed by NEW edges; higher -> bridge (>1 disables)
        "gap_diff_max": 0.25,     # fraction of gap pixels that changed; higher -> bridge (>=1 disables)
    },

    "camera": {
        "type": "picamera2",      # picamera2 | usb | folder
        "width": 1280,
        "height": 960,
        "exposure_us": 8000,
        "analogue_gain": 1.0,
        "colour_gains": [1.8, 1.5],
        "lens_position": None,    # Camera Module 3 only (manual focus, dioptres)
        "device_index": 0,        # usb
        "warmup_frames": 5,
        "folder": "data/images",  # folder (replay) camera
    },

    "serial": {
        "port": "/dev/ttyACM0",
        "baud": 115200,
        "timeout": 1.0,
        "boot_delay": 2.0,        # Arduino boards reset when the port opens
    },
}


def _merge(base: dict, over: dict) -> dict:
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: str | Path) -> dict:
    """Load a JSON config, filling gaps from DEFAULTS. Relative paths resolve against its folder."""
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        user = json.load(f)
    cfg = _merge(deepcopy(DEFAULTS), user)
    cfg["_base_dir"] = str(path.resolve().parent)
    cfg["_path"] = str(path.resolve())
    return cfg


def new_config(base_dir: str | Path) -> dict:
    """A fresh config (all defaults) anchored at base_dir."""
    cfg = deepcopy(DEFAULTS)
    cfg["_base_dir"] = str(Path(base_dir).resolve())
    return cfg


def save_config(cfg: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = {k: v for k, v in cfg.items() if not k.startswith("_")}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
        f.write("\n")


def resolve_path(cfg: dict, p: str | Path) -> Path:
    """Resolve p relative to the config file's folder (absolute paths pass through)."""
    p = Path(p)
    return p if p.is_absolute() else Path(cfg.get("_base_dir", ".")) / p
