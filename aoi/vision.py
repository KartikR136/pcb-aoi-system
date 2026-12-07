"""Vision pipeline for PCB inspection.

Pipeline (per captured frame)
-----------------------------
1. Align      ORB features + RANSAC homography warp the frame onto the golden reference image.
              If alignment fails the frame is reported as NO_BOARD.
2. Edges      Gaussian blur (+ CLAHE) then Canny.
3. Missing    For each component ROI:
                 coverage      how many of the golden edges are present in the sample (with tolerance)
                 density_ratio sample edge count / golden edge count
                 shape_dist    cv2.matchShapes (I3) between the largest contours (golden vs sample);
                               a supporting signal - noisier than coverage, tune.py decides its weight
4. Bridge     For each pair of neighbouring pads, look at the gap between them:
                 span          fraction of the gap crossed by a NEW edge contour (an edge that is not
                               in the golden image) -- a solder blob connecting both pads
                 gap_diff      fraction of gap pixels whose LOCAL contrast differs from the golden image
5. Decide     Any failed check -> REJECT, otherwise PASS.

measure() and decide() are separate on purpose: measuring is the slow part and is done once per
image; scripts/tune.py then re-runs decide() thousands of times with different thresholds.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import resolve_path

PASS = "PASS"
REJECT = "REJECT"
NO_BOARD = "NO_BOARD"

MAX_SHAPE_DIST = 10.0


# --------------------------------------------------------------------------------------
# geometry helpers
# --------------------------------------------------------------------------------------
def clamp_rect(rect, w: int, h: int) -> tuple[int, int, int, int]:
    """Clip an (x, y, w, h) rectangle to an image of size w x h."""
    x, y, rw, rh = (int(round(v)) for v in rect)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + rw), min(h, y + rh)
    return x0, y0, max(0, x1 - x0), max(0, y1 - y0)


def gap_between(a, b):
    """Rectangle (x, y, w, h) of the empty space between two pad rectangles, or None."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax2, ay2, bx2, by2 = ax + aw, ay + ah, bx + bw, by + bh
    if not (ax2 <= bx or bx2 <= ax or ay2 <= by or by2 <= ay):
        return None                      # rectangles overlap: there is no gap between them
    if ax2 <= bx:
        gx0, gx1 = ax2, bx
    elif bx2 <= ax:
        gx0, gx1 = bx2, ax
    else:
        gx0, gx1 = max(ax, bx), min(ax2, bx2)
    if ay2 <= by:
        gy0, gy1 = ay2, by
    elif by2 <= ay:
        gy0, gy1 = by2, ay
    else:
        gy0, gy1 = max(ay, by), min(ay2, by2)
    if gx1 - gx0 <= 0 or gy1 - gy0 <= 0:
        return None
    return gx0, gy0, gx1 - gx0, gy1 - gy0


def _odd(k: int) -> int:
    k = int(k)
    return k if k % 2 == 1 else k + 1


def _to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


# --------------------------------------------------------------------------------------
# preprocessing and alignment
# --------------------------------------------------------------------------------------
class Preprocessor:
    def __init__(self, cfg: dict):
        self.blur = _odd(cfg["blur"]) if cfg["blur"] and cfg["blur"] > 1 else 0
        g = int(cfg["clahe_grid"])
        self.clahe = cv2.createCLAHE(clipLimit=float(cfg["clahe_clip"]), tileGridSize=(g, g)) if cfg["clahe"] else None

    def __call__(self, img: np.ndarray) -> np.ndarray:
        gray = _to_gray(img)
        if self.clahe is not None:
            gray = self.clahe.apply(gray)
        if self.blur:
            gray = cv2.GaussianBlur(gray, (self.blur, self.blur), 0)
        return gray


class Aligner:
    """Warps a captured frame into the golden image's coordinate frame."""

    def __init__(self, ref_bgr: np.ndarray, cfg: dict):
        self.cfg = cfg
        self.mode = cfg["mode"]
        self.size = (ref_bgr.shape[1], ref_bgr.shape[0])  # (w, h)
        if self.mode == "orb":
            self.orb = cv2.ORB_create(nfeatures=int(cfg["n_features"]))
            self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
            self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            self.kp_ref, self.des_ref = self._features(ref_bgr)
            if self.des_ref is None or len(self.kp_ref) < 20:
                raise ValueError(
                    "Golden image has too few ORB features for alignment. Use a sharper/better lit "
                    "reference, or set align.mode to 'none' if the board sits in a fixed jig."
                )
        elif self.mode != "none":
            raise ValueError(f"align.mode must be 'orb' or 'none', got {self.mode!r}")

    def _features(self, img):
        return self.orb.detectAndCompute(self.clahe.apply(_to_gray(img)), None)

    def _sane(self, H: np.ndarray) -> bool:
        H = H / H[2, 2]
        scale = float(np.sqrt(abs(np.linalg.det(H[:2, :2]))))
        angle = float(np.degrees(np.arctan2(H[1, 0], H[0, 0])))
        return (
            abs(scale - 1.0) <= self.cfg["max_scale_change"]
            and abs(angle) <= self.cfg["max_rotation_deg"]
            and abs(H[2, 0]) <= self.cfg["max_perspective"]
            and abs(H[2, 1]) <= self.cfg["max_perspective"]
        )

    def align(self, img_bgr: np.ndarray):
        """Return (aligned_bgr, inliers, ok)."""
        w, h = self.size
        img = img_bgr
        if img.shape[1] != w or img.shape[0] != h:
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        if self.mode == "none":
            return img, -1, True

        kp, des = self._features(img)
        if des is None or len(kp) < 10:
            return img, 0, False
        pairs = self.matcher.knnMatch(des, self.des_ref, k=2)
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < self.cfg["match_ratio"] * p[1].distance]
        if len(good) < 4:
            return img, len(good), False
        src = np.float32([kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([self.kp_ref[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, float(self.cfg["ransac_thresh"]))
        if H is None or mask is None:
            return img, 0, False
        inliers = int(mask.sum())
        if inliers < self.cfg["min_inliers"] or not self._sane(H):
            return img, inliers, False
        aligned = cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return aligned, inliers, True


# --------------------------------------------------------------------------------------
# contour helpers
# --------------------------------------------------------------------------------------
def _close(edges: np.ndarray, k: int) -> np.ndarray:
    if k and k > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    return edges


def largest_contour(edges: np.ndarray, close_k: int):
    """Largest external contour of a binary edge image, or None."""
    cnts, _ = cv2.findContours(_close(edges, close_k), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    best = max(cnts, key=lambda c: (cv2.contourArea(c), len(c)))
    return best if cv2.contourArea(best) >= 5 else None


# --------------------------------------------------------------------------------------
# result containers
# --------------------------------------------------------------------------------------
@dataclass
class ComponentMeas:
    name: str
    coverage: float
    density_ratio: float
    shape_dist: float


@dataclass
class GroupMeas:
    name: str
    span: float
    gap_diff: float


@dataclass
class Measurements:
    status: str                       # "ok" or "no_board"
    inliers: int = 0
    components: list = field(default_factory=list)
    groups: list = field(default_factory=list)
    aligned: np.ndarray | None = None
    timings: dict = field(default_factory=dict)


@dataclass
class Verdict:
    result: str                       # PASS / REJECT / NO_BOARD
    defects: list
    meas: Measurements

    @property
    def types(self) -> set:
        return {d["type"] for d in self.defects}

    @property
    def label(self) -> str:
        """good / bridge / missing / both / no_board"""
        if self.result == NO_BOARD:
            return "no_board"
        t = self.types
        if not t:
            return "good"
        return "both" if len(t) > 1 else next(iter(t))

    @property
    def time_ms(self) -> float:
        return self.meas.timings.get("total_ms", 0.0)

    def summary(self) -> str:
        if self.result == NO_BOARD:
            return "NO_BOARD (alignment failed, %d inliers)" % self.meas.inliers
        if not self.defects:
            return "PASS"
        return "REJECT: " + ", ".join(f"{d['type']} {d['name']}" for d in self.defects)


# --------------------------------------------------------------------------------------
# decision logic (pure function of measurements + thresholds)
# --------------------------------------------------------------------------------------
def decide(meas: Measurements, thr: dict) -> list[dict]:
    defects = []
    for c in meas.components:
        why = []
        if c.coverage < thr["coverage_min"]:
            why.append("coverage")
        if c.shape_dist > thr["shape_max"]:
            why.append("shape")
        if c.density_ratio < thr["density_min"]:
            why.append("density")
        if why:
            defects.append({"type": "missing", "name": c.name, "why": why})
    for g in meas.groups:
        why = []
        if g.span >= thr["span_min"]:
            why.append("span")
        if g.gap_diff > thr["gap_diff_max"]:
            why.append("gap_diff")
        if why:
            defects.append({"type": "bridge", "name": g.name, "why": why})
    return defects


# --------------------------------------------------------------------------------------
# inspector
# --------------------------------------------------------------------------------------
@dataclass
class _Comp:
    name: str
    rect: tuple
    g_edges: np.ndarray
    g_count: int
    g_contour: object


@dataclass
class _Group:
    name: str
    pads: list
    gap: tuple
    axis: str                         # "x" if pads are side by side, "y" if stacked
    inset: tuple                      # gap rectangle trimmed for the photometric diff


class Inspector:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        ref_path = resolve_path(cfg, cfg["reference"])
        ref = cv2.imread(str(ref_path), cv2.IMREAD_COLOR)
        if ref is None:
            raise FileNotFoundError(f"Golden reference image not found: {ref_path}")
        self.ref = ref
        self.h, self.w = ref.shape[:2]
        self.pre = Preprocessor(cfg["preprocess"])
        self.aligner = Aligner(ref, cfg["align"])

        cc = cfg["canny"]
        self.canny_lo, self.canny_hi = int(cc["low"]), int(cc["high"])
        self.close_k = int(cc["close_kernel"])
        tol = int(cc["tolerance_px"])
        self.tol_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))

        ref_smooth = self.pre(ref)
        # Rank-matched adaptive Canny: remember at which gradient-magnitude percentile the golden
        # image's high threshold sits, and put each sample's threshold at the same percentile.
        # Blur, defocus or a brightness change then does not change how many edges survive.
        self.adaptive = bool(cc.get("adaptive", True))
        self.rank_hi = float((self._grad_mag(ref_smooth) < self.canny_hi).mean())
        self.lo_ratio = self.canny_lo / max(self.canny_hi, 1)
        self.ref_edges = cv2.Canny(ref_smooth, self.canny_lo, self.canny_hi)
        self.inv_ref_edges_d = cv2.bitwise_not(cv2.dilate(self.ref_edges, self.tol_kernel))
        ref_hp = self._highpass(ref_smooth)
        self.hp_scale = float(ref_hp.std()) + 1e-6
        self.ref_z = ref_hp / self.hp_scale

        self.warnings: list[str] = []
        self.components: list[_Comp] = []
        self.groups: list[_Group] = []
        self._build_components()
        self._build_groups()
        if not self.components and not self.groups:
            raise ValueError(
                "No components or pad groups are defined in the config, so nothing would be checked and "
                "every board would PASS. Run  python scripts/select_rois.py  first.")

    # ---- setup ---------------------------------------------------------------------
    @staticmethod
    def _highpass(gray: np.ndarray) -> np.ndarray:
        """Local contrast: the image minus a heavily blurred copy (about 24 px sigma).

        Subtracting the slowly varying background removes glare, vignetting and overall brightness
        changes, so the gap comparison only responds to things that are small and local (solder).
        The blur runs on a quarter-size copy to keep it cheap on a Raspberry Pi.
        """
        f = gray.astype(np.float32)
        small = cv2.resize(f, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        bg = cv2.GaussianBlur(small, (0, 0), 6)
        bg = cv2.resize(bg, (f.shape[1], f.shape[0]), interpolation=cv2.INTER_LINEAR)
        return f - bg

    @staticmethod
    def _grad_mag(gray: np.ndarray) -> np.ndarray:
        """|gx| + |gy| (the gradient measure cv2.Canny thresholds against by default)."""
        gx = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=3)
        return np.abs(gx) + np.abs(gy)

    def _canny(self, smooth: np.ndarray) -> np.ndarray:
        if not self.adaptive:
            return cv2.Canny(smooth, self.canny_lo, self.canny_hi)
        mag = self._grad_mag(smooth)
        hi = max(float(np.percentile(mag[::2, ::2], 100.0 * self.rank_hi)), 8.0)   # floor: blank frames
        return cv2.Canny(smooth, hi * self.lo_ratio, hi)

    def _build_components(self):
        for c in self.cfg["components"]:
            x, y, w, h = clamp_rect(c["roi"], self.w, self.h)
            if w < 8 or h < 8:
                raise ValueError(f"Component {c['name']!r}: ROI is outside the image or too small: {c['roi']}")
            g = self.ref_edges[y:y + h, x:x + w].copy()
            count = int(np.count_nonzero(g))
            if count < 20:
                self.warnings.append(f"Component {c['name']}: almost no edges in the golden ROI ({count} px); "
                                     "the check will be unreliable. Re-select the ROI on the part.")
            self.components.append(_Comp(c["name"], (x, y, w, h), g, count, largest_contour(g, self.close_k)))

    def _build_groups(self):
        inset_px = int(self.cfg["bridge"]["gap_inset"])
        for i, g in enumerate(self.cfg["pad_groups"]):
            name = g.get("name", f"G{i + 1}")
            pads = [clamp_rect(p, self.w, self.h) for p in g["pads"]]
            if len(pads) != 2:
                raise ValueError(f"Pad group {name!r} needs exactly two pads")
            gap = clamp_rect(g["gap"], self.w, self.h) if "gap" in g else gap_between(pads[0], pads[1])
            if not gap or gap[2] < 2 or gap[3] < 2:
                raise ValueError(f"Pad group {name!r}: pads overlap or touch, no gap between them")
            axis = "x" if pads[0][0] + pads[0][2] <= pads[1][0] or pads[1][0] + pads[1][2] <= pads[0][0] else "y"
            gx, gy, gw, gh = gap
            ix = min(inset_px, max(0, (gw - 2) // 2))
            iy = min(inset_px, max(0, (gh - 2) // 2))
            inset = (gx + ix, gy + iy, gw - 2 * ix, gh - 2 * iy)
            length = gw if axis == "x" else gh
            if length < 6:
                self.warnings.append(f"Pad group {name}: gap is only {length}px wide; capture at a higher "
                                     "resolution or move the camera closer for reliable bridge detection.")
            self.groups.append(_Group(name, pads, gap, axis, inset))

    # ---- measuring -------------------------------------------------------------------
    def measure(self, img_bgr: np.ndarray) -> Measurements:
        t0 = time.perf_counter()
        aligned, inliers, ok = self.aligner.align(img_bgr)
        t1 = time.perf_counter()
        if not ok:
            return Measurements("no_board", inliers, aligned=aligned,
                                timings={"align_ms": (t1 - t0) * 1e3, "total_ms": (t1 - t0) * 1e3})

        smooth = self.pre(aligned)
        edges = self._canny(smooth)
        edges_d = cv2.dilate(edges, self.tol_kernel)
        new_edges = cv2.bitwise_and(edges, self.inv_ref_edges_d)   # edges that are NOT in the golden image
        z = self._highpass(smooth) / self.hp_scale
        t2 = time.perf_counter()

        comps = [self._measure_component(c, edges, edges_d) for c in self.components]
        groups = [self._measure_group(g, new_edges, z) for g in self.groups]
        t3 = time.perf_counter()
        return Measurements(
            "ok", inliers, comps, groups, aligned,
            {"align_ms": (t1 - t0) * 1e3, "edges_ms": (t2 - t1) * 1e3,
             "checks_ms": (t3 - t2) * 1e3, "total_ms": (t3 - t0) * 1e3},
        )

    def _measure_component(self, c: _Comp, edges, edges_d) -> ComponentMeas:
        x, y, w, h = c.rect
        s = edges[y:y + h, x:x + w]
        s_d = edges_d[y:y + h, x:x + w]
        if c.g_count:
            coverage = float(np.count_nonzero(cv2.bitwise_and(c.g_edges, s_d))) / c.g_count
            density = float(np.count_nonzero(s)) / c.g_count
        else:
            coverage = density = 1.0
        if c.g_contour is None:
            shape = 0.0
        else:
            cont = largest_contour(s, self.close_k)
            shape = MAX_SHAPE_DIST if cont is None else float(
                cv2.matchShapes(c.g_contour, cont, cv2.CONTOURS_MATCH_I3, 0.0))
            shape = min(shape, MAX_SHAPE_DIST) if np.isfinite(shape) else MAX_SHAPE_DIST
        return ComponentMeas(c.name, coverage, density, shape)

    def _measure_group(self, g: _Group, new_edges, z) -> GroupMeas:
        gx, gy, gw, gh = g.gap
        crop = _close(new_edges[gy:gy + gh, gx:gx + gw], self.close_k)
        cnts, _ = cv2.findContours(crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        span = 0.0
        for c in cnts:
            bx, by, bw, bh = cv2.boundingRect(c)
            frac = (bw / gw) if g.axis == "x" else (bh / gh)
            span = max(span, min(frac, 1.0))

        ix, iy, iw, ih = g.inset
        level = float(self.cfg["bridge"]["gap_diff_level"])
        d = np.abs(z[iy:iy + ih, ix:ix + iw] - self.ref_z[iy:iy + ih, ix:ix + iw])
        gap_diff = float(np.count_nonzero(d > level)) / max(d.size, 1)
        return GroupMeas(g.name, span, gap_diff)

    # ---- judging ---------------------------------------------------------------------
    def judge(self, meas: Measurements, thr: dict | None = None) -> Verdict:
        if meas.status != "ok":
            return Verdict(NO_BOARD, [], meas)
        defects = decide(meas, thr or self.cfg["thresholds"])
        return Verdict(REJECT if defects else PASS, defects, meas)

    def inspect(self, img_bgr: np.ndarray, thr: dict | None = None) -> Verdict:
        return self.judge(self.measure(img_bgr), thr)
