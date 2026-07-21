"""Script-independent handwriting style features.

All features are computed on the scale-normalized binary ink produced by
`preprocess.preprocess`, so every length is measured in fractions of the
estimated character height (UNIT px). They deliberately ignore *what* is
written and capture *how* it is written:

  slant_hist / slant_deg   -- 倾斜角度: distribution & dominant angle of
                              near-vertical stroke directions
  hinge                    -- 笔锋/转折风格: joint histogram of the two
                              contour angles at each "hinge" point
                              (Bulacu & Schomaker), the classic
                              writer-identification feature
  dir_hist / curv_hist     -- 笔画方向与弯曲程度分布
  aspect_hist / extent     -- 高矮胖瘦: connected-component shape stats
  connectivity metrics     -- 连笔程度: component size/count, skeleton
                              endpoint & junction densities
  stroke_hist / width      -- 笔画粗细及其变化
  runlen_h / runlen_v      -- 黑游程分布（粗细+连笔的补充证据）
"""
import math

import cv2
import numpy as np

from .preprocess import Ink

EPS = 1e-9


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _norm(h: np.ndarray) -> np.ndarray:
    h = h.astype(np.float64)
    s = h.sum()
    return h / s if s > 0 else h


def _log_hist(values: np.ndarray, lo: float, hi: float, bins: int) -> np.ndarray:
    """Histogram of log2(values) clipped to [lo, hi]."""
    if len(values) == 0:
        return np.zeros(bins)
    lv = np.clip(np.log2(np.maximum(values, EPS)), lo, hi)
    h, _ = np.histogram(lv, bins=bins, range=(lo, hi))
    return _norm(h)


def _contours(ink: np.ndarray) -> list[np.ndarray]:
    """Ordered outer+inner contours, each (N,2) float array of (x, y)."""
    cs, _ = cv2.findContours(ink.astype(np.uint8), cv2.RETR_LIST,
                             cv2.CHAIN_APPROX_NONE)
    return [c[:, 0, :].astype(np.float64) for c in cs if len(c) >= 16]


def _tangent_angles(contour: np.ndarray, step: int = 3):
    """Tangent angle at each contour point over +-step neighbours.

    Returns (angles_rad in [0, pi), segment_lengths). Angles use y-UP
    coordinates so that 90 deg means vertical.
    """
    n = len(contour)
    if n <= 2 * step:
        return np.empty(0), np.empty(0)
    fwd = np.roll(contour, -step, axis=0) - np.roll(contour, step, axis=0)
    dx, dy = fwd[:, 0], -fwd[:, 1]           # flip y: image y grows downward
    ang = np.arctan2(dy, dx) % math.pi        # undirected, [0, pi)
    ln = np.hypot(dx, dy)
    return ang, ln


# --------------------------------------------------------------------------
# skeleton (Zhang-Suen thinning, vectorized)
# --------------------------------------------------------------------------

_NB_OFFSETS = [(-1, 0), (-1, 1), (0, 1), (1, 1),
               (1, 0), (1, -1), (0, -1), (-1, -1)]  # P2..P9 clockwise from N


def _neighbors(img: np.ndarray) -> list[np.ndarray]:
    padded = np.pad(img, 1)
    h, w = img.shape
    return [padded[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
            for dy, dx in _NB_OFFSETS]


def skeletonize(ink: np.ndarray, max_iter: int = 100) -> np.ndarray:
    """Zhang-Suen thinning on a bool image."""
    img = ink.astype(np.uint8).copy()
    for _ in range(max_iter):
        changed = False
        for phase in (0, 1):
            P = _neighbors(img)
            B = sum(P)
            # A = number of 0->1 transitions in circular P2..P9 sequence
            A = sum(((P[i] == 0) & (P[(i + 1) % 8] == 1)).astype(np.uint8)
                    for i in range(8))
            if phase == 0:
                cond = (P[0] * P[2] * P[4] == 0) & (P[2] * P[4] * P[6] == 0)
            else:
                cond = (P[0] * P[2] * P[6] == 0) & (P[0] * P[4] * P[6] == 0)
            remove = (img == 1) & (B >= 2) & (B <= 6) & (A == 1) & cond
            if remove.any():
                img[remove] = 0
                changed = True
        if not changed:
            break
    return img.astype(bool)


def _skeleton_stats(skel: np.ndarray):
    """(n_endpoints, n_junctions, skeleton_length_px)."""
    P = _neighbors(skel.astype(np.uint8))
    B = sum(P)
    on = skel
    endpoints = int((on & (B == 1)).sum())
    junctions = int((on & (B >= 3)).sum())
    length = int(on.sum())
    return endpoints, junctions, length


def _hinge(contours: list[np.ndarray], leg: int, bins: int) -> np.ndarray:
    joint = np.zeros((bins, bins))
    for p in contours:
        if len(p) <= 2 * leg:
            continue
        v1 = np.roll(p, -leg, axis=0) - p                # forward leg
        v2 = np.roll(p, leg, axis=0) - p                 # backward leg
        a1 = np.arctan2(-v1[:, 1], v1[:, 0]) % (2 * math.pi)
        a2 = np.arctan2(-v2[:, 1], v2[:, 0]) % (2 * math.pi)
        b1 = np.minimum((a1 / (2 * math.pi) * bins).astype(int), bins - 1)
        b2 = np.minimum((a2 / (2 * math.pi) * bins).astype(int), bins - 1)
        lo = np.minimum(b1, b2)
        hi = np.maximum(b1, b2)
        np.add.at(joint, (lo, hi), 1)
    return _norm(joint[np.triu_indices(bins)])


# --------------------------------------------------------------------------
# main feature extractor
# --------------------------------------------------------------------------

def extract_features(sample: Ink) -> dict:
    ink = sample.binary
    unit = sample.unit
    contours = _contours(ink)

    feats: dict[str, np.ndarray | float] = {}

    # ---- contour tangents: slant / direction / curvature -----------------
    all_ang, all_len = [], []
    curv_list = []
    for c in contours:
        ang, ln = _tangent_angles(c, step=3)
        if len(ang) == 0:
            continue
        all_ang.append(ang)
        all_len.append(ln)
        d = np.abs(np.diff(np.unwrap(ang * 2) / 2))     # curvature proxy
        curv_list.append(np.minimum(d, math.pi - d))
    if all_ang:
        ang = np.concatenate(all_ang)
        ln = np.concatenate(all_len)
    else:
        ang, ln = np.zeros(1), np.ones(1)

    deg = np.degrees(ang)                                # [0, 180)
    dir_hist, _ = np.histogram(deg, bins=18, range=(0, 180), weights=ln)
    feats["dir_hist"] = _norm(dir_hist)

    # Slant: near-vertical tangents (45..135 deg), weighted circular mean
    # of the deviation from vertical. Positive = leans right (like italic).
    mask = (deg > 45) & (deg < 135)
    if mask.sum() >= 10:
        dev = np.radians((deg[mask] - 90) * 2)           # double-angle trick
        w = ln[mask]
        mean_dev = math.atan2(np.sum(w * np.sin(dev)), np.sum(w * np.cos(dev))) / 2
        slant_deg = -math.degrees(mean_dev)              # + = top leans right
    else:
        slant_deg = 0.0
    feats["slant_deg"] = float(slant_deg)
    sl_hist, _ = np.histogram(deg[mask] if mask.any() else deg,
                              bins=18, range=(45, 135),
                              weights=ln[mask] if mask.any() else ln)
    feats["slant_hist"] = _norm(sl_hist)

    curv = np.concatenate(curv_list) if curv_list else np.zeros(1)
    ch, _ = np.histogram(np.degrees(curv), bins=12, range=(0, 90))
    feats["curv_hist"] = _norm(ch)

    # ---- hinge features (two scales) -------------------------------------
    # Joint histogram of the two contour-leg angles at every point
    # (Bulacu & Schomaker). A short-leg version captures sharp local pen
    # turns; a long-leg version captures broader curve style.
    feats["hinge"] = _hinge(contours, leg=5, bins=12)     # 78 dims
    feats["hinge2"] = _hinge(contours, leg=9, bins=16)    # 136 dims

    # ---- connected components: 高矮胖瘦 ----------------------------------
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        ink.astype(np.uint8), connectivity=8)
    st = stats[1:]
    widths = st[:, cv2.CC_STAT_WIDTH].astype(np.float64)
    heights = st[:, cv2.CC_STAT_HEIGHT].astype(np.float64)
    areas = st[:, cv2.CC_STAT_AREA].astype(np.float64)
    # Ignore specks for shape statistics.
    big = areas >= max(4.0, 0.001 * unit * unit)
    widths, heights, areas_b = widths[big], heights[big], areas[big]
    if len(widths) == 0:
        widths, heights, areas_b = np.ones(1), np.ones(1), np.ones(1)

    log_aspect = np.log2(heights / np.maximum(widths, 1))
    ah, _ = np.histogram(np.clip(log_aspect, -3, 3), bins=13, range=(-3, 3),
                         weights=areas_b)
    feats["aspect_hist"] = _norm(ah)
    feats["median_log_aspect"] = float(np.median(log_aspect))

    extent = areas_b / np.maximum(widths * heights, 1)
    eh, _ = np.histogram(extent, bins=10, range=(0, 1), weights=areas_b)
    feats["extent_hist"] = _norm(eh)
    feats["median_extent"] = float(np.median(extent))

    # component size distribution in character-height units
    feats["comp_area_hist"] = _log_hist(areas_b / (unit * unit), -8, 3, 12)
    feats["comp_width_hist"] = _log_hist(widths / unit, -4, 3, 12)

    # ---- connectivity / 连笔 ---------------------------------------------
    total_ink = float(ink.sum())
    n_comp = int(big.sum())
    feats["median_comp_width_u"] = float(np.median(widths) / unit)

    skel = skeletonize(ink)
    n_end, n_junc, skel_len = _skeleton_stats(skel)
    skel_len_u = max(skel_len / unit, EPS)
    # Components per unit of pen-path length: low = cursive/connected
    # writing, high = detached print-style strokes. Path-length
    # normalization keeps this independent of stroke thickness.
    feats["comp_per_unit_path"] = float(n_comp / skel_len_u)
    feats["endpoint_density"] = float(n_end / skel_len_u)
    feats["junction_density"] = float(n_junc / skel_len_u)

    # ---- stroke width ----------------------------------------------------
    dt = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 3)
    sw = 2.0 * dt[skel & (dt > 0)]
    if len(sw) == 0:
        sw = 2.0 * dt[dt > 0]
    if len(sw) == 0:
        sw = np.ones(1)
    feats["stroke_hist"] = _log_hist(sw / unit, -6, 0, 12)
    med_sw = float(np.median(sw))
    feats["stroke_width_u"] = med_sw / unit
    q75, q25 = np.percentile(sw, [75, 25])
    feats["stroke_width_var"] = float((q75 - q25) / max(med_sw, EPS))

    # ---- run lengths -----------------------------------------------------
    feats["runlen_h"] = _run_length_hist(ink, axis=1, unit=unit)
    feats["runlen_v"] = _run_length_hist(ink, axis=0, unit=unit)

    # ---- global density --------------------------------------------------
    feats["ink_density"] = float(total_ink / ink.size)

    return feats


def _run_length_hist(ink: np.ndarray, axis: int, unit: float,
                     bins: int = 12) -> np.ndarray:
    """Histogram of black run lengths along rows (axis=1) or columns."""
    a = ink if axis == 1 else ink.T
    padded = np.pad(a.astype(np.int8), ((0, 0), (1, 1)))
    d = np.diff(padded, axis=1)
    starts = np.argwhere(d == 1)
    ends = np.argwhere(d == -1)
    if len(starts) == 0:
        return np.zeros(bins)
    runs = (ends[:, 1] - starts[:, 1]).astype(np.float64)
    return _log_hist(runs / unit, -6, 1, bins)


# Names of scalar features, in a fixed order (used by similarity fusion).
SCALAR_FEATURES = [
    "slant_deg",
    "median_log_aspect",
    "median_extent",
    "comp_per_unit_path",
    "median_comp_width_u",
    "endpoint_density",
    "junction_density",
    "stroke_width_u",
    "stroke_width_var",
    "ink_density",
]

HIST_FEATURES = [
    "slant_hist",
    "dir_hist",
    "curv_hist",
    "hinge",
    "hinge2",
    "aspect_hist",
    "extent_hist",
    "comp_area_hist",
    "comp_width_hist",
    "stroke_hist",
    "runlen_h",
    "runlen_v",
]
