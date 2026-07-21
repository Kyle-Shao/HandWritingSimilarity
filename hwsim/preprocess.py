"""Photo -> clean, scale-normalized binary ink.

Pipeline: grayscale -> illumination flattening -> adaptive binarization
-> polarity fix -> despeckle -> crop -> scale normalization so the median
character height equals UNIT pixels. All downstream features measure
lengths in multiples of UNIT, which makes them invariant to photo
resolution and shooting distance.
"""
import os
from dataclasses import dataclass

import cv2
import numpy as np

UNIT = 48          # normalized character height in pixels
MAX_SIDE = 2200    # cap raw photo size before processing


@dataclass
class Ink:
    """Preprocessed handwriting sample."""
    binary: np.ndarray   # bool, True = ink, cropped + scale-normalized
    unit: float          # estimated character height in *normalized* px (== UNIT)
    raw_unit: float      # estimated character height in original px
    n_components: int


def load_gray(path: str) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)  # np.fromfile handles non-ASCII paths
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"无法读取图片: {path}")
    h, w = img.shape
    scale = MAX_SIDE / max(h, w)
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)),
                         interpolation=cv2.INTER_AREA)
    return img


def _flatten_illumination(gray: np.ndarray) -> np.ndarray:
    """Remove slow illumination gradients (shadows, uneven lighting)."""
    bg = cv2.medianBlur(gray, 51)
    bg = np.maximum(bg, 1)
    flat = gray.astype(np.float32) / bg.astype(np.float32)
    flat = np.clip(flat * 220.0, 0, 255).astype(np.uint8)
    return flat


def _binarize(gray: np.ndarray) -> np.ndarray:
    """Adaptive threshold; returns bool ink mask (True = ink)."""
    block = max(31, (min(gray.shape) // 12) | 1)
    binv = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, block, 12)
    ink = binv > 0
    # Ink should be the minority class; if not, polarity was inverted
    # (e.g. light writing on a dark board).
    if ink.mean() > 0.5:
        ink = ~ink
    return ink


def _despeckle(ink: np.ndarray, min_area: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Drop tiny noise blobs; returns (mask, stats of kept components)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        ink.astype(np.uint8), connectivity=8)
    if n <= 1:
        return ink, np.empty((0, 5), dtype=np.int32)
    areas = stats[1:, cv2.CC_STAT_AREA]
    # Also drop huge blobs touching most of the border (page edges, frames).
    h, w = ink.shape
    keep = np.ones(n - 1, dtype=bool)
    keep &= areas >= min_area
    for i in range(1, n):
        x, y, bw, bh, _a = stats[i]
        if bw > 0.95 * w and bh > 0.95 * h:
            keep[i - 1] = False
    mask = keep[labels - 1] & (labels > 0)
    return mask, stats[1:][keep]


def _estimate_unit(stats: np.ndarray) -> float:
    """Median height of 'full-size' components ~ character/x-height span.

    Diacritics, dots and specks are excluded by keeping only components
    at least 40% as tall as the 90th-percentile height.
    """
    if len(stats) == 0:
        return 0.0
    heights = stats[:, cv2.CC_STAT_HEIGHT].astype(np.float64)
    areas = stats[:, cv2.CC_STAT_AREA].astype(np.float64)
    big = heights[areas >= np.percentile(areas, 30)]
    if len(big) == 0:
        big = heights
    ref = np.percentile(big, 90)
    core = big[big >= 0.4 * ref]
    if len(core) == 0:
        core = big
    return float(np.median(core))


def preprocess(path_or_gray, min_ink_px: int = 300) -> Ink:
    """Full pipeline. Accepts a file path or a grayscale uint8 array."""
    if isinstance(path_or_gray, (str, os.PathLike)):
        gray = load_gray(str(path_or_gray))
    else:
        gray = path_or_gray
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)

    flat = _flatten_illumination(gray)
    flat = cv2.GaussianBlur(flat, (3, 3), 0)
    ink = _binarize(flat)
    ink, stats = _despeckle(ink)

    if ink.sum() < min_ink_px or len(stats) == 0:
        raise ValueError("图片中未检测到足够的笔迹（墨迹像素过少）。"
                         "请使用清晰、对比度足够的手写照片。")

    raw_unit = _estimate_unit(stats)
    if raw_unit < 3:
        raise ValueError("检测到的字符尺寸过小，无法分析。请提供分辨率更高的照片。")

    # Crop to ink bounding box with a small margin.
    ys, xs = np.nonzero(ink)
    m = int(round(raw_unit * 0.25)) + 2
    y0, y1 = max(0, ys.min() - m), min(ink.shape[0], ys.max() + 1 + m)
    x0, x1 = max(0, xs.min() - m), min(ink.shape[1], xs.max() + 1 + m)
    ink = ink[y0:y1, x0:x1]

    # Scale so median character height == UNIT. Upscaling is capped: tiny
    # originals carry no extra detail, and unbounded upscale can explode
    # memory on degenerate unit estimates.
    scale = min(UNIT / raw_unit, 6.0)
    if abs(scale - 1.0) > 0.01:
        nh = max(8, int(round(ink.shape[0] * scale)))
        nw = max(8, int(round(ink.shape[1] * scale)))
        resized = cv2.resize(ink.astype(np.uint8) * 255, (nw, nh),
                             interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        ink = resized > 127

    # Re-count components on the normalized image.
    n, _ = cv2.connectedComponents(ink.astype(np.uint8), connectivity=8)

    return Ink(binary=ink, unit=float(UNIT), raw_unit=raw_unit,
               n_components=int(n - 1))
