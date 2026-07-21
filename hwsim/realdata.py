"""Real handwriting data loaders (CVL pages, CERUG/Firemaker word images).

Word-image datasets ship as individual word crops whose filenames carry
the original page coordinates, e.g.
    31104-right-line-2-n-4-y-309-x-1130-h-60-w-405.png     (Firemaker)
    Writer0101_03-02-line-2-n-2-y-404-x-669-h-87-w-68.png  (CERUG-EN)
so each page (or page half) can be reconstructed faithfully by pasting
words back at their true positions — real strokes, real layout.

Each writer contributes several *samples* (reconstructed pages / page
halves, or CVL page images). Samples of one writer contain different
text, so pairs built from them test text-independent style matching.
"""
import glob
import os
import re
from collections import defaultdict

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS = os.path.join(ROOT, "datasets")

_WORD_RE = re.compile(
    r"^(?P<prefix>.+?)-line-(?P<line>\d+)-n-\d+"
    r"-y-(?P<y>\d+)-x-(?P<x>\d+)-h-(?P<h>\d+)-w-(?P<w>\d+)\.png$")


def _parse_word(fname: str):
    m = _WORD_RE.match(fname)
    if not m:
        return None
    prefix = m.group("prefix")
    if prefix.startswith("Writer"):                    # CERUG-EN
        # Writer0101_03-02  ->  writer 0101, group "03-02" (doc-paragraph)
        head, group = prefix.split("_", 1)
        dataset, writer = "cerug", head[len("Writer"):]
    else:                                              # Firemaker: 31104-right
        token, group = prefix.split("-", 1)
        dataset, writer = "firemaker", token[:3]
        group = f"{token[3:]}-{group}"                 # e.g. "04-right"
    return {
        "dataset": dataset, "writer": writer, "group": group,
        "line": int(m.group("line")), "y": int(m.group("y")),
        "x": int(m.group("x")), "h": int(m.group("h")), "w": int(m.group("w")),
        "fname": fname,
    }


def reconstruct_page(words: list[dict], word_dir: str,
                     margin: int = 30) -> np.ndarray | None:
    """Paste word crops at their original coordinates on a white canvas."""
    if not words:
        return None
    y0 = min(w["y"] for w in words)
    x0 = min(w["x"] for w in words)
    y1 = max(w["y"] + w["h"] for w in words)
    x1 = max(w["x"] + w["w"] for w in words)
    H, W = y1 - y0 + 2 * margin, x1 - x0 + 2 * margin
    if H <= 0 or W <= 0 or H > 12000 or W > 12000:
        return None
    canvas = np.full((H, W), 255, np.uint8)
    for w in words:
        img = cv2.imread(os.path.join(word_dir, w["fname"]),
                         cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        # Normalize the crop's paper tone to pure white so pasted word
        # boxes leave no visible rectangles for the binarizer to find.
        bg = float(np.percentile(img, 90))
        if bg < 250 and bg > 60:
            img = np.clip(img.astype(np.float32) * (255.0 / bg),
                          0, 255).astype(np.uint8)
        y, x = w["y"] - y0 + margin, w["x"] - x0 + margin
        h, ww = img.shape
        h = min(h, H - y)
        ww = min(ww, W - x)
        if h <= 0 or ww <= 0:
            continue
        region = canvas[y:y + h, x:x + ww]
        canvas[y:y + h, x:x + ww] = np.minimum(region, img[:h, :ww])
    return canvas


def _split_lines(words: list[dict]) -> list[list[dict]]:
    """Split one page's words into two halves by line number (more
    samples per writer). Falls back to a single group for short pages."""
    lines = sorted({w["line"] for w in words})
    if len(lines) < 4:
        return [words]
    mid = lines[len(lines) // 2]
    top = [w for w in words if w["line"] < mid]
    bot = [w for w in words if w["line"] >= mid]
    return [top, bot]


def word_sample_descriptors(max_writers: int | None = None) -> list[dict]:
    """Lazy sample descriptors for CERUG-EN + Firemaker reconstructions.

    Each descriptor: {dataset, writer, sample_id, words, dir}. Call
    `materialize(desc)` to get the actual image (safe in worker
    processes — no large arrays are pickled).
    """
    by_page: dict[tuple, list[dict]] = defaultdict(list)
    dirs = {}
    for split in ("train", "test"):
        d = os.path.join(DATASETS, split)
        if not os.path.isdir(d):
            continue
        for fname in os.listdir(d):
            meta = _parse_word(fname)
            if meta is None:
                continue
            key = (meta["dataset"], meta["writer"], meta["group"])
            by_page[key].append(meta)
            dirs[key] = d

    descriptors = []
    writers_per_ds: dict[str, set] = defaultdict(set)
    for key in sorted(by_page):
        dataset, writer, group = key
        if max_writers is not None and writer not in writers_per_ds[dataset] \
                and len(writers_per_ds[dataset]) >= max_writers:
            continue
        writers_per_ds[dataset].add(writer)
        for gi, part in enumerate(_split_lines(by_page[key])):
            descriptors.append({
                "dataset": dataset, "writer": f"{dataset}:{writer}",
                "sample_id": f"{dataset}:{writer}:{group}:{gi}",
                "words": part, "dir": dirs[key],
            })
    return descriptors


def materialize(desc: dict) -> np.ndarray | None:
    """Load the image for a descriptor from word_sample_descriptors/load_cvl."""
    if "words" in desc:
        return reconstruct_page(desc["words"], desc["dir"])
    img = cv2.imread(desc["path"], cv2.IMREAD_GRAYSCALE)
    return img


def load_word_datasets(max_writers: int | None = None) -> list[dict]:
    """Eagerly reconstructed samples (kept for small-scale inspection)."""
    samples = []
    for desc in word_sample_descriptors(max_writers):
        img = materialize(desc)
        if img is None:
            continue
        samples.append({**{k: desc[k] for k in
                           ("dataset", "writer", "sample_id")},
                        "image": img})
    return samples


def load_cvl(max_writers: int | None = None) -> list[dict]:
    """CVL cropped page images: one sample per (writer, text)."""
    base = None
    for cand in glob.glob(os.path.join(DATASETS, "cvl-database-cropped*")):
        if os.path.isdir(cand):
            base = cand
            break
    if base is None:
        return []
    # layout: <base>/<subset>/<writer>-<text>-cropped.tif (inspect flexibly)
    paths = glob.glob(os.path.join(base, "**", "*.tif"), recursive=True) + \
        glob.glob(os.path.join(base, "**", "*.png"), recursive=True) + \
        glob.glob(os.path.join(base, "**", "*.jpg"), recursive=True)
    by_writer: dict[str, list[str]] = defaultdict(list)
    for p in sorted(paths):
        stem = os.path.splitext(os.path.basename(p))[0]
        m = re.match(r"^(\d+)-(\d+)", stem)
        if not m:
            continue
        by_writer[m.group(1)].append(p)
    samples = []
    for i, (writer, pages) in enumerate(sorted(by_writer.items())):
        if max_writers is not None and i >= max_writers:
            break
        for p in pages:
            stem = os.path.splitext(os.path.basename(p))[0]
            samples.append({
                "dataset": "cvl", "writer": f"cvl:{writer}",
                "sample_id": f"cvl:{stem}", "path": p,
            })
    return samples
