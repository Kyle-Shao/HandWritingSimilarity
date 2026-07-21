"""Command-line interface: compare two handwriting photos.

Usage:
    python3 compare.py A.jpg B.jpg [--json] [--debug-dir DIR]
                                   [--calibration PATH]
"""
import argparse
import json
import math
import os
import sys

import numpy as np
from cv2 import error as cv2_error

from .features import extract_features
from .preprocess import preprocess
from .similarity import Calibration, feature_distances

# Human-readable (Chinese) descriptions of the interpretable dimensions.
DIMENSIONS = [
    ("slant_deg", "倾斜角度", "°", lambda v: f"{v:+.1f}"),
    ("median_log_aspect", "字形高宽比(log2)", "", lambda v: f"{v:+.2f}"),
    ("stroke_width_u", "笔画粗细(相对字高)", "", lambda v: f"{v:.3f}"),
    ("stroke_width_var", "笔画粗细变化", "", lambda v: f"{v:.2f}"),
    ("median_comp_width_u", "连块宽度(连笔程度)", "", lambda v: f"{v:.2f}"),
    ("comp_per_unit_path", "笔画断连指数", "", lambda v: f"{v:.2f}"),
    ("endpoint_density", "笔画端点密度", "", lambda v: f"{v:.2f}"),
    ("median_extent", "笔画填充度(胖瘦)", "", lambda v: f"{v:.2f}"),
]

VERDICT_TEXT = {
    "same": "两张照片中的笔迹很可能出自同一人",
    "uncertain": "笔迹相似度处于灰色地带，无法确定是否同一人",
    "different": "两张照片中的笔迹很可能出自不同的人",
}


def analyze(path_a: str, path_b: str, calibration: Calibration,
            debug_dir: str | None = None) -> dict:
    inks, feats = [], []
    for p in (path_a, path_b):
        ink = preprocess(p)
        inks.append(ink)
        feats.append(extract_features(ink))

    if debug_dir:
        import cv2
        os.makedirs(debug_dir, exist_ok=True)
        for p, ink in zip((path_a, path_b), inks):
            base = os.path.splitext(os.path.basename(p))[0]
            out = os.path.join(debug_dir, f"binarized_{base}.png")
            cv2.imwrite(out, (~ink.binary).astype(np.uint8) * 255)

    fa, fb = feats
    score = calibration.score(fa, fb)
    verdict = calibration.verdict(score)
    dists = feature_distances(fa, fb)

    dims = []
    for key, label, unit, fmt in DIMENSIONS:
        va, vb = float(fa[key]), float(fb[key])
        dims.append({
            "key": key, "label": label,
            "a": f"{fmt(va)}{unit}", "b": f"{fmt(vb)}{unit}",
            "diff": abs(va - vb),
        })

    # contribution > 0 pushes toward "same writer", < 0 toward "different"
    top = sorted(calibration.contribution(fa, fb), key=lambda t: t[2])
    return {
        "score": round(score, 1),
        "threshold": calibration.threshold_score,
        "gray_zone": calibration.gray_zone,
        "verdict": verdict,
        "verdict_text": VERDICT_TEXT[verdict],
        "dimensions": dims,
        "hinge_distance": round(dists["d_hinge"], 4),
        "direction_distance": round(dists["d_dir_hist"], 4),
        "top_similar": [k for k, _, _ in reversed(top[-3:])],
        "top_different": [k for k, _, _ in top[:3]],
        "images": {
            "a": {"path": path_a, "components": inks[0].n_components,
                  "char_height_px": round(inks[0].raw_unit, 1)},
            "b": {"path": path_b, "components": inks[1].n_components,
                  "char_height_px": round(inks[1].raw_unit, 1)},
        },
    }


def _bar(score: float, width: int = 40) -> str:
    filled = int(round(score / 100 * width))
    return "█" * filled + "░" * (width - filled)


def print_report(r: dict):
    print()
    print("=" * 62)
    print("           手写字体相似度分析报告")
    print("=" * 62)
    print(f"  图片 A: {r['images']['a']['path']}")
    print(f"  图片 B: {r['images']['b']['path']}")
    print("-" * 62)
    print(f"  相似度得分:  {r['score']:.1f} / 100")
    print(f"  [{_bar(r['score'])}]")
    print(f"  判定阈值:    {r['threshold']:.1f}"
          f"（灰色地带 ±{r['gray_zone']:.0f}）")
    icon = {"same": "✅", "uncertain": "⚠️ ", "different": "❌"}[r["verdict"]]
    print(f"  结论:        {icon} {r['verdict_text']}")
    print("-" * 62)
    print("  分维度对比（书写风格特征）:")
    print(f"    {'特征':<18s}{'图片A':>10s}{'图片B':>10s}")
    for d in r["dimensions"]:
        pad = "　" * max(0, 11 - len(d["label"]))
        print(f"    {d['label']}{pad}{d['a']:>10s}{d['b']:>10s}")
    print(f"    轮廓风格距离(hinge)  {r['hinge_distance']:.3f}"
          f"    笔画方向分布距离  {r['direction_distance']:.3f}")
    print("=" * 62)
    print("  说明: 得分为标定后的同源概率×100。阈值由数百名伪书写者")
    print("  的同人/异人样本对按等错误率标定。结果仅供参考，不构成")
    print("  司法笔迹鉴定意见。")
    print("=" * 62)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="比较两张手写照片的字体相似度（支持中英法俄日韩等文字）")
    ap.add_argument("image_a", help="第一张手写照片")
    ap.add_argument("image_b", help="第二张手写照片")
    ap.add_argument("--json", action="store_true", help="以 JSON 输出结果")
    ap.add_argument("--debug-dir", default=None,
                    help="保存二值化中间结果的目录（用于检查预处理质量）")
    ap.add_argument("--calibration", default=None, help="标定文件路径")
    args = ap.parse_args(argv)

    for p in (args.image_a, args.image_b):
        if not os.path.exists(p):
            print(f"错误: 文件不存在: {p}", file=sys.stderr)
            return 2

    cal = Calibration.load(args.calibration) if args.calibration \
        else Calibration.load()

    try:
        result = analyze(args.image_a, args.image_b, cal, args.debug_dir)
    except (ValueError, OSError, cv2_error) as e:
        print(f"错误: {e}", file=sys.stderr)
        return 3

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print_report(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
