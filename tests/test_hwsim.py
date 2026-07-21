"""Sanity tests for the handwriting similarity pipeline.

Run:  python3 -m pytest tests/ -q
"""
import math
import os
import random
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hwsim.features import (HIST_FEATURES, SCALAR_FEATURES,  # noqa: E402
                            extract_features, skeletonize)
from hwsim.fonts import discover_fonts, fonts_for_script  # noqa: E402
from hwsim.preprocess import preprocess  # noqa: E402
from hwsim.similarity import chi2, distance_vector  # noqa: E402
from hwsim.synthesize import (WriterStyle, photo_augment,  # noqa: E402
                              synthesize_sample)


@pytest.fixture(scope="module")
def specs():
    s = discover_fonts()
    assert len(s) > 20
    return s


@pytest.fixture(scope="module")
def arial(specs):
    return [s for s in specs if s.name == "Arial"][0]


def _sample(spec, script="latin", seed=0, **style_kw):
    kw = dict(shear=0.0, scale_x=1.0, thickness=0, wobble_amp=0.0,
              line_spacing=0.4)
    kw.update(style_kw)
    rng = random.Random(seed)
    return synthesize_sample(spec, script, WriterStyle(**kw), rng)


def test_all_scripts_have_fonts(specs):
    for sc in ["latin", "cyrillic", "cjk", "hiragana", "hangul", "arabic"]:
        assert len(fonts_for_script(specs, sc)) >= 5, sc


def test_preprocess_scale_invariance(arial):
    """Same writing photographed at different resolutions -> similar features."""
    import cv2
    img = _sample(arial, seed=3)
    small = cv2.resize(img, None, fx=0.5, fy=0.5,
                       interpolation=cv2.INTER_AREA)
    f1 = extract_features(preprocess(img))
    f2 = extract_features(preprocess(small))
    assert abs(f1["stroke_width_u"] - f2["stroke_width_u"]) < 0.05
    assert abs(f1["slant_deg"] - f2["slant_deg"]) < 4.0


def test_slant_sign_and_magnitude(arial):
    right = extract_features(preprocess(_sample(arial, seed=1, shear=0.35)))
    left = extract_features(preprocess(_sample(arial, seed=1, shear=-0.35)))
    upright = extract_features(preprocess(_sample(arial, seed=1, shear=0.0)))
    assert right["slant_deg"] > 8
    assert left["slant_deg"] < -8
    assert abs(upright["slant_deg"]) < 5


def test_aspect_ratio_feature(arial):
    wide = extract_features(preprocess(_sample(arial, seed=2, scale_x=1.6)))
    narrow = extract_features(preprocess(_sample(arial, seed=2, scale_x=0.7)))
    # taller/narrower letters => larger log2(h/w)
    assert narrow["median_log_aspect"] > wide["median_log_aspect"] + 0.5


def test_stroke_width_feature(arial):
    thick = extract_features(preprocess(_sample(arial, seed=4, thickness=2)))
    thin = extract_features(preprocess(_sample(arial, seed=4, thickness=-1)))
    assert thick["stroke_width_u"] > thin["stroke_width_u"]


def test_connectivity_cursive_vs_print(specs):
    """A cursive font should show more connected writing than a print font."""
    cursive = [s for s in specs if "Snell" in s.name or "Sacramento" in s.name]
    printf = [s for s in specs if s.name == "Arial"]
    if not cursive:
        pytest.skip("no cursive font found")
    fc = extract_features(preprocess(_sample(cursive[0], seed=5)))
    fp = extract_features(preprocess(_sample(printf[0], seed=5)))
    # cursive: fewer components per pen-path length, wider components
    assert fc["comp_per_unit_path"] < fp["comp_per_unit_path"]
    assert fc["median_comp_width_u"] > fp["median_comp_width_u"]


def test_feature_completeness(arial):
    f = extract_features(preprocess(_sample(arial, seed=6)))
    for k in SCALAR_FEATURES:
        assert np.isfinite(f[k]), k
    for k in HIST_FEATURES:
        h = f[k]
        assert np.all(np.isfinite(h)), k
        assert h.sum() == pytest.approx(1.0, abs=1e-6) or h.sum() == 0.0, k


def test_distance_zero_for_identical(arial):
    f = extract_features(preprocess(_sample(arial, seed=7)))
    v = distance_vector(f, f)
    assert np.allclose(v, 0)


def test_chi2_basic():
    a = np.array([0.5, 0.5, 0.0])
    assert chi2(a, a) == pytest.approx(0.0)
    b = np.array([0.0, 0.0, 1.0])
    assert chi2(a, b) > 0.9


def test_skeletonize_line():
    img = np.zeros((30, 60), bool)
    img[13:18, 5:55] = True          # 5px thick horizontal bar
    sk = skeletonize(img)
    assert 40 <= sk.sum() <= 60      # reduced to ~1px path
    cols = np.nonzero(sk)[1]
    assert cols.min() <= 8 and cols.max() >= 51


def test_preprocess_rejects_blank():
    blank = np.full((400, 600), 240, np.uint8)
    with pytest.raises(ValueError):
        preprocess(blank)


def test_inverted_polarity(arial):
    """Light writing on dark background still works."""
    img = _sample(arial, seed=8)
    inv = 255 - img
    f1 = extract_features(preprocess(img))
    f2 = extract_features(preprocess(inv))
    assert abs(f1["slant_deg"] - f2["slant_deg"]) < 5.0


def test_photo_augment_types(arial):
    rng = random.Random(9)
    from hwsim.synthesize import render_text
    ink = render_text(arial, "hello world\ntest line", 64,
                      WriterStyle(0.1, 1.0, 0, 1.0, 0.4))
    img = photo_augment(ink, rng)
    assert img.dtype == np.uint8
    assert img.ndim == 2
