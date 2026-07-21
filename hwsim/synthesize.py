"""Render pseudo-writer handwriting samples and photo-like augmentation.

A *pseudo-writer* = a font + a persistent style (slant shear, width scale,
stroke thickness, baseline wobble amplitude). Different samples of the
same pseudo-writer share the style (with tiny natural jitter) but contain
different text, different rendering size and different photo degradation,
mimicking two photos of the same person's writing taken on different
occasions.
"""
import random
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .corpus import random_text
from .fonts import FontSpec

try:  # optional: proper Arabic shaping (presentation forms + visual order)
    import arabic_reshaper
    from bidi.algorithm import get_display
    _ARABIC_RESHAPER = arabic_reshaper.ArabicReshaper()
except ImportError:
    _ARABIC_RESHAPER = None


def shape_arabic(text: str) -> str:
    """Convert logical Arabic text to shaped visual-order text (per line)."""
    if _ARABIC_RESHAPER is None:
        return text
    return "\n".join(get_display(_ARABIC_RESHAPER.reshape(line))
                     for line in text.split("\n"))


@dataclass
class WriterStyle:
    shear: float          # tan(slant); + = top leans right
    scale_x: float        # horizontal stretch (胖瘦)
    thickness: int        # morphology delta at 64px render: -1..+2
    wobble_amp: float     # baseline wobble amplitude in px at 64px render
    line_spacing: float   # multiplier on line gap

    @classmethod
    def random(cls, rng: random.Random) -> "WriterStyle":
        return cls(
            shear=rng.uniform(-0.42, 0.42),
            scale_x=float(np.exp(rng.uniform(np.log(0.75), np.log(1.35)))),
            thickness=rng.choice([-1, 0, 0, 1, 2]),
            wobble_amp=rng.uniform(0.0, 2.2),
            line_spacing=rng.uniform(0.25, 0.55),
        )

    def jittered(self, rng: random.Random) -> "WriterStyle":
        """Natural intra-writer variation between writing occasions.

        Real writers drift day to day: a few degrees of slant, a slightly
        different pen (stroke weight), looser or tighter letters. Making
        these ranges realistic keeps the calibration honest — too little
        jitter would make same-writer detection artificially easy.
        """
        thickness = self.thickness
        if rng.random() < 0.3:                       # different pen today
            thickness = int(np.clip(thickness + rng.choice([-1, 1]), -1, 2))
        return WriterStyle(
            shear=self.shear + rng.uniform(-0.05, 0.05),
            scale_x=self.scale_x * rng.uniform(0.94, 1.06),
            thickness=thickness,
            wobble_amp=max(0.0, self.wobble_amp + rng.uniform(-0.4, 0.4)),
            line_spacing=self.line_spacing * rng.uniform(0.92, 1.08),
        )

    def differs_enough(self, other: "WriterStyle") -> bool:
        """Are two styles distinguishable enough to count as two writers?"""
        return (abs(self.shear - other.shear) > 0.18
                or abs(np.log(self.scale_x / other.scale_x)) > 0.18
                or abs(self.thickness - other.thickness) >= 2)


def render_text(spec: FontSpec, text: str, size: int,
                style: WriterStyle,
                rng: random.Random | None = None) -> np.ndarray:
    """Render text -> float32 ink map in [0,1] (1 = ink), white margin."""
    rng = rng or random
    font = ImageFont.truetype(spec.path, size=size, index=spec.index)
    lines = text.split("\n")
    spacing = int(size * style.line_spacing)
    tmp = Image.new("L", (8, 8), 0)
    d = ImageDraw.Draw(tmp)
    bbox = d.multiline_textbbox((0, 0), text, font=font, spacing=spacing)
    w = max(8, bbox[2] - bbox[0]) + size
    h = max(8, bbox[3] - bbox[1]) + size
    img = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(img)
    d.multiline_text((size // 2 - bbox[0], size // 2 - bbox[1]), text,
                     fill=255, font=font, spacing=spacing)
    ink = np.asarray(img, dtype=np.float32) / 255.0

    # --- persistent style transform ---
    # Image y grows downward, so x' = sx*x - shear*y makes positive shear
    # lean the TOP of letters to the right (italic-like slant).
    sx, shear = style.scale_x, style.shear
    h0, w0 = ink.shape
    M = np.array([[sx, -shear, 0.0],
                  [0.0, 1.0, 0.0]], dtype=np.float32)
    M[0, 2] = max(0.0, shear * h0) + 4
    new_w = int(w0 * sx + abs(shear) * h0 + 8)
    ink = cv2.warpAffine(ink, M, (new_w, h0), flags=cv2.INTER_LINEAR,
                         borderValue=0.0)

    # baseline wobble: sinusoidal vertical displacement along x
    if style.wobble_amp > 0.05:
        hh, ww = ink.shape
        xg, yg = np.meshgrid(np.arange(ww, dtype=np.float32),
                             np.arange(hh, dtype=np.float32))
        phase = rng.random() * 2 * np.pi
        wavelen = size * rng.uniform(3.0, 6.0)
        dy = style.wobble_amp * (size / 64.0) * np.sin(
            2 * np.pi * xg / wavelen + phase)
        ink = cv2.remap(ink, xg, yg - dy.astype(np.float32),
                        cv2.INTER_LINEAR, borderValue=0.0)

    # stroke thickness (scaled with render size)
    t = int(round(style.thickness * size / 64.0))
    if t != 0:
        k = np.ones((abs(t) + 1, abs(t) + 1), np.uint8)
        op = cv2.dilate if t > 0 else cv2.erode
        ink = op(ink, k)

    return np.clip(ink, 0.0, 1.0)


def photo_augment(ink: np.ndarray, rng: random.Random) -> np.ndarray:
    """Ink map -> photo-like grayscale uint8 (paper, lighting, noise)."""
    h, w = ink.shape

    # paper background with illumination gradient
    paper = rng.uniform(0.78, 0.97)
    gx = rng.uniform(-0.25, 0.25)
    gy = rng.uniform(-0.25, 0.25)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bg = paper * (1.0 + gx * (xx / w - 0.5) + gy * (yy / h - 0.5))

    # optional soft shadow band
    if rng.random() < 0.3:
        cx = rng.uniform(0, w)
        width = rng.uniform(0.2, 0.6) * w
        shadow = 1.0 - 0.25 * np.exp(-((xx - cx) ** 2) / (2 * width ** 2))
        bg *= shadow

    ink_dark = rng.uniform(0.05, 0.35)          # pen darkness
    img = bg * (1.0 - ink) + ink_dark * ink * bg / max(paper, 1e-3)

    # small rotation (photo not perfectly aligned)
    ang = rng.uniform(-2.5, 2.5)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                         borderValue=paper)

    # mild perspective
    if rng.random() < 0.5:
        d = 0.02 * min(h, w)
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = src + np.float32(
            [[rng.uniform(-d, d), rng.uniform(-d, d)] for _ in range(4)])
        P = cv2.getPerspectiveTransform(src, dst)
        img = cv2.warpPerspective(img, P, (w, h), flags=cv2.INTER_LINEAR,
                                  borderValue=paper)

    # blur + sensor noise
    sigma = rng.uniform(0.4, 1.1)
    img = cv2.GaussianBlur(img, (0, 0), sigma)
    img = img + np.random.default_rng(rng.randrange(1 << 30)).normal(
        0, rng.uniform(0.004, 0.02), img.shape)
    img8 = np.clip(img * 255, 0, 255).astype(np.uint8)

    # JPEG round-trip
    if rng.random() < 0.7:
        q = rng.randint(55, 92)
        ok, buf = cv2.imencode(".jpg", img8,
                               [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            img8 = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)

    return img8


def synthesize_sample(spec: FontSpec, script: str, style: WriterStyle,
                      rng: random.Random) -> np.ndarray:
    """One photo-like sample of this pseudo-writer writing new text."""
    size = rng.randint(48, 80)
    n_lines = rng.randint(3, 5)
    # Real Japanese mixes kanji with kana — use the mixed corpus when the
    # font actually covers kanji.
    corpus_script = script
    if script == "hiragana" and "cjk" in spec.scripts:
        corpus_script = "japanese"
    text = random_text(corpus_script, rng, n_lines=n_lines)
    if script == "arabic":
        text = shape_arabic(text)
    ink = render_text(spec, text, size, style.jittered(rng), rng)
    return photo_augment(ink, rng)
