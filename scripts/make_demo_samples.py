"""Generate demo photo pairs into samples/ for trying out compare.py.

Creates, per script: two photos by the same pseudo-writer (different text)
and one photo by a different pseudo-writer.

Usage:  python3 scripts/make_demo_samples.py
"""
import os
import random
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hwsim.fonts import discover_fonts, fonts_for_script  # noqa: E402
from hwsim.synthesize import WriterStyle, synthesize_sample  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST = os.path.join(ROOT, "samples")

DEMOS = {
    "chinese": ("cjk", "Ma Shan Zheng", "Liu Jian Mao Cao"),
    "english": ("latin", "Caveat", "Bradley Hand"),
    "russian": ("cyrillic", "Marck Script", "Neucha"),
    "japanese": ("hiragana", "Yomogi", "Klee One"),
    "korean": ("hangul", "Nanum Pen Script", "Gaegu"),
}


def main():
    os.makedirs(DEST, exist_ok=True)
    rng = random.Random(20260721)
    specs = discover_fonts()
    for label, (script, font_a, font_b) in DEMOS.items():
        pool = fonts_for_script(specs, script)
        fa = next((s for s in pool if font_a.lower() in s.name.lower()), pool[0])
        fb = next((s for s in pool if font_b.lower() in s.name.lower()), pool[-1])
        style_a = WriterStyle.random(rng)
        style_b = WriterStyle.random(rng)
        while not style_b.differs_enough(style_a):
            style_b = WriterStyle.random(rng)
        # writer1 writes twice (different text), writer2 writes once
        for name, spec, style in [
            (f"{label}_writer1_a.jpg", fa, style_a),
            (f"{label}_writer1_b.jpg", fa, style_a),
            (f"{label}_writer2.jpg", fb, style_b),
        ]:
            img = synthesize_sample(spec, script, style, rng)
            cv2.imwrite(os.path.join(DEST, name), img,
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"{label}: writer1={fa.name}  writer2={fb.name}")
    print(f"\nsamples saved to {DEST}")
    print("try:  python3 compare.py samples/chinese_writer1_a.jpg "
          "samples/chinese_writer1_b.jpg")


if __name__ == "__main__":
    main()
