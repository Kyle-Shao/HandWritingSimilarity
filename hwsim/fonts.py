"""Discover usable fonts (local system + downloaded) per script."""
import glob
import logging
import os
from dataclasses import dataclass, field

from fontTools.ttLib import TTCollection, TTFont

logging.getLogger("fontTools").setLevel(logging.ERROR)

SCRIPT_PROBES = {
    "latin": "abcdefgABCDEéèçàâü",     # English + French coverage
    "cyrillic": "абвгджзийклмноё",
    "cjk": "永和平书写字体验中国的一是了我不人在他",
    "hiragana": "あいうえおかきくけこさしすせそ",
    "hangul": "한글손글씨체가나다라마바사아자",
    "arabic": "ابتثجحخدذرزسشصض",
}

FONT_DIRS = [
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "fonts", "downloaded"),
    "/System/Library/Fonts",
    "/System/Library/Fonts/Supplemental",
    "/Library/Fonts",
    os.path.expanduser("~/Library/Fonts"),
]

# Symbol/UI/legacy fonts that pass cmap probes but render poorly or are
# not representative of writing.
BLOCKLIST_SUBSTR = [
    "lastresort", "braille", "emoji", "symbols", "webdings", "wingdings",
    "hoefler text ornaments", "bodoni ornaments", "zapf dingbats",
    "gb18030 bitmap", "keyboard", "sf compact", "sf ns", "aqua kana",
    "cjk symbols",
]


# Style/weight words stripped when grouping faces into typeface families,
# so e.g. "Comic Sans MS Bold" and "Comic Sans MS" share one family and
# never straddle a calibration/evaluation split.
_STYLE_WORDS = {
    "regular", "bold", "italic", "oblique", "light", "thin", "black",
    "medium", "semibold", "demibold", "heavy", "ultralight", "condensed",
    "narrow", "extended", "wide", "book", "roman", "plain", "mt", "ms",
    "pro", "pron", "std", "w0", "w1", "w2", "w3", "w4",
    "w5", "w6", "w7", "w8", "w9",
}


def family_key(name: str) -> str:
    words = [w for w in name.lower().replace("-", " ").split()
             if w not in _STYLE_WORDS]
    return " ".join(words) or name.lower()


@dataclass
class FontSpec:
    path: str
    index: int            # face index inside .ttc collections
    name: str
    scripts: list[str] = field(default_factory=list)

    @property
    def key(self) -> str:
        return f"{os.path.basename(self.path)}#{self.index}"

    @property
    def family(self) -> str:
        return family_key(self.name)


def _coverage(cmap: dict, text: str) -> float:
    return sum(1 for ch in text if ord(ch) in cmap) / len(text)


def discover_fonts(min_cov: float = 0.95) -> list[FontSpec]:
    specs: list[FontSpec] = []
    seen_names = set()
    for d in FONT_DIRS:
        if not os.path.isdir(d):
            continue
        for path in sorted(glob.glob(os.path.join(d, "*"))):
            if not path.lower().endswith((".ttf", ".otf", ".ttc")):
                continue
            coll = None
            try:
                if path.lower().endswith(".ttc"):
                    coll = TTCollection(path, lazy=True)
                    fonts = list(coll.fonts)
                else:
                    fonts = [TTFont(path, lazy=True)]
            except Exception:
                continue
            probed = []
            for idx, tt in enumerate(fonts):
                # NB: do not close individual .ttc faces here — they share
                # one reader, and closing face 0 breaks all later faces.
                try:
                    name = tt["name"].getDebugName(4) or os.path.basename(path)
                    cmap = dict(tt.getBestCmap() or {})
                except Exception:
                    continue
                probed.append((idx, name, cmap))
            if coll is not None:
                try:
                    coll.close()
                except Exception:
                    pass
            else:
                for tt in fonts:
                    tt.close()
            for idx, name, cmap in probed:
                low = name.lower()
                if any(b in low for b in BLOCKLIST_SUBSTR):
                    continue
                if name in seen_names:
                    continue
                scripts = [s for s, probe in SCRIPT_PROBES.items()
                           if _coverage(cmap, probe) >= min_cov]
                if not scripts:
                    continue
                seen_names.add(name)
                specs.append(FontSpec(path=path, index=idx, name=name,
                                      scripts=scripts))
    return specs


def fonts_for_script(specs: list[FontSpec], script: str) -> list[FontSpec]:
    return [s for s in specs if script in s.scripts]
