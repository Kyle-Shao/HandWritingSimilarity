"""hwsim — script-independent handwriting style similarity.

Compares the *writing style* of two photographed handwriting samples
(slant, cursive connectivity, letter proportions, stroke width, contour
style) and outputs a calibrated 0-100 similarity score plus a same-writer
verdict. Works across scripts: Latin, Cyrillic, CJK, Kana, Hangul, Arabic.
"""

__version__ = "1.0.0"
