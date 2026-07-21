# Handwriting Similarity — cross-script writer verification from photos

[中文文档 / Chinese version](README.zh-CN.md)

Given two photos of handwritten text, this tool outputs a 0–100 similarity
score of the *writing style* and a verdict on whether both were written by
the same person. It is **content-independent and script-independent**: the
two photos may contain completely different text, in Chinese, English,
French, Russian, Japanese, Korean, Arabic and more.

```
python3 compare.py photoA.jpg photoB.jpg
```

```
==============================================================
           手写字体相似度分析报告  (Handwriting Similarity Report)
==============================================================
  Similarity score:  97.0 / 100
  Decision threshold: 34.7 (gray zone ±8)
  Verdict:            ✅ most likely written by the same person
--------------------------------------------------------------
  Per-dimension comparison (writing style features):
    feature                photo A    photo B
    slant angle            +7.2°      +7.0°
    aspect ratio (log2)    -0.37      -0.34
    stroke width (rel.)     0.154      0.119
    blob width (cursiveness) 0.96      0.73
    ...
==============================================================
```

(The CLI report itself is in Chinese; use `--json` for a
language-neutral machine-readable result.)

## Install & run

```bash
# 1. Dependencies (Python >= 3.10)
python3 -m pip install opencv-python-headless numpy scipy scikit-learn \
                       pillow fonttools matplotlib arabic-reshaper python-bidi

# 2. (Optional, needed for recalibration) download open-license handwriting fonts
python3 scripts/download_fonts.py

# 3. (Optional) download real handwriting datasets (CVL/CERUG/Firemaker, ~1.4 GB)
python3 scripts/download_datasets.py

# 4. (Optional) recalibrate — a calibrated model ships in data/
python3 -m hwsim.calibrate --writers-per-script 32 --samples 4 --real --regen

# 5. Compare two photos
python3 compare.py A.jpg B.jpg              # report (Chinese)
python3 compare.py A.jpg B.jpg --json       # JSON output
python3 compare.py A.jpg B.jpg --debug-dir output/debug   # save binarized intermediates

# 6. Generate demo samples and try it out
python3 scripts/make_demo_samples.py
python3 compare.py samples/chinese_writer1_a.jpg samples/chinese_writer1_b.jpg

# 7. Unit tests
python3 -m pytest tests/ -q
```

## How it works

### 1. Preprocessing (`hwsim/preprocess.py`)

Photo → grayscale → **illumination flattening** (median-filter background
estimate removes shadows and side-lighting) → adaptive binarization
(Gaussian adaptive threshold with automatic ink-polarity detection, so
light-on-dark writing also works) → despeckling → cropping → **scale
normalization**: the median character height is estimated and rescaled to
48 px. All downstream features measure lengths in character-height units,
making them invariant to photo resolution and shooting distance.

### 2. Style features (`hwsim/features.py`)

Every feature captures *how* something is written, never *what* is
written — which is what makes the method work across scripts:

| Feature | Discriminating aspect |
|---|---|
| Slant angle (weighted circular mean of near-vertical stroke directions) + direction histogram | **slant** |
| Blob width, components per pen-path length, skeleton endpoint/junction densities | **cursive connectivity** |
| Connected-component aspect-ratio and extent distributions | **letter proportions (tall/short/wide/narrow)** |
| Stroke width via distance transform + skeleton, and its variation | pen/pressure habits |
| Hinge feature at two scales (joint histogram of the two contour-leg angles at each contour point; 78 + 136 dims) | micro-style: curvature, turns, pen lifts |
| Curvature histogram, black run-length histograms (h/v) | roundness, stroke rhythm |

The hinge feature (Bulacu & Schomaker) is the strongest classical
writer-identification feature and is script-insensitive.

### 3. Similarity fusion and threshold (`hwsim/similarity.py`, `hwsim/calibrate.py`)

- One distance per feature (chi-square for histograms, absolute difference
  for scalars) — 23 dimensions total.
- A **gradient-boosted trees** model (HistGradientBoosting) fuses the 23
  distances into P(same writer); score = probability × 100. A logistic
  regression is stored alongside as a fallback scorer and for the
  interpretable per-feature contribution breakdown.
- Training data = **synthetic pseudo-writers + three real datasets**:
  - Synthetic: each font × two clearly different persistent styles
    (slant, width, stroke weight, baseline wobble) acts as one "writer",
    rendering different text at different sizes with photo-like
    degradation (perspective, rotation, shadows, noise, JPEG) and
    realistic day-to-day drift (±3° slant, pen changes). 50% of negative
    pairs are hard negatives: same letterforms, different hand.
    6 scripts × 32 writers × 4 samples = 768 images.
  - Real: CVL (310 writers, 5–7 pages of different text each), CERUG-EN
    (105 writers), Firemaker (250 writers) — **665 real writers, 3005
    samples** (word-image datasets are reassembled into full pages using
    the original page coordinates embedded in the filenames).
  - Real training pairs are capped at 2× the synthetic pairs so neither
    domain dominates the fusion.
- Split is **stratified by typeface family / real writer** into
  train (55%) / val (15%) / eval (30%): the model is fitted on train, the
  threshold is placed at the equal-error-rate point on val, and metrics
  are reported on eval — families and writers never seen in calibration.
- A ±8 gray zone around the threshold yields an explicit "uncertain"
  verdict instead of a forced decision.
- Arabic is rendered with proper shaping via arabic-reshaper + python-bidi.

### 4. Results (held-out evaluation)

Eval families and writers never participated in training or threshold
selection:

| Evaluation subset | AUC | Accuracy @ threshold |
|---|---|---|
| **Real: CVL** (310 writers, full pages, EN/DE) | 0.997 | 96.6% |
| **Real: Firemaker** (250 writers, Dutch) | 0.977 | 92.7% |
| **Real: CERUG-EN** (105 writers, English) | 0.936 | 87.0% |
| Synthetic: Latin (EN/FR) | 0.966 | 88.6% |
| Synthetic: Cyrillic (RU) | 0.987 | 95.2% |
| Synthetic: Chinese | 0.964 | 91.7% |
| Synthetic: Japanese (kanji+kana) | 0.978 | 93.8% |
| Synthetic: Korean | 0.982 | 94.1% |
| Synthetic: Arabic | 0.942 | 86.4% |
| **Overall** | **0.987** | **94.7%** (EER 5.3%) |

Stability across 3 random split seeds: AUC 0.985–0.990, accuracy
93.8–95.6%. Hard negatives ("same letterforms, different hand") are
rejected at 92.2%. Decision threshold 34.7 (validation EER point), gray
zone ±8. For comparison, calibrating on synthetic fonts alone yields only
84.2% accuracy on real handwriting — mixing real data into training buys
roughly **+10 percentage points** in the real-photo setting. Score
distributions: `output/score_distributions.png`.

## Training data

Calibration data comes from three sources (the data itself is
git-ignored; scripts re-fetch everything):

1. **Real handwriting datasets** (`scripts/download_datasets.py`, from Zenodo):
   - [CVL database](https://zenodo.org/records/1492267): 310 writers,
     5–7 full handwritten pages each (CC-BY-NC-4.0, non-commercial
     research only);
   - [CERUG-EN & Firemaker](https://zenodo.org/records/13258163):
     word-level images of 105 + 250 writers (CC-BY-4.0); this project
     reassembles them into full pages using the original page coordinates
     embedded in the filenames.
2. **Open-license handwriting fonts** (`scripts/download_fonts.py`):
   33 OFL fonts from the Google Fonts repository (Ma Shan Zheng /
   Liu Jian Mao Cao / Zhi Mang Xing for Chinese, Yomogi / Klee One for
   Japanese, Nanum Pen Script for Korean, Marck Script / Neucha for
   Russian, Caveat / Patrick Hand for English & French, etc.).
3. **Local system fonts**: ~460 faces auto-scanned on macOS (including
   all faces inside .ttc collections), bucketed per script by Unicode
   coverage.

Registration-gated datasets (IAM, CASIA, KHATT, …) are not used. If you
obtain them, organize samples as "writer ID → image list" and plug them
into `hwsim/realdata.py`; the features and fusion stay unchanged.

## Limitations

- Calibration mixes real handwriting (Latin scripts) with synthetic
  pseudo-writers (other scripts). Open real datasets for non-Latin
  scripts are scarce, so real-world performance there may be somewhat
  below the synthetic numbers; treat gray-zone results with caution.
- The two photos should come from **different writing occasions /
  shots**; re-photographing the same sheet trivially scores high.
- Each photo should contain at least ~2 lines / 10 characters of writing;
  single-character comparison is unreliable.
- If the two photos use different scripts (e.g. Chinese vs Russian), the
  style features still compute, but the conclusion means little — the
  tool assumes same-script comparison.
- The output is a statistical similarity, **not a forensic handwriting
  examination**.

## Project layout

```
compare.py                  entry point: compare two photos
hwsim/
  preprocess.py             photo -> normalized binary ink
  features.py               23 cross-script style features (incl. 2-scale hinge)
  similarity.py             distances + GBM/LR fusion + threshold verdict
  fonts.py / corpus.py      font discovery / multilingual corpora
  synthesize.py             pseudo-writer rendering + photo augmentation
  realdata.py               real dataset loaders (CVL pages / word-image reassembly)
  eval_real.py              real-data feature extraction & standalone evaluation
  calibrate.py              synthetic+real training, EER thresholding
  cli.py                    report (Chinese) / JSON output
scripts/download_fonts.py   fetch open-license handwriting fonts (Google Fonts, OFL)
scripts/download_datasets.py fetch real handwriting datasets (Zenodo)
scripts/make_demo_samples.py generate demo image pairs
data/calibration.json       calibration (threshold, metrics, LR weights)
data/fusion_gbm.pkl         gradient-boosted fusion model (regenerable via calibrate)
tests/                      unit tests
```

Code is MIT-licensed; third-party font and dataset licenses are listed at
the end of `LICENSE`.
