"""Build a pseudo-writer pair dataset and calibrate the similarity fusion.

Writers = font x persistent style; every selected font gets TWO clearly
different styles, so every script contributes "same letterforms, different
hand" pairs. Positive pairs: two samples (different text, size, photo
conditions) of the same writer. Negative pairs (within the same script):
50% same-font different-style (hard negatives — letterform similarity must
not prove same authorship) and 50% different-font pairs.

Splits are by *typeface family* (Comic Sans and Comic Sans Bold can never
straddle a split): train -> fusion weights, val -> EER threshold,
eval -> reported metrics on families never seen during calibration.

Usage:  python3 -m hwsim.calibrate [--writers-per-script N] [--samples N]
"""
import argparse
import json
import os
import pickle
import random
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

from .features import extract_features
from .fonts import discover_fonts, fonts_for_script
from .preprocess import preprocess
from .similarity import DISTANCE_KEYS, distance_vector
from .synthesize import WriterStyle, synthesize_sample

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(ROOT, "output")

SCRIPTS = ["latin", "cyrillic", "cjk", "hiragana", "hangul", "arabic"]

# Fonts whose glyphs are handwriting-like get priority in the writer pool.
HANDWRITING_HINTS = [
    "caveat", "pacifico", "dancing", "indie", "vibes", "kalam", "patrick",
    "sacramento", "shadows", "gochi", "marck", "bad script", "neucha",
    "long cang", "liu jian", "zhi mang", "ma shan", "zcool", "yomogi",
    "kurenaido", "yuji", "klee", "hachi", "nanum pen", "gaegu", "melody",
    "dokdo", "gamja", "poor story", "bradley", "brush", "chalk", "marker",
    "noteworthy", "savoye", "snell", "comic", "hand",
]


def _writer_pool(specs, script, n_writers, rng, styles_per_font=2):
    """Pick fonts (handwriting-like first) and attach persistent styles.

    Deliberately assigns `styles_per_font` mutually-distinguishable styles
    to every chosen font, so each script yields same-font hard-negative
    writer pairs. One face per typeface family (avoids near-duplicate
    letterforms posing as distinct writers).
    """
    pool = fonts_for_script(specs, script)
    by_family: dict[str, list] = {}
    for s in pool:
        by_family.setdefault(s.family, []).append(s)
    pool = [v[0] for v in by_family.values()]
    hand = [s for s in pool if any(h in s.name.lower() for h in HANDWRITING_HINTS)]
    other = [s for s in pool if s not in hand]
    rng.shuffle(hand)
    rng.shuffle(other)
    ordered = hand + other
    if not ordered:
        return []
    n_fonts = min(len(ordered), max(1, round(n_writers / styles_per_font)))
    chosen = ordered[:n_fonts]
    writers = []
    for spec in chosen:
        styles: list[WriterStyle] = []
        attempts = 0
        while len(styles) < styles_per_font and attempts < 200:
            attempts += 1
            style = WriterStyle.random(rng)
            if all(style.differs_enough(p) for p in styles):
                styles.append(style)
                writers.append({
                    "font": spec, "style": style, "script": script,
                    "writer_id": f"{script}:{spec.key}:{len(styles)}"})
        if len(writers) >= n_writers:
            break
    return writers[:n_writers + styles_per_font - 1]


def _make_sample(task):
    """Worker: synthesize one sample and extract features."""
    writer, sample_idx, seed = task
    rng = random.Random(seed)
    try:
        img = synthesize_sample(writer["font"], writer["script"],
                                writer["style"], rng)
        feats = extract_features(preprocess(img))
        return (writer["writer_id"], writer["font"].key,
                writer["font"].family, writer["script"], feats)
    except Exception as e:
        return (writer["writer_id"], writer["font"].key,
                writer["font"].family, writer["script"],
                f"ERROR: {type(e).__name__}: {e}")


def build_dataset(writers_per_script=24, samples_per_writer=4, seed=1234,
                  jobs=None):
    rng = random.Random(seed)
    specs = discover_fonts()
    writers = []
    for sc in SCRIPTS:
        ws = _writer_pool(specs, sc, writers_per_script, rng)
        print(f"  {sc}: {len(ws)} writers "
              f"({len({w['font'].key for w in ws})} fonts)")
        writers.extend(ws)

    tasks = [(w, k, rng.randrange(1 << 30))
             for w in writers for k in range(samples_per_writer)]
    print(f"synthesizing {len(tasks)} samples ...")
    samples = []
    errors = 0
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        for i, res in enumerate(ex.map(_make_sample, tasks, chunksize=4)):
            wid, font_key, family, script, feats = res
            if isinstance(feats, str):
                errors += 1
                if errors <= 5:
                    print(f"  sample failed ({wid}): {feats}", file=sys.stderr)
                continue
            samples.append({"writer_id": wid, "font_key": font_key,
                            "family": family, "script": script,
                            "feats": feats})
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(tasks)}")
    print(f"done: {len(samples)} samples, {errors} failures")
    return samples


def build_pairs(samples, rng, neg_ratio=2.0):
    """Return (X, y, meta): distance vectors for same/diff-writer pairs.

    Negatives are same-script only, and split into two kinds:
      - hard: same font, different persistent style ("similar letterforms,
        different hand" — the forgery-like case), up to 50%;
      - easy: different fonts.
    meta rows are (script, writer_a, writer_b, kind).
    """
    by_writer: dict[str, list] = {}
    by_script: dict[str, list] = {}
    for s in samples:
        by_writer.setdefault(s["writer_id"], []).append(s)
        by_script.setdefault(s["script"], []).append(s)

    X, y, meta = [], [], []
    for wid, ss in by_writer.items():
        for i in range(len(ss)):
            for j in range(i + 1, len(ss)):
                X.append(distance_vector(ss[i]["feats"], ss[j]["feats"]))
                y.append(1)
                meta.append((ss[i]["script"], wid, wid, "same"))
    n_pos = len(X)
    n_neg_target = int(neg_ratio * n_pos)

    # enumerate candidate negative pairs per kind
    hard_pool, easy_pool = [], []
    for sc, ss in by_script.items():
        for i in range(len(ss)):
            for j in range(i + 1, len(ss)):
                a, b = ss[i], ss[j]
                if a["writer_id"] == b["writer_id"]:
                    continue
                if a["font_key"] == b["font_key"]:
                    hard_pool.append((sc, a, b, "hard_neg"))
                elif a["family"] != b["family"]:
                    easy_pool.append((sc, a, b, "easy_neg"))
    rng.shuffle(hard_pool)
    rng.shuffle(easy_pool)
    n_hard = min(len(hard_pool), n_neg_target // 2)
    n_easy = min(len(easy_pool), n_neg_target - n_hard)
    for sc, a, b, kind in hard_pool[:n_hard] + easy_pool[:n_easy]:
        X.append(distance_vector(a["feats"], b["feats"]))
        y.append(0)
        meta.append((sc, a["writer_id"], b["writer_id"], kind))
    return np.array(X), np.array(y), meta


def eer_threshold(y_true, scores):
    """Score threshold at the equal-error-rate point."""
    fpr, tpr, thr = roc_curve(y_true, scores)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fpr - fnr)))
    return float(thr[i]), float((fpr[i] + fnr[i]) / 2)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--writers-per-script", type=int, default=24)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--jobs", type=int, default=None)
    ap.add_argument("--cache", default=os.path.join(DATA_DIR, "calib_samples.pkl"))
    ap.add_argument("--regen", action="store_true",
                    help="ignore cached samples and re-synthesize")
    ap.add_argument("--real", action="store_true",
                    help="also mix in real handwriting datasets "
                         "(run scripts/download_datasets.py first)")
    ap.add_argument("--real-max-writers", type=int, default=None)
    ap.add_argument("--real-train-ratio", type=float, default=2.0,
                    help="cap real train pairs at RATIO x synthetic train "
                         "pairs so one domain cannot dominate the fusion")
    ap.add_argument("--split-seed", type=int, default=None,
                    help="seed for the train/val/eval family split only "
                         "(default: seed+1); lets you re-split without "
                         "re-synthesizing samples")
    args = ap.parse_args(argv)

    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = random.Random(args.split_seed if args.split_seed is not None
                        else args.seed + 1)

    params = {"writers_per_script": args.writers_per_script,
              "samples": args.samples, "seed": args.seed, "version": 3}
    cached = None
    if os.path.exists(args.cache) and not args.regen:
        with open(args.cache, "rb") as f:
            cached = pickle.load(f)
        if not (isinstance(cached, dict) and cached.get("params") == params):
            print("cache does not match current parameters; regenerating")
            cached = None
    if cached is not None:
        print(f"loading cached samples from {args.cache}")
        samples = cached["samples"]
    else:
        samples = build_dataset(args.writers_per_script, args.samples,
                                args.seed, args.jobs)
        with open(args.cache, "wb") as f:
            pickle.dump({"params": params, "samples": samples}, f)

    if args.real:
        from .eval_real import load_real_features
        real = load_real_features(args.real_max_writers, jobs=args.jobs)
        for s in real:
            samples.append({
                "writer_id": s["writer"],
                "font_key": f"real|{s['writer']}",
                "family": f"real|{s['writer']}",
                "script": f"real-{s['dataset']}",
                "feats": s["feats"],
            })
        n_real_writers = len({s["writer"] for s in real})
        print(f"mixed in {len(real)} real samples from "
              f"{n_real_writers} real writers")

    # ---- split by typeface family: train / val / eval ----
    # (real writers each form their own family, so a writer's samples can
    # never straddle splits either). The split is STRATIFIED by domain:
    # synthetic font families and real writers are split 55/15/30
    # independently, so both domains keep solid eval representation.
    eval_fams, val_fams = set(), set()
    all_fams = sorted({s["family"] for s in samples})
    for domain in (True, False):
        families = [f for f in all_fams if f.startswith("real|") == domain]
        if not families:
            continue
        rng.shuffle(families)
        n_eval = max(2, int(0.3 * len(families)))
        n_val = max(2, int(0.15 * len(families)))
        eval_fams.update(families[:n_eval])
        val_fams.update(families[n_eval:n_eval + n_val])
    train = [s for s in samples
             if s["family"] not in eval_fams and s["family"] not in val_fams]
    val = [s for s in samples if s["family"] in val_fams]
    eval_ = [s for s in samples if s["family"] in eval_fams]
    print(f"samples train/val/eval: {len(train)}/{len(val)}/{len(eval_)}  "
          f"families: {len(all_fams) - len(eval_fams) - len(val_fams)}"
          f"/{len(val_fams)}/{len(eval_fams)}")

    synth_train = [s for s in train if not s["script"].startswith("real-")]
    real_train = [s for s in train if s["script"].startswith("real-")]
    Xt, yt, meta_t = build_pairs(synth_train, rng)
    if real_train:
        Xr, yr, mr = build_pairs(real_train, rng)
        # stratified cap: keep the real domain from dominating the fit
        cap = int(args.real_train_ratio * len(yt))
        if len(yr) > cap:
            keep = []
            for label in (0, 1):
                idx = [i for i in range(len(yr)) if yr[i] == label]
                frac = len(idx) / len(yr)
                rng.shuffle(idx)
                keep.extend(idx[:int(cap * frac)])
            keep.sort()
            Xr, yr = Xr[keep], yr[keep]
            mr = [mr[i] for i in keep]
        Xt = np.vstack([Xt, Xr])
        yt = np.concatenate([yt, yr])
        meta_t = meta_t + mr
    Xv, yv, _ = build_pairs(val, rng)
    Xe, ye, meta_e = build_pairs(eval_, rng)
    n_hard_t = sum(1 for m in meta_t if m[3] == "hard_neg")
    n_real_t = sum(1 for m in meta_t if m[0].startswith("real-"))
    print(f"train pairs: {len(yt)} ({yt.sum()} same, {n_hard_t} hard-neg, "
          f"{n_real_t} real)  val: {len(yv)}  eval: {len(ye)}")

    # ---- fit fusion on train, threshold on val ----
    # LR: fallback scorer + interpretable per-feature weights.
    # GBM: main scorer (consistently better across split seeds).
    scaler = StandardScaler().fit(Xt)
    lr = LogisticRegression(max_iter=2000, C=1.0)
    lr.fit(scaler.transform(Xt), yt)
    gbm = HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.06, max_leaf_nodes=15,
        min_samples_leaf=40, l2_regularization=1.0,
        early_stopping=True, validation_fraction=0.15, random_state=0)
    gbm.fit(Xt, yt)

    def score(X):
        return 100.0 * gbm.predict_proba(X)[:, 1]

    sc_t, sc_v, sc_e = score(Xt), score(Xv), score(Xe)
    auc_t = roc_auc_score(yt, sc_t)
    thr, eer_v = eer_threshold(yv, sc_v)
    auc_e = roc_auc_score(ye, sc_e)
    acc_e = float(((sc_e >= thr) == (ye == 1)).mean())
    _, eer_e = eer_threshold(ye, sc_e)
    print(f"train AUC={auc_t:.4f}   val EER={eer_v:.3%} -> thr={thr:.1f}")
    print(f"eval (held-out families): AUC={auc_e:.4f} EER={eer_e:.3%} "
          f"acc@thr={acc_e:.3%}")

    # accuracy split by negative difficulty
    kinds_e = np.array([m[3] for m in meta_e])
    for kind in ("hard_neg", "easy_neg"):
        idx = kinds_e == kind
        if idx.sum() >= 10:
            acc = float((sc_e[idx] < thr).mean())
            print(f"  eval {kind}: rejection rate {acc:.3%} n={int(idx.sum())}")

    per_script = {}
    for sc in sorted({m[0] for m in meta_e}):
        idx = [i for i, m in enumerate(meta_e) if m[0] == sc]
        if len(idx) < 10 or len(set(ye[idx])) < 2:
            continue
        auc = roc_auc_score(ye[idx], sc_e[idx])
        acc = float(((sc_e[idx] >= thr) == (ye[idx] == 1)).mean())
        per_script[sc] = {"auc": round(auc, 4), "acc": round(acc, 4),
                          "n_pairs": len(idx)}
        print(f"  {sc:10s} AUC={auc:.4f} acc={acc:.3%} n={len(idx)}")

    gbm_file = "fusion_gbm.pkl"
    with open(os.path.join(DATA_DIR, gbm_file), "wb") as f:
        pickle.dump(gbm, f)

    payload = {
        "distance_keys": DISTANCE_KEYS,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "lr_coef": lr.coef_[0].tolist(),
        "lr_intercept": float(lr.intercept_[0]),
        "gbm_model": gbm_file,
        "threshold_score": round(thr, 2),
        "gray_zone": 8.0,
        "metrics": {
            "train_auc": round(auc_t, 4), "val_eer": round(eer_v, 4),
            "eval_auc": round(auc_e, 4), "eval_eer": round(eer_e, 4),
            "eval_acc": round(acc_e, 4), "per_script": per_script,
            "n_train_pairs": int(len(yt)), "n_eval_pairs": int(len(ye)),
        },
    }
    path = os.path.join(DATA_DIR, "calibration.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
    print(f"saved {path}")

    _plot(sc_t, yt, sc_e, ye, thr)
    return 0


def _plot(sc_c, yc, sc_e, ye, thr):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (s, y, title) in zip(axes, [(sc_c, yc, "Training pairs"),
                                        (sc_e, ye, "Held-out families")]):
        bins = np.linspace(0, 100, 41)
        ax.hist(s[y == 0], bins=bins, alpha=0.6, label="different writer",
                density=True)
        ax.hist(s[y == 1], bins=bins, alpha=0.6, label="same writer",
                density=True)
        ax.axvline(thr, color="k", ls="--", label=f"threshold {thr:.0f}")
        ax.set_xlabel("similarity score")
        ax.set_title(title)
        ax.legend()
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "score_distributions.png")
    fig.savefig(out, dpi=130)
    print(f"saved {out}")


if __name__ == "__main__":
    sys.exit(main())
