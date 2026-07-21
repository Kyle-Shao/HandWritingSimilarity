"""Evaluate (and cache features for) REAL handwriting writer pairs.

Loads CVL page images and CERUG/Firemaker reconstructed pages, extracts
style features (cached to data/real_features.pkl), builds same-writer /
different-writer pairs per dataset and scores them with the current
calibration.

Usage:  python3 -m hwsim.eval_real [--max-writers N] [--regen]
"""
import argparse
import os
import pickle
import random
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.metrics import roc_auc_score

from .calibrate import DATA_DIR, eer_threshold
from .features import extract_features
from .preprocess import preprocess
from .realdata import load_cvl, materialize, word_sample_descriptors
from .similarity import Calibration, distance_vector

CACHE = os.path.join(DATA_DIR, "real_features.pkl")


def _extract(desc):
    try:
        img = materialize(desc)
        if img is None:
            return None
        feats = extract_features(preprocess(img))
        return {"dataset": desc["dataset"], "writer": desc["writer"],
                "sample_id": desc["sample_id"], "feats": feats}
    except Exception as e:
        return {"dataset": desc["dataset"], "writer": desc["writer"],
                "sample_id": desc["sample_id"],
                "error": f"{type(e).__name__}: {e}"}


def load_real_features(max_writers=None, regen=False, jobs=None,
                       cache=CACHE, verbose=True):
    key_params = {"max_writers": max_writers, "version": 3}
    if os.path.exists(cache) and not regen:
        with open(cache, "rb") as f:
            payload = pickle.load(f)
        if payload.get("params") == key_params:
            if verbose:
                print(f"loaded {len(payload['samples'])} cached real samples")
            return payload["samples"]
    descs = word_sample_descriptors(max_writers) + load_cvl(max_writers)
    if not descs:
        print("no real datasets found under datasets/ — run "
              "scripts/download_datasets.py first", file=sys.stderr)
        return []
    if verbose:
        print(f"extracting features for {len(descs)} real samples ...")
    samples, errors = [], 0
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        for i, res in enumerate(ex.map(_extract, descs, chunksize=2)):
            if res is None or "error" in res:
                errors += 1
                if errors <= 5 and res:
                    print(f"  failed {res['sample_id']}: {res['error']}",
                          file=sys.stderr)
                continue
            samples.append(res)
            if verbose and (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(descs)}")
    if verbose:
        print(f"done: {len(samples)} samples, {errors} failures")
    with open(cache, "wb") as f:
        pickle.dump({"params": key_params, "samples": samples}, f)
    return samples


def build_real_pairs(samples, rng, neg_ratio=2.0, cross_dataset=False):
    """(X, y, meta) with meta = (dataset, writer_a, writer_b)."""
    by_writer, by_dataset = {}, {}
    for s in samples:
        by_writer.setdefault(s["writer"], []).append(s)
        by_dataset.setdefault(s["dataset"], []).append(s)
    X, y, meta = [], [], []
    for wid, ss in by_writer.items():
        for i in range(len(ss)):
            for j in range(i + 1, len(ss)):
                X.append(distance_vector(ss[i]["feats"], ss[j]["feats"]))
                y.append(1)
                meta.append((ss[i]["dataset"], wid, wid))
    n_neg = int(neg_ratio * len(X))
    pools = [samples] if cross_dataset else list(by_dataset.values())
    seen = set()
    attempts = 0
    while sum(1 for v in y if v == 0) < n_neg and attempts < n_neg * 60:
        attempts += 1
        pool = pools[rng.randrange(len(pools))]
        a, b = rng.sample(pool, 2)
        if a["writer"] == b["writer"]:
            continue
        k = tuple(sorted((a["sample_id"], b["sample_id"])))
        if k in seen:
            continue
        seen.add(k)
        X.append(distance_vector(a["feats"], b["feats"]))
        y.append(0)
        meta.append((a["dataset"], a["writer"], b["writer"]))
    return np.array(X), np.array(y), meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-writers", type=int, default=None)
    ap.add_argument("--regen", action="store_true")
    ap.add_argument("--jobs", type=int, default=None)
    args = ap.parse_args(argv)

    samples = load_real_features(args.max_writers, args.regen, args.jobs)
    if not samples:
        return 1
    rng = random.Random(7)
    X, y, meta = build_real_pairs(samples, rng)
    cal = Calibration.load()
    if len(cal.scaler_mean) != X.shape[1]:
        print("calibration feature count does not match current features — "
              "re-run:  python3 -m hwsim.calibrate --real --regen",
              file=sys.stderr)
        return 0
    z = (X - cal.scaler_mean) / np.maximum(cal.scaler_scale, 1e-9)
    logit = z @ cal.lr_coef + cal.lr_intercept
    scores = 100.0 / (1.0 + np.exp(-np.clip(logit, -30, 30)))

    print(f"\n=== real-data performance with current calibration "
          f"(thr={cal.threshold_score}) ===")
    datasets = sorted({m[0] for m in meta})
    for ds in datasets + ["ALL"]:
        idx = np.array([m[0] == ds or ds == "ALL" for m in meta])
        yy, ss = y[idx], scores[idx]
        if len(set(yy)) < 2:
            continue
        auc = roc_auc_score(yy, ss)
        _, eer = eer_threshold(yy, ss)
        acc = float(((ss >= cal.threshold_score) == (yy == 1)).mean())
        far = float((ss[yy == 0] >= cal.threshold_score).mean())
        frr = float((ss[yy == 1] < cal.threshold_score).mean())
        print(f"  {ds:10s} AUC={auc:.4f} EER={eer:.3%} acc@thr={acc:.3%} "
              f"FAR={far:.3%} FRR={frr:.3%} n={int(idx.sum())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
