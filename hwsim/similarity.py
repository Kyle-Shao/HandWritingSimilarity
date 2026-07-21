"""Distance computation between feature sets + calibrated score fusion.

Per-feature distances (chi-square for histograms, absolute difference for
scalars) are fused by a logistic regression trained on synthesized
same-writer / different-writer pairs (see calibrate.py). The output is
P(same writer) mapped to a 0-100 score, with a threshold picked at the
equal-error-rate point of a held-out validation split.
"""
import json
import os

import numpy as np

from .features import HIST_FEATURES, SCALAR_FEATURES

EPS = 1e-9

DEFAULT_CALIBRATION = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "calibration.json")


def chi2(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(0.5 * np.sum((a - b) ** 2 / (a + b + EPS)))


def feature_distances(fa: dict, fb: dict) -> dict[str, float]:
    """Per-feature distance dict, keys ordered hist... then scalar..."""
    d = {}
    for name in HIST_FEATURES:
        d[f"d_{name}"] = chi2(fa[name], fb[name])
    for name in SCALAR_FEATURES:
        d[f"d_{name}"] = abs(float(fa[name]) - float(fb[name]))
    return d


DISTANCE_KEYS = [f"d_{n}" for n in HIST_FEATURES] + \
                [f"d_{n}" for n in SCALAR_FEATURES]


def distance_vector(fa: dict, fb: dict) -> np.ndarray:
    d = feature_distances(fa, fb)
    return np.array([d[k] for k in DISTANCE_KEYS])


class Calibration:
    """Fusion model + decision threshold.

    The similarity score comes from a gradient-boosted trees model
    (data/fusion_gbm.pkl) when available; the logistic-regression weights
    are always kept in calibration.json as a fallback scorer and for the
    interpretable per-feature contribution breakdown.
    """

    def __init__(self, payload: dict, gbm=None):
        self.payload = payload
        self.keys = payload["distance_keys"]
        self.scaler_mean = np.array(payload["scaler_mean"])
        self.scaler_scale = np.array(payload["scaler_scale"])
        self.lr_coef = np.array(payload["lr_coef"])
        self.lr_intercept = float(payload["lr_intercept"])
        self.threshold_score = float(payload["threshold_score"])
        self.gray_zone = float(payload.get("gray_zone", 8.0))
        self.metrics = payload.get("metrics", {})
        self.gbm = gbm

    @classmethod
    def load(cls, path: str = DEFAULT_CALIBRATION) -> "Calibration":
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"未找到标定文件 {path}。请先运行:  python3 -m hwsim.calibrate")
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        gbm = None
        model_file = payload.get("gbm_model")
        if model_file:
            model_path = os.path.join(os.path.dirname(os.path.abspath(path)),
                                      model_file)
            if os.path.exists(model_path):
                import pickle
                try:
                    with open(model_path, "rb") as f:
                        gbm = pickle.load(f)
                except Exception:
                    gbm = None
        return cls(payload, gbm)

    def score(self, fa: dict, fb: dict) -> float:
        """0-100 similarity score (calibrated P(same writer) * 100)."""
        v = distance_vector(fa, fb)
        if self.gbm is not None:
            return float(100.0 * self.gbm.predict_proba(v[None, :])[0, 1])
        z = (v - self.scaler_mean) / np.maximum(self.scaler_scale, EPS)
        logit = float(z @ self.lr_coef + self.lr_intercept)
        prob = 1.0 / (1.0 + np.exp(-np.clip(logit, -30, 30)))
        return 100.0 * prob

    def verdict(self, score: float) -> str:
        """'same' / 'uncertain' / 'different'."""
        if score >= self.threshold_score + self.gray_zone:
            return "same"
        if score <= self.threshold_score - self.gray_zone:
            return "different"
        return "uncertain"

    def contribution(self, fa: dict, fb: dict) -> list[tuple[str, float, float]]:
        """Per-feature (name, distance, weighted logit contribution)."""
        v = distance_vector(fa, fb)
        z = (v - self.scaler_mean) / np.maximum(self.scaler_scale, EPS)
        contrib = z * self.lr_coef
        return [(k, float(v[i]), float(contrib[i]))
                for i, k in enumerate(self.keys)]
