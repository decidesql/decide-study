"""Calibration and discrimination metrics for decision-model probabilities."""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

EPS = 1e-6


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def ece(p: np.ndarray, y: np.ndarray, bins: int = 15, w: np.ndarray | None = None) -> float:
    """Expected calibration error with equal-mass bins (optionally weighted)."""
    if len(p) == 0:
        return float("nan")
    w = np.ones_like(p) if w is None else w
    order = np.argsort(p, kind="stable")
    p, y, w = p[order], y[order], w[order]
    cw = np.cumsum(w)
    edges = np.searchsorted(cw, np.linspace(0, cw[-1], bins + 1)[1:-1])
    total = 0.0
    for part in np.split(np.arange(len(p)), edges):
        if len(part) == 0:
            continue
        wp = w[part]
        total += wp.sum() * abs(np.average(p[part], weights=wp) - np.average(y[part], weights=wp))
    return total / w.sum()


def calibration_slope(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Intercept and slope of a logistic regression of y on logit(p); (0, 1) is perfect calibration."""
    if y.min() == y.max():
        return float("nan"), float("nan")
    m = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p).reshape(-1, 1), y)
    return float(m.intercept_[0]), float(m.coef_[0, 0])


def binary_summary(p: np.ndarray, y: np.ndarray, tau: float = 0.5) -> dict:
    p, y = np.asarray(p, float), np.asarray(y, int)
    pos = y.sum()
    out = {"n": len(y), "prevalence": y.mean(), "mean_p": p.mean(),
           "brier": float(np.mean((p - y) ** 2)),
           "logloss": float(-np.mean(y * np.log(np.clip(p, EPS, 1)) + (1 - y) * np.log(np.clip(1 - p, EPS, 1)))),
           "ece": ece(p, y),
           "auroc": float(roc_auc_score(y, p)) if 0 < pos < len(y) else float("nan"),
           "count_true": int(pos), "count_expected": float(p.sum()), "count_threshold": int((p >= tau).sum())}
    pred = p >= tau
    tp = int((pred & (y == 1)).sum())
    out["f1"] = 2 * tp / max(1, pred.sum() + pos)
    out["intercept"], out["slope"] = calibration_slope(p, y)
    if pos > 0:
        out["count_err_expected"] = abs(out["count_expected"] - pos) / pos
        out["count_err_threshold"] = abs(out["count_threshold"] - pos) / pos
    return out


# ------------------------------------------------------------------------------------------ recalibration


def _sample(p: np.ndarray, n: int, rng: np.random.Generator, stratified: bool) -> tuple[np.ndarray, np.ndarray]:
    """Indices of n labeled items and their inverse-inclusion weights. Stratified sampling draws equally from
    five quantile strata of p, so positives of rare predicates are seen."""
    N = len(p)
    if not stratified:
        idx = rng.choice(N, size=min(n, N), replace=False)
        return idx, np.full(len(idx), N / len(idx))
    strata = np.array_split(np.argsort(p, kind="stable"), 5)
    per = max(1, n // 5)
    idx, w = [], []
    for s in strata:
        take = rng.choice(s, size=min(per, len(s)), replace=False)
        idx.append(take)
        w.append(np.full(len(take), len(s) / len(take)))
    return np.concatenate(idx), np.concatenate(w)


def fit_map(p: np.ndarray, y: np.ndarray, idx: np.ndarray, w: np.ndarray, method: str) -> np.ndarray:
    """Recalibrated probabilities for all items, from a map fit on the labeled items idx with weights w."""
    ys, ps = y[idx], p[idx]
    if ys.min() == ys.max():  # one class only: shrink toward the weighted base rate
        return np.full(len(p), np.average(ys, weights=w))
    if method == "platt":
        m = LogisticRegression(C=1.0, max_iter=1000).fit(logit(ps).reshape(-1, 1), ys, sample_weight=w)
        return m.predict_proba(logit(p).reshape(-1, 1))[:, 1]
    iso = IsotonicRegression(y_min=EPS, y_max=1 - EPS, out_of_bounds="clip").fit(ps, ys, sample_weight=w)
    return iso.predict(p)


def recalibrate(p: np.ndarray, y: np.ndarray, n: int, method: str, rng: np.random.Generator,
                stratified: bool) -> tuple[np.ndarray, np.ndarray]:
    """Fit a recalibration map on n labeled items; return (held-out mask, recalibrated p for all items)."""
    idx, w = _sample(p, n, rng, stratified)
    held = np.ones(len(p), bool)
    held[idx] = False
    return held, fit_map(p, y, idx, w, method)


# ------------------------------------------------------------------------------------------ multiclass


def multiclass_summary(P: np.ndarray, y: np.ndarray, classes: list[str]) -> dict:
    """P: items x classes probabilities; y: gold class indices."""
    n, k = P.shape
    onehot = np.zeros_like(P)
    onehot[np.arange(n), y] = 1
    top = P.argmax(1)
    conf = P.max(1)
    true_counts = onehot.sum(0)
    exp_counts = P.sum(0)
    arg_counts = np.bincount(top, minlength=k)
    present = true_counts > 0
    return {"n": n, "classes": k, "accuracy": float((top == y).mean()),
            "nll": float(-np.mean(np.log(np.clip(P[np.arange(n), y], EPS, 1)))),
            "brier": float(np.mean(np.sum((P - onehot) ** 2, 1))),
            "top_ece": ece(conf, (top == y).astype(float)),
            "classwise_ece": float(np.mean([ece(P[:, c], onehot[:, c]) for c in range(k) if present[c]])),
            # total variation between true class counts and the estimated ones, as a share of n
            "count_tv_expected": float(np.abs(exp_counts - true_counts).sum() / (2 * n)),
            "count_tv_argmax": float(np.abs(arg_counts - true_counts).sum() / (2 * n))}
