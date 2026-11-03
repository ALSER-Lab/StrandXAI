"""Evaluation metrics for Step 10B.

Every headline number is reported with its threshold-free and
threshold-dependent companions, because prevalence differs between partitions
(development 0.277, test 0.394) and a single accuracy figure would hide that.
"""

from __future__ import annotations

import numpy as np


def auroc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y).astype(int)
    if y.min() == y.max():
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), dtype=float)
    sp = p[order]
    i = 0
    while i < len(sp):
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auprc(y: np.ndarray, p: np.ndarray) -> float:
    """Average precision (step-wise, no interpolation)."""
    y = np.asarray(y).astype(int)
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-p, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys)
    precision = tp / np.arange(1, len(ys) + 1)
    return float((precision * ys).sum() / ys.sum())


def at_threshold(y: np.ndarray, p: np.ndarray, t: float) -> dict:
    yhat = (p >= t).astype(int)
    y = np.asarray(y).astype(int)
    tp = int(((yhat == 1) & (y == 1)).sum())
    tn = int(((yhat == 0) & (y == 0)).sum())
    fp = int(((yhat == 1) & (y == 0)).sum())
    fn = int(((yhat == 0) & (y == 1)).sum())
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    ppv = tp / (tp + fp) if tp + fp else float("nan")
    npv = tn / (tn + fn) if tn + fn else float("nan")
    return {
        "threshold": float(t), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "sensitivity": sens, "specificity": spec,
        "balanced_accuracy": (sens + spec) / 2 if np.isfinite(sens) and np.isfinite(spec) else float("nan"),
        "ppv": ppv, "npv": npv,
        "accuracy": (tp + tn) / max(1, len(y)),
    }


def calibration(y: np.ndarray, p: np.ndarray, bins: int = 10) -> dict:
    """Expected calibration error plus the reliability table."""
    y = np.asarray(y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    table, ece, brier = [], 0.0, float(np.mean((p - y) ** 2))
    for b in range(bins):
        lo, hi = edges[b], edges[b + 1]
        m = (p >= lo) & (p < hi if b < bins - 1 else p <= hi)
        if not m.any():
            continue
        conf, obs, w = float(p[m].mean()), float(y[m].mean()), int(m.sum())
        ece += w / len(y) * abs(conf - obs)
        table.append({"bin": b, "lo": float(lo), "hi": float(hi), "n": w,
                      "mean_predicted": conf, "observed_rate": obs})
    return {"expected_calibration_error": float(ece), "brier_score": brier,
            "reliability": table}


def summarise(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict:
    y = np.asarray(y).astype(int)
    out = {
        "n": int(len(y)), "n_resistant": int(y.sum()),
        "prevalence": float(y.mean()) if len(y) else float("nan"),
        "auroc": auroc(y, p), "auprc": auprc(y, p),
    }
    out.update(at_threshold(y, p, threshold))
    out["calibration"] = calibration(y, p)
    return out


def bootstrap_difference(y: np.ndarray, pa: np.ndarray, pb: np.ndarray,
                         groups: np.ndarray, *, metric=auroc, n_boot: int = 1000,
                         seed: int = 20260901) -> dict:
    """Paired bootstrap of a metric difference, clustered by group.

    Resampling is clustered by country, matching the partition unit, so a few
    large countries cannot dominate the interval. Paired on shared isolates:
    overlapping marginal intervals are the wrong test here (Step 4/5).
    """
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    diffs = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([np.nonzero(groups == g)[0] for g in pick])
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        diffs.append(metric(yy, pa[idx]) - metric(yy, pb[idx]))
    if not diffs:
        return {"n_boot": 0}
    d = np.array(diffs)
    return {
        "observed_difference": float(metric(y, pa) - metric(y, pb)),
        "ci_lower": float(np.percentile(d, 2.5)),
        "ci_upper": float(np.percentile(d, 97.5)),
        "n_boot": len(d),
        "excludes_zero": bool(np.percentile(d, 2.5) > 0 or np.percentile(d, 97.5) < 0),
    }
