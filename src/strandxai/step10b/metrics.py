"""Evaluation metrics for Step 10B.

Every headline number is reported with its threshold-free and
threshold-dependent companions, because prevalence differs between partitions
(development 0.277, test 0.394) and a single accuracy figure would hide that.
"""

from __future__ import annotations

import math

import numpy as np


def json_safe(obj):
    """Recursively replace NaN/Inf with None so output is valid JSON.

    ``json.dumps`` emits bare ``NaN``/``Infinity`` by default, which Python
    will read back but which RFC 8259 forbids: JavaScript ``JSON.parse``,
    ``jq`` and most strict parsers reject the file. Metrics are legitimately
    undefined sometimes (PPV with no predicted positives), so the value is
    kept as an explicit null rather than silently coerced to a number.
    """
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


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


# --- orientation agreement, marginal-aware -------------------------------

def orientation_agreement(p_forward: np.ndarray, p_reverse: np.ndarray,
                          y: np.ndarray | None = None, threshold: float = 0.5) -> dict:
    """Agreement between two orientations, compared against the RIGHT baseline.

    A universal 0.5 "chance agreement" is wrong whenever the two orientations
    have different marginal positive rates. The chance level under independent
    predictions with the observed marginals is

        p_f * p_r + (1 - p_f) * (1 - p_r)

    and Cohen's kappa normalises the observed agreement against exactly that.
    Reporting raw agreement against 0.5 can make a *degenerate* predictor look
    "worse than chance" when it is simply skewed: a model that answers
    positive for every reverse-complemented input has expected agreement equal
    to the forward positive rate, not 0.5.

    ``auroc_reverse`` is the statistic that separates the two failure modes.
    If the reverse-orientation ranking still discriminates, the collapse is a
    threshold/calibration effect; if it is at 0.5, the discriminative signal
    itself is gone.
    """
    fwd = (np.asarray(p_forward) >= threshold).astype(int)
    rev = (np.asarray(p_reverse) >= threshold).astype(int)
    n = len(fwd)
    p_f, p_r = float(fwd.mean()), float(rev.mean())
    observed = float((fwd == rev).mean())
    expected = p_f * p_r + (1 - p_f) * (1 - p_r)
    kappa = (observed - expected) / (1 - expected) if expected < 1 else float("nan")
    out = {
        "n": int(n),
        "threshold": float(threshold),
        "forward_positive_rate": p_f,
        "reverse_positive_rate": p_r,
        "observed_agreement": observed,
        "expected_agreement_under_marginals": float(expected),
        "cohens_kappa": float(kappa),
        "naive_chance_baseline": 0.5,
        "agreement_minus_naive": observed - 0.5,
        "agreement_minus_marginal_expectation": observed - float(expected),
        "mean_prob_forward": float(np.mean(p_forward)),
        "mean_prob_reverse": float(np.mean(p_reverse)),
        "mean_abs_prob_difference": float(np.mean(np.abs(np.asarray(p_forward)
                                                        - np.asarray(p_reverse)))),
        "reverse_prediction_collapsed": bool(min(p_r, 1 - p_r) < 0.01),
    }
    if y is not None:
        y = np.asarray(y).astype(int)
        out["auroc_forward"] = auroc(y, p_forward)
        out["auroc_reverse"] = auroc(y, p_reverse)
        out["auroc_lost_under_reverse"] = out["auroc_forward"] - out["auroc_reverse"]
    return out
