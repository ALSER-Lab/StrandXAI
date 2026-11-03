"""Analysis helpers for the Step 10D independent audit.

The first pilot's decisive statistic was the correlation between *mean
reliance on scoring positions* and *mean reliance on label positions*. That is
not the quantity the benchmark turns on. Whether a reliability score predicts
**explanation error** is a different question, and the first pilot's own
numbers answered it differently: occlusion-on-S was not better than a random
ranking at two of three thresholds despite that correlation being 0.94.

This module supplies what the audit needs: direction-agnostic scoring,
empirical intracluster correlation instead of an assumed 1.0, partial
correlation against a global-sensitivity probe, and position-level
NOT-EVALUABLE accounting.
"""

from __future__ import annotations

import numpy as np

from .pilot import risk_coverage, spearman


def best_oriented(feature: np.ndarray, error: np.ndarray) -> dict:
    """Evaluate a score in both directions and keep the better orientation.

    A reliability score has no intrinsic sign: "high means reliable" is a
    convention. Reporting only one orientation can make an informative feature
    look worse than random, which is what happened to occlusion-on-S in the
    first pilot.
    """
    out = {}
    for sign, name in ((+1.0, "as_is"), (-1.0, "negated")):
        rc = risk_coverage(sign * np.asarray(feature), error)
        out[name] = {"aurc": rc["aurc"], "risk_at_50": rc["risk"][4],
                     "risk_at_80": rc["risk"][7]}
    better = min(out, key=lambda k: out[k]["aurc"])
    return {"orientations": out, "chosen": better,
            "aurc": out[better]["aurc"],
            "spearman_with_error": spearman(feature, error)}


def intracluster_correlation(values: np.ndarray, groups: np.ndarray) -> dict:
    """One-way ANOVA estimate of ICC, instead of assuming 1.0.

    The first audit computed an effective sample size assuming labels were
    perfectly shared within a cluster (ICC = 1), which collapses 464 rows to 3.
    For a per-isolate outcome that assumption is wrong and needlessly
    pessimistic; the ICC must be estimated.
    """
    values = np.asarray(values, dtype=float)
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    k = len(uniq)
    n = len(values)
    if k < 2 or n <= k:
        return {"icc": float("nan"), "n_clusters": int(k), "n": int(n)}
    grand = values.mean()
    sizes = np.array([(groups == g).sum() for g in uniq], dtype=float)
    means = np.array([values[groups == g].mean() for g in uniq])
    ss_between = float((sizes * (means - grand) ** 2).sum())
    ss_within = float(sum(((values[groups == g] - means[i]) ** 2).sum()
                          for i, g in enumerate(uniq)))
    ms_between = ss_between / (k - 1)
    ms_within = ss_within / (n - k) if n > k else float("nan")
    m0 = (n - (sizes ** 2).sum() / n) / (k - 1)
    icc = (ms_between - ms_within) / (ms_between + (m0 - 1) * ms_within) \
        if (ms_between + (m0 - 1) * ms_within) != 0 else float("nan")
    icc = float(max(0.0, min(1.0, icc))) if np.isfinite(icc) else float("nan")
    mean_size = n / k
    design_effect = 1 + (mean_size - 1) * icc if np.isfinite(icc) else float("nan")
    return {"icc": icc, "n": int(n), "n_clusters": int(k),
            "mean_cluster_size": float(mean_size),
            "design_effect": float(design_effect),
            "effective_n": float(n / design_effect) if design_effect else float("nan")}


def partial_spearman(a: np.ndarray, b: np.ndarray, control: np.ndarray) -> float:
    """Spearman correlation of a and b after removing a control variable.

    Used to ask whether reliance on S and on L are related beyond both being
    driven by a per-isolate global prediction sensitivity.
    """
    def rank(x):
        x = np.asarray(x, dtype=float)
        return np.argsort(np.argsort(x)).astype(float)

    ra, rb, rc = rank(a), rank(b), rank(control)

    def resid(y, x):
        x = np.column_stack([np.ones_like(x), x])
        beta, *_ = np.linalg.lstsq(x, y, rcond=None)
        return y - x @ beta

    return spearman(resid(ra, rc), resid(rb, rc))


def evaluable_mask(reliance: np.ndarray, noise_sd: np.ndarray,
                   sd_multiple: float = 2.0) -> np.ndarray:
    """Position-level NOT EVALUABLE: reliance indistinguishable from zero."""
    return np.asarray(reliance) > sd_multiple * np.asarray(noise_sd)


def error_spread(errors: np.ndarray) -> dict:
    """Is there enough variation in explanation quality to rank at all?

    A selective-prediction benchmark needs spread in the target. If every
    explanation is equally good, no reliability score can separate them and a
    null result says nothing about the score.
    """
    e = np.asarray(errors, dtype=float)
    return {"n": int(len(e)), "mean": float(e.mean()), "sd": float(e.std()),
            "iqr": float(np.percentile(e, 75) - np.percentile(e, 25)),
            "range": [float(e.min()), float(e.max())],
            "coefficient_of_variation": float(e.std() / abs(e.mean()))
            if e.mean() else float("nan")}
