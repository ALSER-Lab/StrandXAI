"""Minimal headroom pilot. DEVELOPMENT DATA ONLY.

The question is narrow and deliberately so: **do reliability features predict
held-out explanation error?** Not "do intervention responses correlate with
each other" — that is a different and much easier question, and answering it
would overstate the case for a new algorithm.

Protocol:
  * positions are split once, by fixed seed, into a scoring set S and a
    disjoint label set L;
  * the oracle intervenes only at L; every reliability feature is computed
    either globally or only at S;
  * explanation error is baseline-corrected average precision over L;
  * features are compared by paired risk-coverage with a cluster bootstrap
    over countries.

The Step 10B sealed test partition is never read.
"""

from __future__ import annotations

import numpy as np

from . import oracle as O


def occlusion_matrix(predict, seq: np.ndarray, positions: np.ndarray,
                     *, mode: str = "mask", n_code: int = 4) -> np.ndarray:
    """|prediction change| for each (isolate, position) under one intervention.

    ``mask`` sets the position to the N channel; ``sub`` replaces it with each
    alternate base and averages. Intervention *type* may overlap between the
    scoring and label roles — a mask is an occlusion — because the guarantee
    that matters is that the two roles use disjoint *positions*.
    """
    base = predict(seq)
    out = np.zeros((len(seq), len(positions)), dtype=np.float64)
    for j, p in enumerate(positions):
        if mode == "mask":
            alt = seq.copy()
            alt[:, p] = n_code
            out[:, j] = np.abs(predict(alt) - base)
        elif mode == "sub":
            acc = np.zeros(len(seq))
            orig = seq[:, p].copy()
            for b in range(4):
                alt = seq.copy()
                alt[:, p] = b
                d = np.abs(predict(alt) - base)
                acc += np.where(orig == b, 0.0, d)
            out[:, j] = acc / 3.0
        else:
            raise ValueError(mode)
    return out


def risk_coverage(reliability: np.ndarray, error: np.ndarray,
                  grid=np.arange(0.1, 1.01, 0.1)) -> dict:
    """Mean error among the most-reliable fraction, at each coverage."""
    order = np.argsort(-np.asarray(reliability))
    e = np.asarray(error)[order]
    n = len(e)
    risks = []
    for c in grid:
        k = max(1, int(round(c * n)))
        risks.append(float(e[:k].mean()))
    aurc = float(np.trapezoid(risks, grid) / (grid[-1] - grid[0]))
    return {"coverage": [float(c) for c in grid], "risk": risks, "aurc": aurc}


def cluster_bootstrap_aurc_difference(reliability_a, reliability_b, error,
                                      groups, *, n_boot: int = 1000,
                                      seed: int = 20260901) -> dict:
    """Paired difference in AURC, resampling whole clusters.

    Lower AURC is better, so a negative difference means A beats B.
    """
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    diffs = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([np.nonzero(groups == g)[0] for g in pick])
        a = risk_coverage(np.asarray(reliability_a)[idx], np.asarray(error)[idx])["aurc"]
        b = risk_coverage(np.asarray(reliability_b)[idx], np.asarray(error)[idx])["aurc"]
        diffs.append(a - b)
    d = np.array(diffs)
    obs = (risk_coverage(reliability_a, error)["aurc"]
           - risk_coverage(reliability_b, error)["aurc"])
    lo, hi = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
    return {"observed_aurc_difference": float(obs), "ci_lower": lo, "ci_upper": hi,
            "n_boot": int(len(d)), "excludes_zero": bool(lo > 0 or hi < 0),
            "n_clusters": int(len(uniq))}


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    den = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / den) if den else float("nan")


def effective_sample_size(groups: np.ndarray, within_cluster_corr: float = 1.0) -> dict:
    """Cluster-aware effective n.

    When labels are shared across observations within a cluster, the
    information is carried by the number of clusters, not the number of rows.
    Reporting the row count would overstate precision by the design effect.
    """
    groups = np.asarray(groups)
    n = len(groups)
    k = len(np.unique(groups))
    m = n / k if k else float("nan")
    design_effect = 1 + (m - 1) * within_cluster_corr
    return {"n_rows": int(n), "n_clusters": int(k), "mean_cluster_size": float(m),
            "assumed_intracluster_correlation": float(within_cluster_corr),
            "design_effect": float(design_effect),
            "effective_n": float(n / design_effect) if design_effect else float("nan")}
