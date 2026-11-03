"""The model-faithfulness oracle, formalised.

What this measures, stated once so it cannot drift: **whether a model relies
on a position**, established by intervening at that position and observing the
model's output. It is a property of the model, not of biology. It is never
evidence that a position is biologically causal, and must never be described
as biological correctness.

Three things the first design left undefined, all handled here:

*Zero-positive isolates.* Average precision is undefined when an isolate has no
positive label in the evaluation set. Such isolates are NOT EVALUABLE and are
reported in their own denominator rather than scored as 0 or 1.

*Class-prevalence dependence of AP.* Average precision rises with the positive
rate, so raw AP is not comparable between isolates with different numbers of
reliant positions. The reported quantity is **AP minus the per-isolate random
baseline** (which equals that isolate's positive rate), so an uninformative
explanation scores 0 regardless of prevalence.

*Threshold choice.* ``tau`` is a quantile of the reliance distribution computed
on **training units only**, and results are reported across several quantiles
rather than at one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PositionSplit:
    """Disjoint scoring and label position sets.

    Position disjointness is the *structural* guarantee: a scoring feature may
    never evaluate the model on an input that differs from the original only
    at label positions. Intervention *type* overlap (a mask is an occlusion)
    is harmless once the positions are disjoint, which is why the earlier
    type-based family ban was both incoherent and unnecessary.
    """
    scoring: np.ndarray
    label: np.ndarray

    def __post_init__(self):
        if np.intersect1d(self.scoring, self.label).size:
            raise ValueError("scoring and label position sets overlap")


def split_positions(n_positions: int, *, seed: int, n_scoring: int,
                    n_label: int, region: tuple[int, int] | None = None) -> PositionSplit:
    rng = np.random.default_rng(seed)
    lo, hi = region if region else (0, n_positions)
    pool = rng.permutation(np.arange(lo, hi))
    if n_scoring + n_label > pool.size:
        raise ValueError("not enough positions for the requested split")
    return PositionSplit(scoring=np.sort(pool[:n_scoring]),
                         label=np.sort(pool[n_scoring:n_scoring + n_label]))


def average_precision(labels: np.ndarray, scores: np.ndarray, *,
                      seed: int = 0) -> float:
    """AP with no interpolation. NaN when there is no positive label.

    Ties are broken by a seeded random permutation rather than by index. With
    index tie-breaking an explanation that scores every position identically
    would inherit the label ordering and appear informative; with random
    tie-breaking it scores the prevalence, which is what "uninformative"
    should mean.
    """
    labels = np.asarray(labels).astype(int)
    if labels.sum() == 0:
        return float("nan")
    rng = np.random.default_rng(seed)
    jitter = rng.permutation(len(labels))
    order = np.lexsort((jitter, -np.asarray(scores, dtype=float)))
    y = labels[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, len(y) + 1)
    return float((precision * y).sum() / y.sum())


def random_ap_baseline(labels: np.ndarray, *, n_draws: int = 64, seed: int = 0) -> float:
    """Expected AP of a random ranking for this exact label vector.

    Subtracting the prevalence is not sufficient: average precision under a
    random ranking has a positive finite-sample bias that grows as the number
    of evaluated positions shrinks, so a prevalence-corrected score would
    reward an uninformative explanation. Estimating the baseline empirically
    for the isolate's own label vector removes that bias.
    """
    labels = np.asarray(labels).astype(int)
    if labels.sum() == 0:
        return float("nan")
    rng = np.random.default_rng(seed)
    aps = [average_precision(labels, rng.random(len(labels)), seed=int(rng.integers(1 << 30)))
           for _ in range(n_draws)]
    return float(np.mean(aps))


def explanation_error(labels: np.ndarray, attribution: np.ndarray, *,
                      seed: int = 0, n_draws: int = 64) -> dict:
    """Baseline-corrected explanation error for one isolate.

    ``skill = ap - random_ap_baseline`` is 0 in expectation for an
    uninformative explanation and 1 - baseline for a perfect one, regardless
    of the isolate's positive rate. ``error = -skill`` so that larger is
    worse.
    """
    labels = np.asarray(labels).astype(int)
    n, pos = len(labels), int(labels.sum())
    if n == 0 or pos == 0 or pos == n:
        return {"evaluable": False, "n": n, "n_positive": pos,
                "reason": "no positive label" if pos == 0 else
                          ("all positions positive" if pos == n else "empty")}
    ap = average_precision(labels, attribution, seed=seed)
    base = random_ap_baseline(labels, n_draws=n_draws, seed=seed + 1)
    prev = pos / n
    return {"evaluable": True, "n": n, "n_positive": pos, "prevalence": prev,
            "ap": ap, "random_ap_baseline": base, "skill": ap - base,
            "error": -(ap - base)}


def reliance_threshold(train_reliance: np.ndarray, quantile: float) -> float:
    """tau from TRAINING units only."""
    return float(np.quantile(np.asarray(train_reliance), quantile))


def label_from_reliance(reliance: np.ndarray, tau: float, *,
                        noise_sd: np.ndarray | None = None,
                        sd_multiple: float = 2.0):
    """Binary reliance labels, with a NOT EVALUABLE mask.

    Positions whose reliance is within ``sd_multiple`` standard deviations of
    zero cannot be distinguished from no effect and are masked out rather than
    labelled 0.
    """
    reliance = np.asarray(reliance, dtype=float)
    labels = (reliance > tau).astype(int)
    if noise_sd is None:
        return labels, np.ones_like(labels, dtype=bool)
    evaluable = reliance > sd_multiple * np.asarray(noise_sd, dtype=float)
    return labels, evaluable
