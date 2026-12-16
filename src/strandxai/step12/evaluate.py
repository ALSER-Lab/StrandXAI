"""Prediction endpoints, strand discrepancy, and the paired diagnostic.

Every endpoint here was named in ``configs/step12_synthetic_foundation_models.json``
before any test prediction was scored. The threshold is fixed at 0.5 and is the
*same* for forward and RC inputs: it is never re-fitted per orientation, since
doing so would hide exactly the strand discrepancy the step is measuring.
"""

from __future__ import annotations

import numpy as np

from strandxai.step12.probe import _auroc

__all__ = [
    "prediction_endpoints",
    "strand_endpoints",
    "trivial_baseline",
    "paired_bootstrap_ci",
    "negative_kind",
    "bad_gap_of",
]

THRESHOLD = 0.5


def negative_kind(record) -> str | None:
    """Subtype of a negative, or ``None`` for a positive.

    ``generation['negative_kind']`` is present on BOTH members of a pair (it
    comes from the pair's shared dict), so on a positive it describes the
    partner, not the record. Returning None for positives prevents that trap
    from silently mislabelling a cohort.
    """
    if record.label == 1:
        return None
    return record.generation.get("negative_kind")


def bad_gap_of(record) -> int | None:
    """The actual gap of a ``bad_spacing`` negative.

    ``generation['gap']`` on a negative is the POSITIVE partner's valid gap,
    not the negative's bad gap, so it must never be used here. The real gap
    comes from the present motif spans.
    """
    a = record.generation.get("present_a_span")
    b = record.generation.get("present_b_span")
    if not a or not b:
        return None
    first, second = (a, b) if a[0] <= b[0] else (b, a)
    return int(second[0] - first[1])


def prediction_endpoints(labels, kinds, probabilities, threshold: float = THRESHOLD) -> dict:
    """The declared primary endpoints for one orientation of one system."""
    labels = np.asarray(labels).astype(int)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    kinds = np.asarray([k if k is not None else "positive" for k in kinds], dtype=object)
    predicted = probabilities >= threshold

    is_pos = labels == 1
    is_bad = kinds == "bad_spacing"

    recall = float(predicted[is_pos].mean()) if is_pos.any() else float("nan")
    rejection = float((~predicted[is_bad]).mean()) if is_bad.any() else float("nan")

    two_class = is_pos | is_bad
    out = {
        "n": int(len(labels)),
        "n_positive": int(is_pos.sum()),
        "n_bad_spacing": int(is_bad.sum()),
        "valid_positive_recall": recall,
        "invalid_gap_rejection": rejection,
        "balanced_accuracy_pos_vs_bad": float(np.mean([recall, rejection])),
        "auroc_pos_vs_bad": _auroc(labels[two_class], probabilities[two_class]),
        "auroc_overall": _auroc(labels, probabilities),
        "overall_accuracy": float((predicted == (labels == 1)).mean()),
        "predicted_positive_rate": float(predicted.mean()),
        "prob_min": float(probabilities.min()),
        "prob_max": float(probabilities.max()),
        "prob_sd": float(probabilities.std()),
        "constant_output": bool(probabilities.std() < 1e-12),
    }
    for kind in ("a_only", "b_only", "bad_spacing"):
        mask = kinds == kind
        out[f"accuracy_{kind}"] = (
            float((~predicted[mask]).mean()) if mask.any() else float("nan")
        )
        out[f"n_{kind}"] = int(mask.sum())
    return out


def strand_endpoints(prob_forward, prob_rc, threshold: float = THRESHOLD) -> dict:
    """Paired forward/RC discrepancy on the SAME records at a fixed threshold."""
    forward = np.asarray(prob_forward, dtype=np.float64)
    rc = np.asarray(prob_rc, dtype=np.float64)
    if forward.shape != rc.shape:
        raise ValueError("forward and RC predictions must be paired row-for-row")
    gap = np.abs(forward - rc)
    return {
        "paired_abs_prob_gap_mean": float(gap.mean()),
        "paired_abs_prob_gap_p95": float(np.percentile(gap, 95)),
        "paired_abs_prob_gap_max": float(gap.max()),
        "threshold_disagreement_rate": float(
            ((forward >= threshold) != (rc >= threshold)).mean()
        ),
        "predicted_positive_rate_forward": float((forward >= threshold).mean()),
        "predicted_positive_rate_rc": float((rc >= threshold).mean()),
        "constant_output_forward": bool(forward.std() < 1e-12),
        "constant_output_rc": bool(rc.std() < 1e-12),
    }


def trivial_baseline(labels, kinds, which: str) -> dict:
    """The all-negative / all-positive sanity baselines.

    all-negative must score perfect invalid-gap rejection and zero positive
    recall. A system that looks good on only one of the two endpoints is
    indistinguishable from this, which is why both are always reported.
    """
    labels = np.asarray(labels).astype(int)
    constant = 0.0 if which == "all_negative" else 1.0
    return prediction_endpoints(labels, kinds, np.full(len(labels), constant))


def paired_bootstrap_ci(
    values: np.ndarray,
    groups: np.ndarray,
    statistic=np.mean,
    *,
    n_bootstrap: int = 10000,
    seed: int = 1212,
    ci: float = 0.95,
) -> tuple[float, float, float]:
    """Percentile CI resampling GROUPS, so matched pairs move together.

    ``groups`` is the pair_id of each row. Resampling individual rows would
    break the matching between a positive and its own invalid partner and
    understate the uncertainty.
    """
    values = np.asarray(values, dtype=np.float64)
    groups = np.asarray(groups)
    unique = np.unique(groups)
    index_of = {g: np.flatnonzero(groups == g) for g in unique}
    rng = np.random.default_rng(seed)
    point = float(statistic(values))
    draws = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        picked = rng.choice(unique, size=len(unique), replace=True)
        rows = np.concatenate([index_of[g] for g in picked])
        draws[b] = statistic(values[rows])
    alpha = (1.0 - ci) / 2.0
    return point, float(np.quantile(draws, alpha)), float(np.quantile(draws, 1 - alpha))
