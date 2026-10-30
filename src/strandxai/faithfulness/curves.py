"""Deletion and insertion curves, and the scalar metrics read off them.

**Response.** All primary metrics use the positive-class **logit**. The
probability is recorded as a supplementary column: these models are confident,
so a probability-based curve spends most of its range saturated and compresses
exactly the differences the experiment is trying to resolve.

**Schedule.** Both curves use the *same* step schedule for every method and
every operator, so a comparison varies only the thing under study. Steps are
dense over the first eight positions — the motif is eight long, so that is
where the interesting behaviour is — then coarse:

    0..8 individually, then 16, 32, 25 % L, 50 % L, 100 % L

deduplicated and sorted, which matters at 150 bp where 32 and 25 % collide.

**Normalisation.** Raw areas are not comparable across operators, because each
operator drives the sequence to a different endpoint: the fully-perturbed score
of an all-A sequence is not the fully-perturbed score of a zero-masked one.
Normalised variants divide by the operator's own dynamic range
``f(original) - f(fully perturbed)``. When that range is near zero the
normalised score is undefined rather than huge, and is returned as NaN with a
flag instead of being silently reported.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

__all__ = [
    "build_schedule",
    "curve_metrics",
    "deletion_order",
    "selection_masks",
]


def build_schedule(length: int, dense_through: int = 8) -> list[int]:
    """Position counts at which the curves are evaluated."""
    steps = list(range(0, dense_through + 1))
    steps += [16, 32]
    steps += [round(0.25 * length), round(0.50 * length), length]
    return sorted({s for s in steps if 0 <= s <= length})


def deletion_order(attribution: np.ndarray) -> np.ndarray:
    """Positions ordered by descending \\|attribution\\|, ties by index.

    Magnitude, not signed value: a strongly negative attribution is still a
    claim that the position matters. Ties break on ascending index, the same
    deterministic policy Step 3 used, so orderings are comparable across steps.
    """
    from strandxai.xai.localization import rank_order

    return rank_order(np.abs(np.asarray(attribution, dtype=np.float64)))


def selection_masks(order: np.ndarray, schedule: Sequence[int], length: int) -> np.ndarray:
    """``(len(schedule), L)`` boolean masks of the top-k positions.

    Nested by construction: step ``k+1``'s mask contains step ``k``'s.
    """
    masks = np.zeros((len(schedule), length), dtype=bool)
    for i, k in enumerate(schedule):
        if k:
            masks[i, order[:k]] = True
    return masks


def _auc(fractions: np.ndarray, values: np.ndarray) -> float:
    """Trapezoidal area against the *fraction of sequence* axis.

    Using the fraction rather than the raw count keeps 150 bp and 300 bp
    curves on the same x-scale.
    """
    return float(np.trapezoid(values, fractions))


def curve_metrics(
    deletion_scores: np.ndarray,
    insertion_scores: np.ndarray,
    schedule: Sequence[int],
    length: int,
    *,
    normalisation_floor: float = 1e-6,
) -> dict[str, float | bool]:
    """Scalar faithfulness metrics for one sequence, method and operator.

    ``deletion_scores[i]`` is the response after perturbing the top
    ``schedule[i]`` positions of the original; ``insertion_scores[i]`` is the
    response after restoring those same positions into the fully perturbed
    sequence. Both arrays are aligned with ``schedule`` and start at step 0.

    Definitions, written out because every one of them has several
    incompatible conventions in the literature:

    ``deletion_auc``
        Area under the deletion curve. **Lower is better**: a faithful
        explanation removes the evidence first and the score collapses early.
    ``insertion_auc``
        Area under the insertion curve. **Higher is better.**
    ``mean_drop_first_8``
        Mean fall in response over the first eight deleted positions,
        ``f(x) - f(x perturbed at top-k)`` averaged over ``k = 1..8``.
    ``comprehensiveness``
        ``f(x) - f(x with top-k removed)``, averaged over the schedule.
        Large means the top positions carried the evidence.
    ``sufficiency``
        ``f(x) - f(only top-k kept)``, averaged over the schedule, where
        everything *outside* the top-k is replaced by the operator. The
        reference input is therefore the fully perturbed sequence, stated
        explicitly because sufficiency is meaningless without naming it.
        Small means the top positions alone suffice.
    """
    schedule = np.asarray(schedule, dtype=np.float64)
    fractions = schedule / float(length)
    deletion_scores = np.asarray(deletion_scores, dtype=np.float64)
    insertion_scores = np.asarray(insertion_scores, dtype=np.float64)

    original = float(deletion_scores[0])
    fully_perturbed = float(deletion_scores[-1])
    dynamic_range = original - fully_perturbed
    normalisable = abs(dynamic_range) >= normalisation_floor

    dense = schedule <= 8
    drops = original - deletion_scores
    mean_drop_first_8 = float(drops[dense][1:].mean()) if dense.sum() > 1 else float("nan")

    # Insertion restores the top-k into the fully perturbed sequence, so
    # "only the top-k kept" is exactly the insertion curve.
    comprehensiveness = float(drops.mean())
    sufficiency = float((original - insertion_scores).mean())

    metrics: dict[str, float | bool] = {
        "response_original": original,
        "response_fully_perturbed": fully_perturbed,
        "dynamic_range": dynamic_range,
        "deletion_auc": _auc(fractions, deletion_scores),
        "insertion_auc": _auc(fractions, insertion_scores),
        "mean_drop_first_8": mean_drop_first_8,
        "comprehensiveness": comprehensiveness,
        "sufficiency": sufficiency,
        "normalisable": bool(normalisable),
    }
    if normalisable:
        scaled_deletion = (deletion_scores - fully_perturbed) / dynamic_range
        scaled_insertion = (insertion_scores - fully_perturbed) / dynamic_range
        metrics["deletion_auc_normalised"] = _auc(fractions, scaled_deletion)
        metrics["insertion_auc_normalised"] = _auc(fractions, scaled_insertion)
        metrics["comprehensiveness_normalised"] = comprehensiveness / dynamic_range
        metrics["sufficiency_normalised"] = sufficiency / dynamic_range
    else:
        for key in (
            "deletion_auc_normalised",
            "insertion_auc_normalised",
            "comprehensiveness_normalised",
            "sufficiency_normalised",
        ):
            metrics[key] = float("nan")
    return metrics
