"""Experiment A — does an attribution map find the planted motif?

These metrics compare an explanation against the *label-generating* ground
truth from Step 1: the 8 positions the motif occupies. They say nothing about
model faithfulness, which is a Step 4 question — a model may legitimately rely
on something other than the planted motif, and ``docs/experiment_protocol.md``
§8 spells out why the two must not be conflated.

Every metric here is defined on **positive** sequences only. A negative's mask
is all zeros (its label follows from an absence), so precision, recall and
average precision are undefined there rather than zero.

**Tie-breaking.** Attribution maps have ties, notably exact zeros away from the
signal. Positions are ordered by descending score with ties broken by ascending
position index — deterministic, and independent of input order.

**Random references.** With a motif of 8 positions in 150 bp, a *random*
ranking already scores ``8/150 = 0.053`` precision@8. Reporting a localization
number without that reference invites reading low prevalence as skill, so every
metric here has a closed-form random expectation beside it.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "attribution_mass_fraction",
    "average_precision",
    "first_hit_rank",
    "localization_metrics",
    "precision_at_k",
    "random_reference",
    "rank_order",
    "recall_at_k",
]


def rank_order(scores: np.ndarray) -> np.ndarray:
    """Positions sorted by descending score, ties broken by ascending index."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1:
        raise ValueError("expected a 1-D score vector")
    # lexsort reads keys last-to-first: primary -score, secondary index.
    return np.lexsort((np.arange(scores.size), -scores))


def precision_at_k(scores: np.ndarray, mask: np.ndarray, k: int) -> float:
    """Fraction of the top-``k`` positions that lie inside the motif."""
    order = rank_order(scores)[:k]
    return float(np.asarray(mask)[order].sum() / k)


def recall_at_k(scores: np.ndarray, mask: np.ndarray, k: int) -> float:
    """Fraction of motif positions recovered in the top ``k``.

    With ``k`` equal to the motif width — the default everywhere in Step 3 —
    this is numerically identical to :func:`precision_at_k`. Both are reported
    because that identity is a property of the choice of ``k``, not of the
    attribution, and it stops holding the moment ``k`` changes.
    """
    mask = np.asarray(mask)
    positives = int(mask.sum())
    if positives == 0:
        return float("nan")
    order = rank_order(scores)[:k]
    return float(mask[order].sum() / positives)


def average_precision(scores: np.ndarray, mask: np.ndarray) -> float:
    """Nucleotide-level average precision (AUPRC) over the ranked positions."""
    mask = np.asarray(mask)
    positives = int(mask.sum())
    if positives == 0:
        return float("nan")
    hits = mask[rank_order(scores)]
    cumulative = np.cumsum(hits)
    precision = cumulative / np.arange(1, hits.size + 1)
    return float((precision * hits).sum() / positives)


def attribution_mass_fraction(scores: np.ndarray, mask: np.ndarray) -> float:
    """Share of total absolute attribution falling inside the motif."""
    magnitude = np.abs(np.asarray(scores, dtype=np.float64))
    total = magnitude.sum()
    if total <= 0:
        return float("nan")
    return float(magnitude[np.asarray(mask) > 0].sum() / total)


def first_hit_rank(scores: np.ndarray, mask: np.ndarray) -> float:
    """1-based rank of the highest-ranked motif position."""
    mask = np.asarray(mask)
    if mask.sum() == 0:
        return float("nan")
    hits = mask[rank_order(scores)]
    return float(int(np.argmax(hits > 0)) + 1)


def random_reference(length: int, motif_width: int, k: int) -> dict[str, float]:
    """Closed-form expectations for a uniformly random ranking.

    Derivations, with ``m`` motif positions among ``L``:

    - ``precision@k``: each of the ``k`` slots is a motif position with
      probability ``m/L``, so the expected fraction is ``m/L``.
    - ``recall@k``: expected hits ``k*m/L`` over ``m`` positives gives ``k/L``.
    - ``average_precision``: for a random ranking AP concentrates at the
      prevalence, ``m/L``.
    - ``mass_fraction``: attribution magnitude is independent of the mask, so
      the expected share is the positional share ``m/L``.
    - ``first_hit_rank``: the expected minimum rank of ``m`` marked items in a
      random permutation of ``L`` is ``(L + 1) / (m + 1)``.
    """
    prevalence = motif_width / length
    return {
        "precision_at_k": prevalence,
        "recall_at_k": k / length,
        "average_precision": prevalence,
        "mass_fraction": prevalence,
        "first_hit_rank": (length + 1) / (motif_width + 1),
    }


def localization_metrics(
    scores: np.ndarray, mask: np.ndarray, *, k: int = 8
) -> dict[str, float]:
    """All Experiment A metrics for one nucleotide-level map.

    ``scores`` is ranked by magnitude: localization asks *where the model
    looked*, and a strongly negative attribution is still attention paid to
    that position.
    """
    mask = np.asarray(mask)
    magnitude = np.abs(np.asarray(scores, dtype=np.float64))
    if mask.sum() == 0:
        return {
            "precision_at_k": float("nan"),
            "recall_at_k": float("nan"),
            "average_precision": float("nan"),
            "mass_fraction": float("nan"),
            "first_hit_rank": float("nan"),
            "evaluable": False,
        }
    return {
        "precision_at_k": precision_at_k(magnitude, mask, k),
        "recall_at_k": recall_at_k(magnitude, mask, k),
        "average_precision": average_precision(magnitude, mask),
        "mass_fraction": attribution_mass_fraction(magnitude, mask),
        "first_hit_rank": first_hit_rank(magnitude, mask),
        "evaluable": True,
    }
