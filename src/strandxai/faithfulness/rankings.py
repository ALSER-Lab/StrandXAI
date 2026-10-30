"""Experiment C — do evaluators rank XAI methods differently?

The question is narrow and the design has to match it: **only the perturbation
operator varies.** Same model, same sequences, same attribution maps, same
ranking policy, same step schedule, same evaluation budget. If the ordering of
methods changes, the operator is the only thing that could have changed it.

Three reference rankings sit alongside the real methods:

``random``
    A fixed-seed random attribution map. A faithfulness metric that cannot
    separate real explanations from this is not measuring explanation quality.
``reversed``
    The negated magnitude of a real map, so the *least* attributed positions
    are deleted first. Should score worse than random if the metric is
    directional at all.
``oracle_motif``
    Ranks the eight known motif positions first. This is the optimum *for the
    synthetic label rule*, not a guarantee of optimal faithfulness to the
    trained CNN — the network may genuinely rely on something else, which is
    the distinction ``docs/experiment_protocol.md`` §8 insists on.
"""

from __future__ import annotations

from itertools import combinations
from typing import Sequence

import numpy as np

__all__ = [
    "kendall_tau_b",
    "pairwise_reversal_rate",
    "rank_methods",
    "ranking_disagreement",
]


def rank_methods(
    scores: dict[str, float], *, higher_is_better: bool
) -> dict[str, float]:
    """Competition-style ranks (1 = best), ties sharing their average rank."""
    names = sorted(scores)
    values = np.array([scores[n] for n in names], dtype=np.float64)
    if not higher_is_better:
        values = -values
    order = np.argsort(-values, kind="stable")
    ranks = np.empty(len(names), dtype=np.float64)
    ranks[order] = np.arange(1, len(names) + 1, dtype=np.float64)
    # Average the ranks of tied scores so a tie cannot masquerade as a reversal.
    sorted_values = values[order]
    start = 0
    for end in range(1, len(names) + 1):
        if end == len(names) or sorted_values[end] != sorted_values[start]:
            if end - start > 1:
                ranks[order[start:end]] = ranks[order[start:end]].mean()
            start = end
    return dict(zip(names, ranks))


def kendall_tau_b(a: Sequence[float], b: Sequence[float]) -> float:
    """Kendall tau-b, with the tie correction (no SciPy in this environment)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    n = a.size
    if n < 2:
        return float("nan")
    concordant = discordant = ties_a = ties_b = 0
    for i, j in combinations(range(n), 2):
        da = a[i] - a[j]
        db = b[i] - b[j]
        product = da * db
        if da == 0 and db == 0:
            ties_a += 1
            ties_b += 1
        elif da == 0:
            ties_a += 1
        elif db == 0:
            ties_b += 1
        elif product > 0:
            concordant += 1
        else:
            discordant += 1
    pairs = n * (n - 1) / 2
    denominator = np.sqrt((pairs - ties_a) * (pairs - ties_b))
    if denominator <= 0:
        return float("nan")
    return float((concordant - discordant) / denominator)


def pairwise_reversal_rate(
    ranks_a: dict[str, float], ranks_b: dict[str, float]
) -> tuple[float, int, int]:
    """Fraction of method pairs whose relative order flips between evaluators.

    Pairs tied under either evaluator are excluded from both numerator and
    denominator: a tie is an absence of ordering, not a reversal.
    """
    names = sorted(set(ranks_a) & set(ranks_b))
    reversals = comparable = 0
    for first, second in combinations(names, 2):
        da = ranks_a[first] - ranks_a[second]
        db = ranks_b[first] - ranks_b[second]
        if da == 0 or db == 0:
            continue
        comparable += 1
        if da * db < 0:
            reversals += 1
    rate = reversals / comparable if comparable else float("nan")
    return rate, reversals, comparable


def ranking_disagreement(
    rankings: dict[str, dict[str, float]]
) -> list[dict[str, object]]:
    """All pairwise comparisons between evaluators' method rankings.

    ``rankings`` maps evaluator name -> {method: rank}.
    """
    from strandxai.xai.consistency import spearman_correlation

    out: list[dict[str, object]] = []
    evaluators = sorted(rankings)
    for first, second in combinations(evaluators, 2):
        shared = sorted(set(rankings[first]) & set(rankings[second]))
        a = [rankings[first][m] for m in shared]
        b = [rankings[second][m] for m in shared]
        rate, reversals, comparable = pairwise_reversal_rate(
            rankings[first], rankings[second]
        )
        out.append(
            {
                "evaluator_a": first,
                "evaluator_b": second,
                "n_methods": len(shared),
                "spearman": spearman_correlation(np.array(a), np.array(b)),
                "kendall_tau_b": kendall_tau_b(a, b),
                "pairwise_reversal_rate": rate,
                "n_reversals": reversals,
                "n_comparable_pairs": comparable,
            }
        )
    return out
