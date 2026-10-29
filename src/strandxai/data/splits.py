"""Pair-level train/validation/test assignment.

Splitting happens at the level of matched pairs, never individual sequences: a
positive and its composition-matched negative share a background, so putting
them in different splits would leak the background across the split boundary.
"""

from __future__ import annotations

import numpy as np

SPLIT_NAMES = ("train", "val", "test")


def split_sizes(n_pairs: int, fractions: tuple[float, float, float]) -> dict[str, int]:
    """Integer pair counts per split that sum exactly to ``n_pairs``."""
    if n_pairs < len(SPLIT_NAMES):
        raise ValueError(f"need at least {len(SPLIT_NAMES)} pairs, got {n_pairs}")
    if len(fractions) != len(SPLIT_NAMES):
        raise ValueError(f"expected {len(SPLIT_NAMES)} fractions, got {len(fractions)}")
    if any(f <= 0 for f in fractions):
        raise ValueError(f"fractions must be positive, got {fractions}")
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError(f"fractions must sum to 1, got {sum(fractions)}")

    counts = {name: int(n_pairs * frac) for name, frac in zip(SPLIT_NAMES, fractions)}
    # Hand any rounding remainder to train, the largest split.
    counts["train"] += n_pairs - sum(counts.values())
    if min(counts.values()) < 1:
        raise ValueError(f"split {counts} leaves an empty split for {n_pairs} pairs")
    return counts


def assign_pair_splits(
    rng: np.random.Generator, pair_ids: list[str], fractions: tuple[float, float, float]
) -> dict[str, str]:
    """Map every pair id to exactly one split name, shuffled by ``rng``."""
    counts = split_sizes(len(pair_ids), fractions)
    order = rng.permutation(len(pair_ids))
    assignment: dict[str, str] = {}
    cursor = 0
    for name in SPLIT_NAMES:
        for idx in order[cursor : cursor + counts[name]]:
            assignment[pair_ids[int(idx)]] = name
        cursor += counts[name]
    return assignment
