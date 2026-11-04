"""Step 11b - Olson 2014 GB1 pairwise-epistasis low-rank test.

Canonical implementations of the matrix operations used by the analysis scripts in
``analysis/step11b/``. Kept here so they are importable and covered by tests rather
than duplicated per script.
"""

from .matrices import (
    MonotoneG,
    additive_fit,
    double_center,
    hard_impute,
    pava,
    rank_at,
    ranks_at,
)

__all__ = [
    "MonotoneG",
    "additive_fit",
    "double_center",
    "hard_impute",
    "pava",
    "rank_at",
    "ranks_at",
]
