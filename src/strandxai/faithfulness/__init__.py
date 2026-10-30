"""Perturbation-based faithfulness evaluation for StrandXAI (Step 4).

Imports :mod:`strandxai.xai` first so the ROCm BLAS workaround is applied
before any GPU work, and so Step 3's attribution arrays and alignment algebra
are available to evaluate rather than recompute.
"""

from __future__ import annotations

import strandxai.xai  # noqa: F401  - applies the ROCm BLAS workaround on import

from strandxai.faithfulness.curves import (
    build_schedule,
    curve_metrics,
    deletion_order,
    selection_masks,
)
from strandxai.faithfulness.perturbations import (
    OPERATORS,
    PerturbationOperator,
    apply_replacement,
    build_replacement,
)
from strandxai.faithfulness.rankings import (
    kendall_tau_b,
    pairwise_reversal_rate,
    rank_methods,
    ranking_disagreement,
)
from strandxai.faithfulness.signal_background import (
    region_statistics,
    threshold_sensitivity,
)
from strandxai.faithfulness.validity import (
    MOTIF,
    count_motif_occurrences,
    decode,
    validity_metrics,
)

__all__ = [
    "MOTIF",
    "OPERATORS",
    "PerturbationOperator",
    "apply_replacement",
    "build_replacement",
    "build_schedule",
    "count_motif_occurrences",
    "curve_metrics",
    "decode",
    "deletion_order",
    "kendall_tau_b",
    "pairwise_reversal_rate",
    "rank_methods",
    "ranking_disagreement",
    "region_statistics",
    "selection_masks",
    "threshold_sensitivity",
    "validity_metrics",
]
