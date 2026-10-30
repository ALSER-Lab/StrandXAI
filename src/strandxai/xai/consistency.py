"""Experiment B — comparing an explanation with its reverse-complement twin.

All comparisons happen after the RC map has been pulled back into forward
coordinates by :mod:`strandxai.xai.alignment`, so index ``i`` means the same
nucleotide in both maps.

**Degenerate maps are reported, not hidden.** A constant attribution map — all
zeros is the common case, from a saturated or dead unit — has zero variance, so
Spearman and cosine similarity are genuinely undefined, not zero and not one.
Returning a silent NaN would let those sequences vanish from a mean and quietly
bias every aggregate. Each comparison therefore carries a ``degenerate`` flag
and the counts are reported alongside the metrics.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "cosine_similarity",
    "rc_consistency_metrics",
    "spearman_correlation",
    "top_k_overlap",
]


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Ranks with ties averaged — the tie correction Spearman requires."""
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="stable")
    ranks = np.empty(values.size, dtype=np.float64)
    ranks[order] = np.arange(1, values.size + 1, dtype=np.float64)
    # Average the ranks within each run of equal values.
    sorted_values = values[order]
    start = 0
    for end in range(1, values.size + 1):
        if end == values.size or sorted_values[end] != sorted_values[start]:
            if end - start > 1:
                ranks[order[start:end]] = ranks[order[start:end]].mean()
            start = end
    return ranks


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a_centred = a - a.mean()
    b_centred = b - b.mean()
    denominator = np.sqrt((a_centred**2).sum() * (b_centred**2).sum())
    if denominator <= 0:
        return float("nan")
    return float((a_centred * b_centred).sum() / denominator)


def spearman_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rho via Pearson on average ranks (no SciPy in this env)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    if a.size < 2:
        return float("nan")
    return _pearson(_average_ranks(a), _average_ranks(b))


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Uncentred cosine similarity; NaN if either vector is all zeros."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator <= 0:
        return float("nan")
    return float(np.dot(a, b) / denominator)


def top_k_overlap(a: np.ndarray, b: np.ndarray, k: int = 8) -> float:
    """Fraction of the top-``k`` positions by magnitude shared by both maps.

    Uses the same deterministic tie-break as Experiment A.
    """
    from strandxai.xai.localization import rank_order

    top_a = set(rank_order(np.abs(a))[:k].tolist())
    top_b = set(rank_order(np.abs(b))[:k].tolist())
    return len(top_a & top_b) / k


def _is_constant(values: np.ndarray) -> bool:
    values = np.asarray(values, dtype=np.float64)
    return bool(values.size == 0 or np.allclose(values, values.flat[0]))


def rc_consistency_metrics(
    forward: np.ndarray, aligned_rc: np.ndarray, *, k: int = 8
) -> dict[str, float | bool]:
    """Compare a forward map with its aligned reverse-complement map.

    ``aligned_rc`` must already be in forward coordinates.
    """
    forward = np.asarray(forward, dtype=np.float64).ravel()
    aligned_rc = np.asarray(aligned_rc, dtype=np.float64).ravel()
    if forward.shape != aligned_rc.shape:
        raise ValueError(f"shape mismatch: {forward.shape} vs {aligned_rc.shape}")

    degenerate = _is_constant(forward) or _is_constant(aligned_rc)
    difference = np.abs(forward - aligned_rc)
    scale = max(np.abs(forward).max(), np.abs(aligned_rc).max())
    return {
        "spearman": float("nan") if degenerate else spearman_correlation(forward, aligned_rc),
        "cosine": float("nan") if degenerate else cosine_similarity(forward, aligned_rc),
        "top_k_overlap": top_k_overlap(forward, aligned_rc, k=k),
        "mean_abs_difference": float(difference.mean()),
        "max_abs_difference": float(difference.max()),
        # Scale-free companion: raw differences are not comparable across
        # methods whose attributions live on different scales.
        "normalised_mean_abs_difference": (
            float("nan") if scale <= 0 else float(difference.mean() / scale)
        ),
        "degenerate": degenerate,
    }
