"""Experiment E — is the Step 3 inconsistency a background artefact?

Step 3 found whole-map Spearman of 0.17–0.41 between an explanation and its
reverse-complement twin, while top-8 overlap for mutagenesis was 1.000. The
proposed mechanism was that rank correlation over the full sequence is
dominated by background positions whose attributions are ~0 and whose ordering
is therefore numerical noise.

That is a *mechanism claim*, and it is testable: partition each map into the
eight known motif positions and the background, and compute the same
statistics in each region. If the mechanism holds, agreement should be high on
the motif, near zero on the background, and the whole-map number should track
the background because the background is 95–97 % of the positions.

**Thresholds are swept, not chosen.** Picking one low-attribution cutoff and
reporting the result it gives would be the same error the project is
documenting. A grid of magnitude quantiles is reported so the reader sees how
the conclusion moves with the cutoff.
"""

from __future__ import annotations

import numpy as np

__all__ = ["DEFAULT_QUANTILES", "region_statistics", "threshold_sensitivity"]

#: Keep positions whose magnitude is at or above this quantile of the map.
DEFAULT_QUANTILES = (0.0, 0.5, 0.75, 0.90, 0.95, 0.99)


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    from strandxai.xai.consistency import spearman_correlation

    if a.size < 2:
        return float("nan")
    if np.allclose(a, a.flat[0]) or np.allclose(b, b.flat[0]):
        return float("nan")
    return spearman_correlation(a, b)


def region_statistics(
    forward: np.ndarray, aligned_rc: np.ndarray, motif_mask: np.ndarray, *, k: int = 8
) -> dict[str, float]:
    """Agreement and magnitude within motif, background and whole sequence."""
    from strandxai.xai.consistency import cosine_similarity, top_k_overlap

    forward = np.asarray(forward, dtype=np.float64)
    aligned_rc = np.asarray(aligned_rc, dtype=np.float64)
    motif = np.asarray(motif_mask) > 0
    background = ~motif

    out: dict[str, float] = {
        "n_motif": int(motif.sum()),
        "n_background": int(background.sum()),
        "mean_abs_motif": float(np.abs(forward[motif]).mean()) if motif.any() else float("nan"),
        "mean_abs_background": float(np.abs(forward[background]).mean()),
        "whole_spearman": _safe_spearman(forward, aligned_rc),
        "whole_cosine": cosine_similarity(forward, aligned_rc),
        "whole_top_k_overlap": top_k_overlap(forward, aligned_rc, k=k),
    }
    out["magnitude_ratio_motif_to_background"] = (
        out["mean_abs_motif"] / out["mean_abs_background"]
        if out["mean_abs_background"] > 0
        else float("nan")
    )
    out["motif_spearman"] = _safe_spearman(forward[motif], aligned_rc[motif])
    out["background_spearman"] = _safe_spearman(
        forward[background], aligned_rc[background]
    )
    out["motif_cosine"] = (
        cosine_similarity(forward[motif], aligned_rc[motif]) if motif.any() else float("nan")
    )
    out["background_cosine"] = cosine_similarity(
        forward[background], aligned_rc[background]
    )
    return out


def threshold_sensitivity(
    forward: np.ndarray,
    aligned_rc: np.ndarray,
    *,
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
) -> list[dict[str, float]]:
    """Spearman as progressively more low-magnitude positions are dropped.

    A position is kept when the larger of its two magnitudes reaches the
    quantile, so the filter does not itself favour one orientation.
    """
    forward = np.asarray(forward, dtype=np.float64)
    aligned_rc = np.asarray(aligned_rc, dtype=np.float64)
    magnitude = np.maximum(np.abs(forward), np.abs(aligned_rc))
    rows = []
    for quantile in quantiles:
        cutoff = np.quantile(magnitude, quantile) if quantile > 0 else -np.inf
        keep = magnitude >= cutoff
        rows.append(
            {
                "quantile": float(quantile),
                "n_kept": int(keep.sum()),
                "fraction_kept": float(keep.mean()),
                "spearman": _safe_spearman(forward[keep], aligned_rc[keep]),
            }
        )
    return rows
