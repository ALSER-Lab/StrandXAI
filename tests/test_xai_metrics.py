"""Localization and consistency metrics, including the degenerate cases.

The negative-sequence and constant-map paths get as much attention as the
happy path: both are places where a silent NaN would quietly change the
denominator of a published mean.
"""

from __future__ import annotations

import numpy as np
import pytest

from strandxai.xai.consistency import (
    cosine_similarity,
    rc_consistency_metrics,
    spearman_correlation,
    top_k_overlap,
)
from strandxai.xai.localization import (
    attribution_mass_fraction,
    average_precision,
    first_hit_rank,
    localization_metrics,
    precision_at_k,
    random_reference,
    rank_order,
    recall_at_k,
)


def _mask(length: int, start: int, width: int = 8) -> np.ndarray:
    mask = np.zeros(length, dtype=np.int8)
    mask[start : start + width] = 1
    return mask


def test_rank_order_breaks_ties_by_ascending_index():
    scores = np.array([1.0, 1.0, 1.0, 0.0])
    assert rank_order(scores).tolist() == [0, 1, 2, 3]


def test_rank_order_is_descending_by_score():
    scores = np.array([0.1, 0.9, 0.5])
    assert rank_order(scores).tolist() == [1, 2, 0]


def test_perfect_attribution_scores_one():
    mask = _mask(150, 40)
    scores = mask.astype(float)
    assert precision_at_k(scores, mask, 8) == 1.0
    assert recall_at_k(scores, mask, 8) == 1.0
    assert average_precision(scores, mask) == 1.0
    assert attribution_mass_fraction(scores, mask) == 1.0
    assert first_hit_rank(scores, mask) == 1.0


def test_attribution_outside_the_motif_scores_zero():
    mask = _mask(150, 40)
    scores = (1 - mask).astype(float)
    assert precision_at_k(scores, mask, 8) == 0.0
    assert first_hit_rank(scores, mask) > 8


def test_localization_ranks_by_magnitude_not_sign():
    """A strongly negative attribution is still attention paid to a position."""
    mask = _mask(50, 10)
    scores = np.zeros(50)
    scores[10:18] = -5.0
    assert precision_at_k(np.abs(scores), mask, 8) == 1.0
    assert localization_metrics(scores, mask)["precision_at_k"] == 1.0


def test_negative_sequences_are_not_evaluable():
    """An empty mask makes these metrics undefined, not zero."""
    mask = np.zeros(100, dtype=np.int8)
    metrics = localization_metrics(np.random.default_rng(0).normal(size=100), mask)
    assert metrics["evaluable"] is False
    assert np.isnan(metrics["precision_at_k"])
    assert np.isnan(metrics["average_precision"])


def test_random_reference_matches_a_simulation():
    rng = np.random.default_rng(4)
    length, width, k = 150, 8, 8
    mask = _mask(length, 60, width)
    precisions, ranks = [], []
    for _ in range(4000):
        scores = rng.normal(size=length)
        precisions.append(precision_at_k(scores, mask, k))
        ranks.append(first_hit_rank(scores, mask))
    reference = random_reference(length, width, k)
    assert reference["precision_at_k"] == pytest.approx(np.mean(precisions), abs=0.02)
    assert reference["first_hit_rank"] == pytest.approx(np.mean(ranks), rel=0.15)


def test_spearman_matches_a_known_value():
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert spearman_correlation(a, a) == pytest.approx(1.0)
    assert spearman_correlation(a, -a) == pytest.approx(-1.0)


def test_spearman_handles_ties_with_average_ranks():
    a = np.array([1.0, 1.0, 2.0, 3.0])
    b = np.array([5.0, 5.0, 6.0, 7.0])
    assert spearman_correlation(a, b) == pytest.approx(1.0)


def test_spearman_of_a_constant_vector_is_nan_not_zero():
    a = np.ones(10)
    b = np.arange(10, dtype=float)
    assert np.isnan(spearman_correlation(a, b))


def test_cosine_of_a_zero_vector_is_nan():
    assert np.isnan(cosine_similarity(np.zeros(5), np.ones(5)))


def test_top_k_overlap_is_a_fraction():
    a = np.array([5.0, 4.0, 3.0, 0.0, 0.0])
    b = np.array([5.0, 4.0, 0.0, 3.0, 0.0])
    assert top_k_overlap(a, b, k=2) == 1.0
    assert 0.0 <= top_k_overlap(a, b, k=3) <= 1.0


def test_rc_consistency_flags_degenerate_maps_explicitly():
    constant = np.zeros(20)
    varied = np.arange(20, dtype=float)
    metrics = rc_consistency_metrics(constant, varied)
    assert metrics["degenerate"] is True
    assert np.isnan(metrics["spearman"])
    assert np.isnan(metrics["cosine"])
    # differences are still well-defined and still reported
    assert np.isfinite(metrics["mean_abs_difference"])


def test_rc_consistency_of_identical_maps_is_perfect():
    rng = np.random.default_rng(11)
    values = rng.normal(size=40)
    metrics = rc_consistency_metrics(values, values.copy())
    assert metrics["degenerate"] is False
    assert metrics["spearman"] == pytest.approx(1.0)
    assert metrics["cosine"] == pytest.approx(1.0)
    assert metrics["top_k_overlap"] == 1.0
    assert metrics["mean_abs_difference"] == 0.0


def test_rc_consistency_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="shape mismatch"):
        rc_consistency_metrics(np.zeros(10), np.zeros(11))
