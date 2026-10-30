"""The explanation-quality ladder must deliver the quality it advertises.

If a rung's measured localization does not match its mathematically predicted
value, every conclusion drawn from the ladder is about a different experiment
than the one described.
"""

from __future__ import annotations

import numpy as np
import pytest

from strandxai.xai.localization import precision_at_k
from strandxai.xai.quality_controls import (
    build_control_ladder,
    contamination_lambda,
    control_attributions,
    expected_precision,
)
from strandxai.step05.report import paired_difference


@pytest.fixture(scope="module")
def ladder_and_maps():
    length, width, k, n = 150, 8, 8, 300
    rng = np.random.default_rng(0)
    masks = np.zeros((n, length), dtype=np.int8)
    for i in range(n):
        start = int(rng.integers(0, length - width))
        masks[i, start : start + width] = 1
    ladder = build_control_ladder(
        length=length, n_evidence=width, span_width=width, k=k
    )
    maps = control_attributions(ladder, masks, k=k, seed=7)
    return ladder, maps, masks, k


def test_ladder_spans_the_full_quality_range(ladder_and_maps):
    ladder, _, _, _ = ladder_and_maps
    expectations = [c.expected_precision for c in ladder]
    assert max(expectations) == 1.0
    assert min(expectations) == 0.0
    assert len(ladder) >= 10


def test_ladder_covers_several_independent_mechanisms(ladder_and_maps):
    ladder, _, _, _ = ladder_and_maps
    mechanisms = {c.mechanism for c in ladder}
    assert {"oracle", "shift", "partial", "contaminated", "random", "reversed"} <= mechanisms


def test_exact_mechanisms_match_their_predicted_precision(ladder_and_maps):
    """shift and partial are identities, so they must hold tightly."""
    ladder, maps, masks, k = ladder_and_maps
    for control in ladder:
        if control.mechanism not in ("oracle", "partial"):
            continue
        measured = np.mean(
            [precision_at_k(np.abs(maps[control.name][i]), masks[i], k)
             for i in range(len(masks))]
        )
        assert measured == pytest.approx(control.expected_precision, abs=0.02), control.name


def test_shift_matches_its_predicted_precision(ladder_and_maps):
    ladder, maps, masks, k = ladder_and_maps
    for control in ladder:
        if control.mechanism != "shift":
            continue
        measured = np.mean(
            [precision_at_k(np.abs(maps[control.name][i]), masks[i], k)
             for i in range(len(masks))]
        )
        # Slightly loose: a shifted span can run off the sequence end, leaving
        # fewer than k marked positions and letting ties fill the remainder.
        assert measured == pytest.approx(control.expected_precision, abs=0.05), control.name


def test_oracle_is_perfect_and_reversed_is_worthless(ladder_and_maps):
    _, maps, masks, k = ladder_and_maps
    oracle = np.mean([precision_at_k(np.abs(maps["oracle"][i]), masks[i], k)
                      for i in range(len(masks))])
    reversed_ = np.mean([precision_at_k(np.abs(maps["reversed"][i]), masks[i], k)
                         for i in range(len(masks))])
    assert oracle == 1.0
    assert reversed_ == 0.0


def test_the_ladder_is_monotone_in_measured_quality(ladder_and_maps):
    """Rungs ordered by predicted quality must not invert when measured."""
    ladder, maps, masks, k = ladder_and_maps
    measured = {
        c.name: np.mean([precision_at_k(np.abs(maps[c.name][i]), masks[i], k)
                         for i in range(len(masks))])
        for c in ladder
    }
    exact = sorted(
        (c for c in ladder if c.exact and c.mechanism in ("oracle", "partial", "shift")),
        key=lambda c: -c.expected_precision,
    )
    values = [measured[c.name] for c in exact]
    # Non-increasing, with a small tolerance for the off-the-end effect above.
    assert all(a + 0.06 >= b for a, b in zip(values, values[1:])), values


def test_contamination_lambda_inverts_its_own_formula():
    length, m, k = 150, 8, 8
    for target in (0.9, 0.75, 0.5, 0.25):
        lam = contamination_lambda(target, length, m, k)
        intruders = (length - m) * (1 - 1 / lam)
        recovered = max(0.0, k - intruders) / k
        assert recovered == pytest.approx(target, abs=1e-6)


def test_controls_are_reproducible():
    masks = np.zeros((10, 100), dtype=np.int8)
    masks[:, 20:28] = 1
    ladder = build_control_ladder(length=100, n_evidence=8, span_width=8, k=8)
    first = control_attributions(ladder, masks, k=8, seed=3)
    second = control_attributions(ladder, masks, k=8, seed=3)
    for name in first:
        assert np.array_equal(first[name], second[name])


def test_expected_precision_rejects_an_unknown_mechanism():
    with pytest.raises(ValueError, match="unknown mechanism"):
        expected_precision("magic", 1, length=150, n_evidence=8, span_width=8, k=8)


# ------------------------------------------------------- paired statistics


def test_paired_difference_detects_a_real_shift():
    a = {f"s{i}": 1.0 + 0.01 * i for i in range(60)}
    b = {f"s{i}": 0.5 + 0.01 * i for i in range(60)}
    stats = paired_difference(a, b, n_resamples=500, seed=1)
    assert stats["mean_difference"] == pytest.approx(0.5)
    assert stats["excludes_zero"] is True
    assert stats["n_paired"] == 60


def test_paired_difference_is_not_fooled_by_a_shared_trend():
    """The whole point: correlated scores make the paired contrast sharp.

    Both methods vary hugely across sequences, so their individual intervals
    would overlap massively, yet the per-sequence difference is tiny and
    constant. Only the paired test can see it.
    """
    rng = np.random.default_rng(0)
    base = {f"s{i}": float(rng.normal(0, 10)) for i in range(80)}
    a = {k: v + 0.2 for k, v in base.items()}
    b = dict(base)
    stats = paired_difference(a, b, n_resamples=1000, seed=2)
    assert stats["mean_difference"] == pytest.approx(0.2, abs=1e-9)
    assert stats["excludes_zero"] is True


def test_paired_difference_reports_no_effect_when_there_is_none():
    rng = np.random.default_rng(1)
    a = {f"s{i}": float(rng.normal()) for i in range(80)}
    b = {f"s{i}": float(rng.normal()) for i in range(80)}
    stats = paired_difference(a, b, n_resamples=1000, seed=3)
    assert stats["excludes_zero"] is False


def test_paired_difference_uses_only_shared_sequences():
    a = {"s1": 1.0, "s2": 2.0, "s3": 3.0}
    b = {"s2": 1.0, "s3": 1.0}
    stats = paired_difference(a, b, n_resamples=200, seed=4)
    assert stats["n_paired"] == 2


def test_paired_difference_handles_too_little_data():
    stats = paired_difference({"s1": 1.0}, {"s1": 0.0}, n_resamples=100, seed=5)
    assert stats["n_paired"] == 1
    assert stats["excludes_zero"] is False
    assert np.isnan(stats["mean_difference"])
