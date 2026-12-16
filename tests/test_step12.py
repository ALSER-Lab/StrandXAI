"""Step 12 unit tests. All CPU-only, no checkpoint and no GPU required.

These are the checks the brief requires to pass *before* any real scoring:
coordinate reversal, mask alignment, tie policy, the exact localization scorer
on oracle and random maps, the trivial all-negative baseline, determinism of
the readout, and the ISM sign/aggregation convention.
"""

from __future__ import annotations

import numpy as np
import pytest

from strandxai.step06a_matched_xai.scoring import topk_indices
from strandxai.step12.evaluate import (
    bad_gap_of,
    paired_bootstrap_ci,
    prediction_endpoints,
    strand_endpoints,
    trivial_baseline,
)
from strandxai.step12.ism import BASES, ism_map, mutant_sequences, tie_count_at_k
from strandxai.step12.probe import Standardiser, fit_probe

RC = str.maketrans("ACGT", "TGCA")


def revcomp(s: str) -> str:
    return s.translate(RC)[::-1]


# -- sequence / coordinate handling ----------------------------------------


def test_revcomp_twice_restores_the_input():
    rng = np.random.default_rng(0)
    for _ in range(20):
        seq = "".join(rng.choice(list("ACGT"), size=150))
        assert revcomp(revcomp(seq)) == seq


def test_rc_coordinate_reversal_maps_a_span_back_to_itself():
    """A forward span [s, e) sits at [L-e, L-s) on the reverse strand."""
    length = 150
    for start, end in [(0, 8), (44, 52), (72, 80), (142, 150)]:
        rc_start, rc_end = length - end, length - start
        # Flipping the RC mask back must reproduce the forward mask exactly.
        forward = np.zeros(length, dtype=np.int8)
        forward[start:end] = 1
        rc = np.zeros(length, dtype=np.int8)
        rc[rc_start:rc_end] = 1
        assert np.array_equal(rc[::-1], forward)


def test_mutant_sequences_cover_every_position_and_skip_the_observed_base():
    seq = "ACGT" * 5
    mutants, coords = mutant_sequences(seq)
    assert len(mutants) == len(seq) * 3
    assert len({c[0] for c in coords}) == len(seq)
    for mutant, (position, base_index) in zip(mutants, coords):
        assert len(mutant) == len(seq)
        assert mutant[position] == BASES[base_index]
        assert mutant[position] != seq[position]
        # Everything except the edited position is untouched.
        assert mutant[:position] == seq[:position]
        assert mutant[position + 1 :] == seq[position + 1 :]


# -- the localization scorer -----------------------------------------------


def test_topk_breaks_ties_toward_the_lower_index():
    scores = np.zeros((1, 10))
    assert list(topk_indices(scores, 4)[0]) == [0, 1, 2, 3]


def test_topk_ranks_by_magnitude_not_signed_value():
    scores = np.array([[-9.0, 1.0, 0.5, 8.0]])
    assert set(topk_indices(scores, 2)[0]) == {0, 3}


def test_oracle_map_scores_perfectly_and_random_scores_near_chance():
    length, k = 150, 16
    mask = np.zeros(length, dtype=np.int8)
    mask[44:52] = 1
    mask[72:80] = 1
    assert mask.sum() == k

    oracle_top = topk_indices(mask.astype(float)[None, :], k)[0]
    assert mask[oracle_top].sum() == k  # precision@16 == 1.0

    rng = np.random.default_rng(0)
    hits = []
    for _ in range(400):
        random_map = rng.random((1, length))
        hits.append(mask[topk_indices(random_map, k)[0]].sum() / k)
    # Chance level is 16/150 = 0.1067.
    assert abs(float(np.mean(hits)) - k / length) < 0.02


def test_tie_count_at_k_detects_a_constant_map():
    assert tie_count_at_k(np.zeros(150), 16) == 150
    assert tie_count_at_k(np.arange(150, dtype=float), 16) == 1


def test_constant_map_has_undefined_correlation_and_is_not_silently_zeroed():
    constant = np.zeros(150)
    other = np.arange(150, dtype=float)
    denominator = np.sqrt(((constant - constant.mean()) ** 2).sum())
    assert denominator == 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        r = ((constant - constant.mean()) * (other - other.mean())).sum() / (
            denominator * np.sqrt(((other - other.mean()) ** 2).sum())
        )
    assert np.isnan(r)


# -- ISM convention --------------------------------------------------------


def test_ism_sign_and_aggregation_match_the_step_6a_convention():
    """A substitution that LOWERS the logit must give POSITIVE attribution."""
    seq = "ACGT" * 5
    hot = 7  # the one position that matters to the fake model

    def score_fn(sequences):
        # Reference base at `hot` is worth +3 logits; anything else is 0.
        return np.array([3.0 if s[hot] == seq[hot] else 0.0 for s in sequences])

    attribution = ism_map(seq, score_fn, batch_size=8)
    assert attribution.shape == (len(seq),)
    # Every mutation at `hot` drops the logit by 3 -> attribution = +3.
    assert attribution[hot] == pytest.approx(3.0)
    # Nowhere else moves.
    others = np.delete(attribution, hot)
    assert np.allclose(others, 0.0)


def test_ism_is_the_mean_over_three_non_observed_bases():
    seq = "AAAA"

    def score_fn(sequences):
        # Only C at position 0 changes anything, by -3.
        return np.array([-3.0 if s[0] == "C" else 0.0 for s in sequences])

    attribution = ism_map(seq, score_fn, batch_size=4)
    # delta is -3 for one of three alternatives, 0 for the other two.
    # attribution = -mean(delta) = -(-3 + 0 + 0)/3 = +1.
    assert attribution[0] == pytest.approx(1.0)


def test_ism_outputs_are_finite():
    seq = "ACGTACGTAC"
    rng = np.random.default_rng(3)

    def score_fn(sequences):
        return rng.normal(size=len(sequences))

    assert np.all(np.isfinite(ism_map(seq, score_fn, batch_size=5)))


# -- readout ---------------------------------------------------------------


def test_standardiser_uses_training_statistics_only_and_survives_constant_columns():
    train = np.array([[1.0, 5.0], [3.0, 5.0]])
    standardiser = Standardiser.fit(train)
    assert standardiser.mean.tolist() == [2.0, 5.0]
    # The constant column must not produce NaN or inf.
    out = standardiser.transform(np.array([[7.0, 5.0]]))
    assert np.all(np.isfinite(out))
    assert out[0, 1] == 0.0


def test_probe_fit_is_deterministic_so_duplicate_seeds_are_not_independent():
    rng = np.random.default_rng(0)
    xtr, ytr = rng.normal(size=(120, 8)), rng.integers(0, 2, 120)
    xva, yva = rng.normal(size=(40, 8)), rng.integers(0, 2, 40)
    a = fit_probe(xtr, ytr, xva, yva)
    b = fit_probe(xtr, ytr, xva, yva)
    assert a.fingerprint() == b.fingerprint()
    assert np.array_equal(a.coef, b.coef)


def test_probe_probabilities_are_finite_and_in_range():
    rng = np.random.default_rng(1)
    xtr = rng.normal(size=(100, 5))
    ytr = (xtr[:, 0] > 0).astype(int)
    probe = fit_probe(xtr, ytr, xtr, ytr)
    p = probe.proba(rng.normal(size=(50, 5)) * 50)  # extreme inputs
    assert np.all(np.isfinite(p)) and np.all((p >= 0) & (p <= 1))


# -- prediction endpoints --------------------------------------------------


def _toy_cohort():
    labels = np.array([1] * 10 + [0] * 10)
    kinds = [None] * 10 + ["bad_spacing"] * 5 + ["a_only"] * 3 + ["b_only"] * 2
    return labels, kinds


def test_all_negative_baseline_gets_perfect_rejection_and_zero_recall():
    labels, kinds = _toy_cohort()
    out = trivial_baseline(labels, kinds, "all_negative")
    assert out["invalid_gap_rejection"] == 1.0
    assert out["valid_positive_recall"] == 0.0
    assert out["balanced_accuracy_pos_vs_bad"] == 0.5
    assert out["constant_output"] is True


def test_all_positive_baseline_is_the_mirror_image():
    labels, kinds = _toy_cohort()
    out = trivial_baseline(labels, kinds, "all_positive")
    assert out["invalid_gap_rejection"] == 0.0
    assert out["valid_positive_recall"] == 1.0


def test_endpoints_detect_a_constant_predictor():
    labels, kinds = _toy_cohort()
    out = prediction_endpoints(labels, kinds, np.full(20, 0.7))
    assert out["constant_output"] is True
    assert np.isnan(out["auroc_overall"]) or out["auroc_overall"] == 0.5


def test_strand_endpoints_are_zero_for_an_exactly_symmetric_model():
    p = np.linspace(0.01, 0.99, 50)
    out = strand_endpoints(p, p)
    assert out["paired_abs_prob_gap_mean"] == 0.0
    assert out["threshold_disagreement_rate"] == 0.0


def test_strand_endpoints_catch_a_maximally_asymmetric_model():
    forward = np.full(10, 0.99)
    rc = np.full(10, 0.01)
    out = strand_endpoints(forward, rc)
    assert out["threshold_disagreement_rate"] == 1.0
    assert out["paired_abs_prob_gap_mean"] == pytest.approx(0.98)


def test_bad_gap_uses_present_spans_not_the_partners_gap():
    class FakeRecord:
        label = 0
        generation = {
            "gap": 20,  # the POSITIVE partner's valid gap -- a trap
            "present_a_span": [44, 52],
            "present_b_span": [110, 118],
        }

    assert bad_gap_of(FakeRecord()) == 58  # 110 - 52, not 20


# -- statistics ------------------------------------------------------------


def test_paired_bootstrap_resamples_groups_not_rows():
    # Two rows per group, perfectly anti-correlated within a group. Resampling
    # groups keeps the mean pinned at 0.5; resampling rows would not.
    values = np.array([0.0, 1.0] * 25)
    groups = np.repeat(np.arange(25), 2)
    point, low, high = paired_bootstrap_ci(values, groups, n_bootstrap=500, seed=0)
    assert point == pytest.approx(0.5)
    assert low == pytest.approx(0.5) and high == pytest.approx(0.5)


def test_paired_bootstrap_ci_brackets_the_point_estimate():
    rng = np.random.default_rng(5)
    values = rng.normal(size=200)
    groups = np.repeat(np.arange(100), 2)
    point, low, high = paired_bootstrap_ci(values, groups, n_bootstrap=500, seed=1)
    assert low <= point <= high
