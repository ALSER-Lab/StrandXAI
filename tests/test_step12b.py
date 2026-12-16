"""Step 12B unit tests. CPU-only, no checkpoint required."""

from __future__ import annotations

import numpy as np
import pytest

from strandxai.step12b.features import onehot_bins, random_projection, token_base_spans


def test_token_base_spans_tile_the_sequence_for_six_mers():
    tokens = ["ACGTTG"] * 25          # 25 non-overlapping 6-mers == 150 bp
    spans = token_base_spans(tokens, 150)
    assert spans[0] == (0, 6) and spans[-1] == (144, 150)
    assert all(b - a == 6 for a, b in spans)


def test_token_base_spans_tile_for_single_nucleotide_tokens():
    assert token_base_spans(list("ACGT"), 4) == [(0, 1), (1, 2), (2, 3), (3, 4)]


def test_token_base_spans_reject_a_mismatched_cover():
    with pytest.raises(ValueError, match="expected 150"):
        token_base_spans(["ACGTTG"] * 24, 150)   # only 144 bases


def test_token_base_spans_handle_variable_bpe_lengths():
    tokens = ["ACG", "TTGCAA", "GG", "T"]        # 3+6+2+1 = 12
    assert token_base_spans(tokens, 12) == [(0, 3), (3, 9), (9, 11), (11, 12)]


def test_onehot_bins_one_bin_is_base_composition():
    out = onehot_bins("AACC", 1)
    assert out.shape == (1, 4)
    assert out[0].tolist() == [0.5, 0.5, 0.0, 0.0]


def test_onehot_bins_resolve_position():
    # All A in the first half, all T in the second.
    out = onehot_bins("A" * 10 + "T" * 10, 2)
    assert out.shape == (2, 4)
    assert out[0][0] == 1.0 and out[1][3] == 1.0


def test_onehot_bins_rows_sum_to_one():
    rng = np.random.default_rng(0)
    seq = "".join(rng.choice(list("ACGT"), size=150))
    for k in (1, 2, 5, 10, 25):
        assert np.allclose(onehot_bins(seq, k).sum(axis=1), 1.0)


def test_random_projection_is_reproducible_and_seed_sensitive():
    a = random_projection(32, 8, seed=1)
    assert np.array_equal(a, random_projection(32, 8, seed=1))
    assert not np.array_equal(a, random_projection(32, 8, seed=2))
    assert a.shape == (32, 8)


def test_a_fixed_permutation_cannot_change_a_linear_model_but_a_per_row_one_can():
    """Why the capacity control permutes PER SEQUENCE, not once globally."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 6))
    order = rng.permutation(6)
    # A fixed column permutation is just a relabelling: distances are preserved.
    assert np.allclose(
        np.linalg.norm(x[:, None] - x[None, :], axis=-1),
        np.linalg.norm(x[:, order][:, None] - x[:, order][None, :], axis=-1),
    )
    per_row = np.stack([row[rng.permutation(6)] for row in x])
    assert not np.allclose(per_row, x[:, order])


def test_binning_a_uniform_signal_is_the_mean_at_every_resolution():
    finest = np.ones((5, 25, 4), dtype=np.float32)
    for k in (5, 25):
        coarse = finest.reshape(5, k, 25 // k, 4).mean(axis=2)
        assert np.allclose(coarse.mean(axis=1), finest.mean(axis=1))
