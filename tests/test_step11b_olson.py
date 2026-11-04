"""Tests for the Step 11b Olson pairwise-epistasis matrix operations.

These use synthetic fixtures so they run without the 24 MB Olson workbook.
"""

import numpy as np
import pytest

from strandxai.step11b import (
    MonotoneG,
    additive_fit,
    double_center,
    hard_impute,
    pava,
    rank_at,
    ranks_at,
)


def _full(shape):
    return np.ones(shape, bool)


class TestAdditiveFit:
    def test_recovers_an_exactly_additive_table(self):
        rng = np.random.default_rng(0)
        r = rng.normal(size=20)
        c = rng.normal(size=20)
        M = 3.0 + r[:, None] + c[None, :]
        fit = additive_fit(M, _full(M.shape))
        assert np.abs(fit - M).max() < 1e-8

    def test_handles_missing_cells(self):
        rng = np.random.default_rng(1)
        M = 1.0 + rng.normal(size=20)[:, None] + rng.normal(size=20)[None, :]
        mask = rng.random(M.shape) > 0.3
        fit = additive_fit(M, mask)
        assert np.abs((fit - M)[mask]).max() < 1e-6

    def test_empty_mask_returns_zeros(self):
        M = np.ones((5, 5))
        assert np.all(additive_fit(M, np.zeros((5, 5), bool)) == 0)


class TestDoubleCenter:
    def test_residual_has_zero_row_and_column_sums(self):
        rng = np.random.default_rng(2)
        M = rng.normal(size=(20, 20))
        E, energy = double_center(M, _full(M.shape))
        assert np.abs(E.sum(0)).max() < 1e-8
        assert np.abs(E.sum(1)).max() < 1e-8
        assert energy == pytest.approx(float((E ** 2).sum()))

    def test_annihilates_an_additive_table(self):
        rng = np.random.default_rng(3)
        M = 2.0 + rng.normal(size=20)[:, None] + rng.normal(size=20)[None, :]
        E, energy = double_center(M, _full(M.shape))
        assert np.abs(E).max() < 1e-8
        assert energy < 1e-14

    def test_invariant_to_subtracting_row_only_and_column_only_terms(self):
        """The item-2 identity: starting from raw log-fitness or from WT-background
        epistasis gives the SAME double-centred residual."""
        rng = np.random.default_rng(4)
        M = rng.normal(size=(20, 20))
        row_only = rng.normal(size=20)[:, None]
        col_only = rng.normal(size=20)[None, :]
        E1, _ = double_center(M, _full(M.shape))
        E2, _ = double_center(M - row_only - col_only, _full(M.shape))
        assert np.abs(E1 - E2).max() < 1e-10

    def test_missing_cells_are_returned_as_zero(self):
        rng = np.random.default_rng(5)
        M = rng.normal(size=(20, 20))
        mask = rng.random(M.shape) > 0.2
        E, _ = double_center(M, mask)
        assert np.all(E[~mask] == 0.0)


class TestRanks:
    def test_exact_rank_two_matrix_is_reported_as_rank_two(self):
        rng = np.random.default_rng(6)
        U = rng.normal(size=(20, 2))
        V = rng.normal(size=(2, 20))
        E, _ = double_center(U @ V, _full((20, 20)))
        assert rank_at(E, 0.99) <= 2

    def test_rank_is_monotone_in_the_energy_level(self):
        rng = np.random.default_rng(7)
        E, _ = double_center(rng.normal(size=(20, 20)), _full((20, 20)))
        (r90, r95, r99), tot, pr = ranks_at(E)
        assert r90 <= r95 <= r99
        assert tot > 0
        assert 1.0 <= pr <= 19.0

    def test_zero_matrix_reports_nan(self):
        (r,), tot, pr = ranks_at(np.zeros((20, 20)), (0.9,))
        assert np.isnan(r) and tot == 0.0 and np.isnan(pr)

    def test_noise_ranks_far_above_structured_ranks(self):
        """The shuffled-control logic: coherent structure gives low rank, noise does not."""
        rng = np.random.default_rng(8)
        structured, _ = double_center(
            np.outer(rng.normal(size=20), rng.normal(size=20)), _full((20, 20)))
        noise, _ = double_center(rng.normal(size=(20, 20)), _full((20, 20)))
        assert rank_at(structured, 0.90) < rank_at(noise, 0.90)


class TestHardImpute:
    def test_recovers_a_rank_one_interaction_from_partial_observations(self):
        rng = np.random.default_rng(9)
        inter = np.outer(rng.normal(size=20), rng.normal(size=20))
        M = 1.0 + rng.normal(size=20)[:, None] + rng.normal(size=20)[None, :] + inter
        mask = rng.random(M.shape) > 0.25
        Z = hard_impute(M, mask, rank=1, iters=60)
        held = ~mask
        err = np.abs(Z[held] - M[held]).mean()
        scale = np.abs(M[held] - M[mask].mean()).mean()
        assert err < 0.25 * scale

    def test_rank_zero_reduces_to_the_additive_fit(self):
        rng = np.random.default_rng(10)
        M = rng.normal(size=(20, 20))
        mask = rng.random(M.shape) > 0.2
        Z = hard_impute(M, mask, rank=0, iters=20)
        E, _ = double_center(Z, _full(M.shape))
        assert np.abs(E).max() < 1e-6

    def test_returns_finite_values_everywhere(self):
        rng = np.random.default_rng(11)
        M = rng.normal(size=(20, 20))
        mask = rng.random(M.shape) > 0.5
        assert np.all(np.isfinite(hard_impute(M, mask, rank=3, iters=10)))


class TestPava:
    def test_output_is_non_decreasing(self):
        rng = np.random.default_rng(12)
        y = rng.normal(size=200)
        out = pava(y, np.ones(200))
        assert np.all(np.diff(out) >= -1e-12)

    def test_already_monotone_input_is_unchanged(self):
        y = np.linspace(0, 1, 50)
        assert np.abs(pava(y, np.ones(50)) - y).max() < 1e-12

    def test_preserves_the_weighted_mean(self):
        rng = np.random.default_rng(13)
        y = rng.normal(size=100)
        w = rng.random(100) + 0.1
        out = pava(y, w)
        assert np.average(out, weights=w) == pytest.approx(np.average(y, weights=w))

    def test_constant_input_is_unchanged(self):
        y = np.full(20, 2.5)
        assert np.abs(pava(y, np.ones(20)) - 2.5).max() < 1e-12


class TestMonotoneG:
    def test_fitted_link_is_monotone(self):
        rng = np.random.default_rng(14)
        phi = rng.normal(size=5000)
        y = np.tanh(phi) + 0.1 * rng.normal(size=5000)
        g = MonotoneG(nbins=50).fit(phi, y)
        assert np.all(np.diff(g.y) >= -1e-12)

    def test_recovers_a_monotone_nonlinearity(self):
        rng = np.random.default_rng(15)
        phi = rng.normal(size=20000)
        y = np.tanh(phi)
        g = MonotoneG(nbins=100).fit(phi, y)
        grid = np.linspace(-1.5, 1.5, 50)
        assert np.abs(g(grid) - np.tanh(grid)).max() < 0.05

    def test_slope_is_non_negative(self):
        rng = np.random.default_rng(16)
        phi = rng.normal(size=4000)
        g = MonotoneG(nbins=40).fit(phi, np.tanh(phi))
        assert np.all(g.slope(phi) >= -1e-12)

    def test_degenerate_input_does_not_raise(self):
        phi = np.zeros(100)
        g = MonotoneG(nbins=10).fit(phi, np.ones(100))
        assert np.all(np.isfinite(g(phi)))


class TestEstimandGuardrails:
    def test_double_centering_caps_rank_at_nineteen(self):
        """A 20x20 table double-centred has at most rank 19 -- the gate's denominator."""
        rng = np.random.default_rng(17)
        E, _ = double_center(rng.normal(size=(20, 20)), _full((20, 20)))
        sv = np.linalg.svd(E, compute_uv=False)
        assert np.sum(sv > 1e-10 * sv.max()) <= 19
