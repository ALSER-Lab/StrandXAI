"""Curve metrics and ranking statistics, checked on models with known behaviour.

The toy model below has an exactly known faithfulness answer, which is the only
way to tell a correct metric from a plausible one.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from strandxai.faithfulness.curves import (
    build_schedule,
    curve_metrics,
    deletion_order,
    selection_masks,
)
from strandxai.faithfulness.rankings import (
    kendall_tau_b,
    pairwise_reversal_rate,
    rank_methods,
    ranking_disagreement,
)


class _MotifCounter(nn.Module):
    """Logit = how much of positions 10..18 is still the original base.

    A model whose evidence sits in a known window, so the faithful explanation
    is known exactly.
    """

    def __init__(self, start=10, end=18):
        super().__init__()
        self.register_buffer("weight", torch.zeros(1, 4, 40))
        self.weight[0, 0, start:end] = 1.0

    def forward(self, x):
        return (x * self.weight).flatten(1).sum(dim=1)


def test_schedule_is_dense_then_coarse_and_deduplicated():
    schedule = build_schedule(150)
    assert schedule[:9] == list(range(9))
    assert schedule[0] == 0 and schedule[-1] == 150
    assert len(schedule) == len(set(schedule)), "schedule must be deduplicated"
    assert schedule == sorted(schedule)
    # 32 and round(0.25*150)=38 are distinct; at 128 bp they would collide.
    assert len(build_schedule(128)) == len(set(build_schedule(128)))


def test_schedule_endpoints_are_exact():
    for length in (150, 300):
        schedule = build_schedule(length)
        assert schedule[0] == 0
        assert schedule[-1] == length


def test_deletion_order_ranks_by_magnitude_with_index_ties():
    attribution = np.array([0.0, -5.0, 1.0, 5.0])
    assert deletion_order(attribution).tolist() == [1, 3, 2, 0]


def test_selection_masks_are_nested():
    order = np.arange(10)
    masks = selection_masks(order, [0, 2, 5], 10)
    assert masks[0].sum() == 0
    assert np.all(masks[1] <= masks[2]), "step k+1 must contain step k"
    assert masks[2].sum() == 5


def test_perfect_explanation_beats_a_bad_one_on_a_known_model():
    """The metric must prefer the explanation that points at the real evidence."""
    model = _MotifCounter().eval()
    x = torch.zeros(1, 4, 40)
    x[0, 0, :] = 1.0  # all A, so the model's logit is 8
    schedule = build_schedule(40)

    good = np.zeros(40)
    good[10:18] = 1.0          # points exactly at the evidence
    bad = np.zeros(40)
    bad[30:38] = 1.0           # points somewhere irrelevant

    def curves(attribution):
        order = deletion_order(attribution)
        masks = selection_masks(order, schedule, 40)
        deletion, insertion = [], []
        for mask in masks:
            d = x.clone(); d[0, :, mask] = 0.0
            deletion.append(float(model(d)[0]))
            i = torch.zeros_like(x); i[0, :, mask] = x[0, :, mask]
            insertion.append(float(model(i)[0]))
        return curve_metrics(np.array(deletion), np.array(insertion), schedule, 40)

    good_metrics, bad_metrics = curves(good), curves(bad)
    assert good_metrics["deletion_auc"] < bad_metrics["deletion_auc"]
    assert good_metrics["insertion_auc"] > bad_metrics["insertion_auc"]
    assert good_metrics["comprehensiveness"] > bad_metrics["comprehensiveness"]
    assert good_metrics["mean_drop_first_8"] > bad_metrics["mean_drop_first_8"]


def test_no_change_control_has_zero_dynamic_range_and_undefined_normalisation():
    """If perturbation does nothing, normalised scores must be NaN, not huge."""
    flat = np.full(5, 2.0)
    metrics = curve_metrics(flat, flat, [0, 1, 2, 3, 4], 4)
    assert metrics["dynamic_range"] == 0.0
    assert metrics["normalisable"] is False
    assert np.isnan(metrics["deletion_auc_normalised"])
    assert np.isnan(metrics["sufficiency_normalised"])
    # Unnormalised quantities remain well defined.
    assert np.isfinite(metrics["deletion_auc"])


def test_curve_endpoints_enter_the_metrics():
    deletion = np.array([10.0, 6.0, 2.0])
    insertion = np.array([2.0, 6.0, 10.0])
    metrics = curve_metrics(deletion, insertion, [0, 2, 4], 4)
    assert metrics["response_original"] == 10.0
    assert metrics["response_fully_perturbed"] == 2.0
    assert metrics["dynamic_range"] == 8.0


def test_rank_methods_assigns_one_to_the_best():
    ranks = rank_methods({"a": 0.1, "b": 0.9}, higher_is_better=True)
    assert ranks["b"] == 1 and ranks["a"] == 2
    ranks = rank_methods({"a": 0.1, "b": 0.9}, higher_is_better=False)
    assert ranks["a"] == 1 and ranks["b"] == 2


def test_rank_methods_averages_ties():
    ranks = rank_methods({"a": 1.0, "b": 1.0, "c": 0.0}, higher_is_better=True)
    assert ranks["a"] == ranks["b"] == 1.5
    assert ranks["c"] == 3


def test_kendall_tau_b_known_values():
    assert kendall_tau_b([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)
    assert kendall_tau_b([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)


def test_kendall_tau_b_handles_all_ties():
    assert np.isnan(kendall_tau_b([1, 1, 1], [1, 2, 3]))


def test_pairwise_reversal_rate_counts_only_comparable_pairs():
    a = {"x": 1, "y": 2, "z": 3}
    b = {"x": 3, "y": 2, "z": 1}
    rate, reversals, comparable = pairwise_reversal_rate(a, b)
    assert comparable == 3 and reversals == 3 and rate == 1.0
    tied = {"x": 1, "y": 1, "z": 3}
    _, _, comparable_tied = pairwise_reversal_rate(tied, b)
    assert comparable_tied == 2, "tied pairs are not reversals"


def test_identical_rankings_show_no_disagreement():
    ranks = {"m1": 1.0, "m2": 2.0, "m3": 3.0}
    rows = ranking_disagreement({"op_a": ranks, "op_b": dict(ranks)})
    assert len(rows) == 1
    assert rows[0]["spearman"] == pytest.approx(1.0)
    assert rows[0]["pairwise_reversal_rate"] == 0.0


def test_opposite_rankings_show_total_disagreement():
    rows = ranking_disagreement(
        {"op_a": {"m1": 1.0, "m2": 2.0, "m3": 3.0},
         "op_b": {"m1": 3.0, "m2": 2.0, "m3": 1.0}}
    )
    assert rows[0]["spearman"] == pytest.approx(-1.0)
    assert rows[0]["pairwise_reversal_rate"] == 1.0
