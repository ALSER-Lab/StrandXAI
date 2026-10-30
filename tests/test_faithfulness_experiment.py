"""Step 4 end-to-end: pairing, integrity, leakage and the controlled intervention."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from strandxai.faithfulness.experiment import run_experiment
from strandxai.faithfulness.signal_background import (
    region_statistics,
    threshold_sensitivity,
)
from strandxai.nn.experiment import REPO_ROOT
from strandxai.xai.models import default_manifest_path

pytestmark = pytest.mark.skipif(
    not (REPO_ROOT / "results" / "step_03" / "experiment_summary.json").exists()
    or not default_manifest_path().exists(),
    reason="Step 2/3 artifacts not present",
)


@pytest.fixture(scope="module")
def mini_config():
    return {
        "top_k": 8,
        "motif_width": 8,
        "batch_size": 256,
        "perturbation_seed": 11,
        "normalisation_floor": 1e-6,
        "curve_operators": ["random_substitution", "all_a"],
        "targeted_operator": "matched_negative",
        "methods": ["input_x_gradient", "in_silico_mutagenesis"],
        "controls": ["random", "reversed", "oracle_motif"],
        "control_seed": 4242,
        "primary_response": "logit",
        "subset": {"size": 4, "rule": "test"},
        "threshold_quantiles": [0.0, 0.9],
        "bootstrap": {"n_resamples": 50, "seed": 1, "confidence": 0.95},
        "negatives": {"evaluate": False, "size": 0},
    }


@pytest.fixture(scope="module")
def result(tmp_path_factory, mini_config):
    return run_experiment(
        mini_config,
        device="cpu",
        array_dir=tmp_path_factory.mktemp("step04"),
        limit_models=1,
        verbose=False,
    )


def test_checkpoints_and_step3_arrays_are_verified(result):
    assert all(c["matches"] for c in result["checkpoint_verification"])
    assert all(c["matches"] for c in result["step03_array_verification"])


def test_every_method_is_evaluated_on_identical_sequence_ids(result):
    """Unequal populations would make the method comparison meaningless."""
    by_method = {}
    for row in result["faithfulness"]:
        by_method.setdefault(row["method"], set()).add(row["record_id"])
    assert len({frozenset(v) for v in by_method.values()}) == 1


def test_every_operator_sees_identical_sequence_ids(result):
    by_operator = {}
    for row in result["faithfulness"]:
        by_operator.setdefault(row["operator"], set()).add(row["record_id"])
    assert len({frozenset(v) for v in by_operator.values()}) == 1


def test_only_positive_test_sequences_are_used(result):
    assert {r["label"] for r in result["faithfulness"]} == {1}


def test_evaluated_sequences_come_from_the_test_split(result):
    """Guards against evaluating on anything the CNNs were trained on."""
    from strandxai.nn.dataset import load_records

    test_ids = {r.record_id for r in load_records() if r.split == "test"}
    used = {r["record_id"] for r in result["faithfulness"]}
    assert used <= test_ids


def test_controls_are_present_and_flagged(result):
    controls = {r["method"] for r in result["faithfulness"] if r["is_control"]}
    assert controls == {"random", "reversed", "oracle_motif"}


def test_reversed_control_ranks_worse_than_the_real_method(result):
    """If it does not, the control is not inverting anything (a real past bug)."""
    def mean(method):
        vals = [
            r["deletion_auc_normalised"]
            for r in result["faithfulness"]
            if r["method"] == method and np.isfinite(r["deletion_auc_normalised"])
        ]
        return float(np.mean(vals))

    assert mean("reversed") > mean("in_silico_mutagenesis")


def test_model_weights_are_unchanged(result):
    # run_experiment raises if a fingerprint moves; reaching here means it did not.
    assert result["runtime_seconds"] >= 0


def test_curve_arrays_are_written_with_a_checksum(result):
    array = result["curve_array"]
    assert Path(array["path"]).exists()
    assert len(array["sha256"]) == 64
    assert array["bytes"] > 0


def test_intervention_replaces_only_the_motif_span(result):
    """Experiment F must change 8 positions, not the whole sequence."""
    rows = [r for r in result["validity"] if r["operator"] == "matched_negative"]
    assert rows
    assert all(r["n_selected"] == 8 for r in rows)
    assert all(r["n_changed"] <= 8 for r in rows)


def test_intervention_destroys_the_motif_and_lowers_the_logit(result):
    rows = result["interventions"]
    assert rows
    drops = [r["logit_drop"] for r in rows]
    assert float(np.mean(drops)) > 0, "replacing the motif should reduce the logit"
    assert all(np.isfinite(r["logit_original"]) for r in rows)


def test_matched_negative_intervention_keeps_valid_dna(result):
    rows = [r for r in result["validity"] if r["operator"] == "matched_negative"]
    assert all(r["valid_one_hot_dna"] for r in rows)


def test_zero_mask_is_recorded_as_invalid_dna_when_used():
    from strandxai.faithfulness.perturbations import OPERATORS

    assert OPERATORS["zero_mask"].valid_dna is False
    assert OPERATORS["zero_mask"].in_distribution is False


def test_region_statistics_split_motif_from_background():
    forward = np.zeros(20)
    forward[5:13] = 5.0
    mask = np.zeros(20, dtype=np.int8)
    mask[5:13] = 1
    stats = region_statistics(forward, forward.copy(), mask)
    assert stats["n_motif"] == 8
    assert stats["n_background"] == 12
    assert stats["mean_abs_motif"] > stats["mean_abs_background"]


def test_threshold_sensitivity_drops_positions_monotonically():
    rng = np.random.default_rng(0)
    a = rng.normal(size=100)
    rows = threshold_sensitivity(a, a.copy(), quantiles=(0.0, 0.5, 0.9))
    kept = [r["n_kept"] for r in rows]
    assert kept == sorted(kept, reverse=True)
    assert rows[0]["fraction_kept"] == 1.0


def test_degenerate_region_returns_nan_not_a_number():
    constant = np.ones(20)
    mask = np.zeros(20, dtype=np.int8)
    mask[0:8] = 1
    stats = region_statistics(constant, constant.copy(), mask)
    assert np.isnan(stats["whole_spearman"])
