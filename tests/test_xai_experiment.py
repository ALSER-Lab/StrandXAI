"""End-to-end Step 3 behaviour on a single model, plus the sampling rules."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from strandxai.nn.dataset import load_records
from strandxai.xai.experiment import run_experiment, select_positive_subset
from strandxai.xai.models import default_manifest_path

pytestmark = pytest.mark.skipif(
    not default_manifest_path().exists(),
    reason="Step 2 checkpoint manifest not present",
)


@pytest.fixture(scope="module")
def mini_config():
    return {
        "top_k": 8,
        "motif_width": 8,
        "batch_size": 64,
        "methods": [
            {"name": "saliency_signed", "kind": "saliency", "projection": "observed", "scope": "all_test"},
            {"name": "ism", "kind": "in_silico_mutagenesis", "projection": "non_observed_mean", "scope": "positive_subset"},
        ],
        "positive_subset": {"size": 3, "rule": "first N positive test records by record_id"},
        "thresholds": {"large_abs_prob_difference": 0.1, "small_abs_prob_difference": 0.01},
        "randomization_check": {"subset_size": 3, "init_seed": 1234, "method": "saliency_signed"},
    }


def test_positive_subset_is_deterministic_and_positive_only():
    records = [r for r in load_records() if r.split == "test" and r.length == 150]
    first = select_positive_subset(records, 5)
    second = select_positive_subset(list(reversed(records)), 5)
    assert [r.record_id for r in first] == [r.record_id for r in second]
    assert all(r.label == 1 for r in first)
    assert len(first) == 5


def test_run_produces_rows_for_every_experiment(tmp_path, mini_config):
    result = run_experiment(
        mini_config, device="cpu", array_dir=tmp_path / "arrays",
        limit_models=1, verbose=False,
    )
    assert result["localization"], "Experiment A produced no rows"
    assert result["consistency"], "Experiment B produced no rows"
    assert result["relationship"], "Experiment C produced no rows"
    assert result["randomization_check"]
    assert result["array_manifest"][0]["weights_unchanged"] is True


def test_localization_rows_are_positives_only(tmp_path, mini_config):
    result = run_experiment(
        mini_config, device="cpu", array_dir=tmp_path / "arrays",
        limit_models=1, verbose=False,
    )
    assert {row["label"] for row in result["localization"]} == {1}
    assert all(row["evaluable"] for row in result["localization"])


def test_mutagenesis_is_restricted_to_the_declared_subset(tmp_path, mini_config):
    result = run_experiment(
        mini_config, device="cpu", array_dir=tmp_path / "arrays",
        limit_models=1, verbose=False,
    )
    ism_ids = {r["record_id"] for r in result["consistency"] if r["method"] == "ism"}
    assert len(ism_ids) == mini_config["positive_subset"]["size"]
    assert all(
        r["in_paired_subset"] for r in result["consistency"] if r["method"] == "ism"
    )


def test_checkpoint_verification_is_recorded(tmp_path, mini_config):
    result = run_experiment(
        mini_config, device="cpu", array_dir=tmp_path / "arrays",
        limit_models=1, verbose=False,
    )
    assert len(result["checkpoint_verification"]) == 12
    assert all(v["matches"] for v in result["checkpoint_verification"])


def test_results_are_reproducible_across_runs(tmp_path, mini_config):
    first = run_experiment(
        mini_config, device="cpu", array_dir=tmp_path / "a", limit_models=1, verbose=False
    )
    second = run_experiment(
        mini_config, device="cpu", array_dir=tmp_path / "b", limit_models=1, verbose=False
    )
    a = [r["precision_at_k"] for r in first["localization"]]
    b = [r["precision_at_k"] for r in second["localization"]]
    assert a == b


def test_random_reference_is_reported_for_every_length(tmp_path, mini_config):
    result = run_experiment(
        mini_config, device="cpu", array_dir=tmp_path / "arrays",
        limit_models=1, verbose=False,
    )
    assert set(result["random_reference"]) == {"150", "300"}
    assert result["random_reference"]["150"]["precision_at_k"] == pytest.approx(8 / 150)
