"""Step 10B — protocol and implementation guards.

These tests encode the safeguards the step must not violate: the sealed test
partition, fold-local feature fitting, neighbour purging, explicit
missingness, and the distinction between orientation-normalised variant
models and sequence models when reverse-complement consistency is discussed.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("sklearn")

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "step_10b"
WORK = Path(os.environ.get("WORK", "/nonexistent"))

from strandxai.step10a import postprocess as pp          # noqa: E402
from strandxai.step10a import regions as rg              # noqa: E402
from strandxai.step10b import data as D                  # noqa: E402
from strandxai.step10b import metrics as M               # noqa: E402
from strandxai.step10b import models as Mo               # noqa: E402

requires_prep = pytest.mark.skipif(
    not (RESULTS / "preparation.json").exists(), reason="Step 10B preparation not run")


# --- metrics ------------------------------------------------------------

def test_auroc_matches_known_value():
    y = np.array([0, 0, 1, 1]); p = np.array([0.1, 0.4, 0.35, 0.8])
    assert abs(M.auroc(y, p) - 0.75) < 1e-12


def test_auroc_handles_ties():
    y = np.array([0, 1, 0, 1]); p = np.array([0.5, 0.5, 0.5, 0.5])
    assert abs(M.auroc(y, p) - 0.5) < 1e-12


def test_balanced_accuracy_and_confusion_agree():
    y = np.array([0, 0, 1, 1]); p = np.array([0.1, 0.9, 0.2, 0.8])
    s = M.at_threshold(y, p, 0.5)
    assert (s["tp"], s["fp"], s["tn"], s["fn"]) == (1, 1, 1, 1)
    assert abs(s["balanced_accuracy"] - 0.5) < 1e-12


def test_perfect_and_inverted_predictions():
    y = np.array([0, 0, 1, 1])
    assert M.auroc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert M.auroc(y, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0


def test_calibration_is_zero_for_a_perfectly_calibrated_predictor():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 20000)
    y = (rng.uniform(0, 1, 20000) < p).astype(int)
    assert M.calibration(y, p)["expected_calibration_error"] < 0.02


# --- feature fitting is fold-local --------------------------------------

def test_feature_fitting_never_reads_outside_the_training_fold():
    vocab_pos = np.array([100, 200, 300, 400])
    rows = [np.array([0]), np.array([1]), np.array([2]), np.array([3])]
    indel = [np.array([], dtype=np.int32) for _ in range(4)]
    masks = {"rpoB": np.zeros(4, bool), "control": np.zeros(4, bool)}
    spec = Mo.FeatureSpec(name="gw", use_rpob=False, use_genome_wide=True,
                          genome_wide_min_freq=0.1, use_rpob_indels=False)
    ff = Mo.fit_features(spec, np.array([0, 1]), rows, indel, vocab_pos, masks)
    # features 2 and 3 exist only outside the training fold
    assert set(ff.columns.tolist()) == {0, 1}


def test_unseen_training_features_are_dropped():
    vocab_pos = np.array([100, 200])
    rows = [np.array([0]), np.array([0])]
    indel = [np.array([], dtype=np.int32)] * 2
    masks = {"rpoB": np.ones(2, bool), "control": np.zeros(2, bool)}
    ff = Mo.fit_features(Mo.FeatureSpec(use_rpob_indels=False),
                         np.array([0, 1]), rows, indel, vocab_pos, masks)
    assert set(ff.columns.tolist()) == {0}


def test_design_matrix_encodes_missingness_separately():
    vocab_pos = np.array([100, 200])
    rows = [np.array([0]), np.array([], dtype=np.int32)]
    missing = [np.array([], dtype=np.int32), np.array([100])]
    indel = [np.array([], dtype=np.int32)] * 2
    masks = {"rpoB": np.ones(2, bool), "control": np.zeros(2, bool)}
    ff = Mo.fit_features(Mo.FeatureSpec(use_rpob_indels=False),
                         np.array([0]), rows, indel, vocab_pos, masks)
    X = Mo.design_matrix(ff, np.array([0, 1]), rows, missing, indel, vocab_pos)
    n = len(ff.columns)
    assert X[0, 0] == 1.0 and X[0, n] == 0.0      # alt present, not missing
    assert X[1, 0] == 0.0 and X[1, n] == 1.0      # absent AND flagged missing
    assert X.shape[1] == ff.width


# --- reverse complement --------------------------------------------------

def test_rc_sequence_is_an_involution_and_maps_n_to_n():
    seq = np.array([[0, 1, 2, 3, 4]], dtype=np.uint8)
    rc = Mo.rc_sequence(seq)
    assert rc.tolist() == [[4, 0, 1, 2, 3]]
    assert Mo.rc_sequence(rc).tolist() == seq.tolist()


def test_rc_channel_permutation_is_a_complement():
    assert Mo.RC_CHANNEL[0] == 3 and Mo.RC_CHANNEL[3] == 0   # A<->T
    assert Mo.RC_CHANNEL[1] == 2 and Mo.RC_CHANNEL[2] == 1   # C<->G
    assert Mo.RC_CHANNEL[4] == 4                             # N->N


# --- transparent rules ---------------------------------------------------

def test_rrdr_rule_region_is_the_published_span():
    pos = Mo.rrdr_positions()
    assert min(pos) == 761082 and max(pos) == 761162
    assert len(pos) == 81          # 27 codons


def test_rule_predict_fires_only_on_target_positions():
    vocab_pos = np.array([761100, 999999])
    rows = [np.array([0]), np.array([1]), np.array([], dtype=np.int32)]
    out = Mo.rule_predict(rows, vocab_pos, Mo.rrdr_positions())
    assert out.tolist() == [1, 0, 0]


# --- cohort construction -------------------------------------------------

@requires_prep
def test_preparation_cohort_arithmetic():
    d = json.loads((RESULTS / "preparation.json").read_text())
    a = d["cohort_audit"]
    assert a["eligible_cohort"] == 28824
    assert a["leakage_threshold_snps"] == 12
    assert (a["eligible_cohort"] - a["excluded_leakage_purge"]
            - a["excluded_missing_variant_data"]) == a["primary_cohort"]
    dev = d["by_partition"]["development"]
    tst = d["by_partition"]["test"]
    assert dev["n"] + tst["n"] == a["primary_cohort"]
    assert set(tst["countries"]) == {"China", "India", "Italy", "Vietnam"}
    assert set(dev["countries"]).isdisjoint(tst["countries"])


@requires_prep
def test_folds_hold_out_whole_countries_and_purge_neighbours():
    d = json.loads((RESULTS / "preparation.json").read_text())
    folds = d["folds"]
    assert len(folds) == 11
    assert len({f["country"] for f in folds}) == 11
    # purging must actually happen somewhere, else the guard is inert
    assert sum(f["neighbours_purged_from_train"] for f in folds) > 0


@requires_prep
def test_sequence_matrix_has_the_rpob_length():
    d = json.loads((RESULTS / "preparation.json").read_text())
    assert d["sequence_shape"][1] == rg.RPOB.length == 3519
    assert d["sequence_shape"][0] == d["cohort_audit"]["primary_cohort"]


# --- protocol guards -----------------------------------------------------

@pytest.mark.skipif(not (RESULTS / "cv_folds.json").exists(), reason="CV not run")
def test_cv_results_cover_every_development_country():
    folds = json.loads((RESULTS / "cv_folds.json").read_text())
    prep = json.loads((RESULTS / "preparation.json").read_text())
    dev_countries = set(prep["by_partition"]["development"]["countries"])
    for model in {r["model"] for r in folds}:
        got = {r["fold"] for r in folds if r["model"] == model}
        assert got == dev_countries, model


@pytest.mark.skipif(not (RESULTS / "test_results.json").exists(), reason="test not run")
def test_test_evaluation_requires_a_frozen_protocol():
    assert (RESULTS / "frozen_protocol.json").exists()
    r = json.loads((RESULTS / "test_results.json").read_text())
    assert r["frozen_protocol"]["selection_data"].startswith("development partition only")


@pytest.mark.skipif(not (RESULTS / "test_results.json").exists(), reason="test not run")
def test_variant_models_do_not_claim_rc_consistency():
    r = json.loads((RESULTS / "test_results.json").read_text())
    for name, rc in r.get("rc_consistency", {}).items():
        if name.startswith("cnn"):
            assert rc["agreement"] is not None
            assert "sequence" in rc["representation"]
        else:
            assert rc["agreement"] is None
            assert "vacuous" in rc["note"]


# --- results guards ------------------------------------------------------

@pytest.mark.skipif(not (RESULTS / "test_results.json").exists(), reason="test not run")
def test_every_frozen_model_was_scored_once_on_test():
    frozen = json.loads((RESULTS / "frozen_protocol.json").read_text())
    r = json.loads((RESULTS / "test_results.json").read_text())
    assert set(r["models"]) == {v["model"] for v in frozen["selected_per_family"].values()}
    for name, m in r["models"].items():
        assert m["test"]["n"] == 7949, name


@pytest.mark.skipif(not (RESULTS / "rc_diagnosis.json").exists(), reason="diagnosis not run")
def test_unaugmented_cnn_collapses_to_one_class_on_reverse_complement():
    """Explains why RC agreement falls below chance rather than to it."""
    d = json.loads((RESULTS / "rc_diagnosis.json").read_text())
    un, aug = d["unaugmented"], d["rc_augmented"]
    # it is not random disagreement: the model answers one class with confidence
    assert un["reverse_complement_positive_rate"] > 0.95
    assert un["mean_prob_reverse_complement"] > 0.95
    # and agreement therefore equals the FORWARD positive rate
    assert un["agreement_equals_forward_positive_rate"] is True
    assert un["agreement"] < 0.5
    # augmentation removes it at no discrimination cost
    assert aug["agreement"] > 0.95
    assert abs(aug["auroc_forward"] - un["auroc_forward"]) < 0.02


@pytest.mark.skipif(not (RESULTS / "cv_summary.json").exists(), reason="CV not run")
def test_rc_augmentation_raises_agreement_in_every_seed():
    s = json.loads((RESULTS / "cv_summary.json").read_text())
    un = [s[k]["rc_agreement"]["mean"] for k in s if k.startswith("cnn:")]
    aug = [s[k]["rc_agreement"]["mean"] for k in s if k.startswith("cnn_rc:")]
    assert len(un) == 3 and len(aug) == 3
    assert max(un) < min(aug)
    assert np.mean(un) < 0.55          # unaugmented at or below chance
    assert np.mean(aug) > 0.85


@pytest.mark.skipif(not (RESULTS / "sensitivity_analyses.json").exists(),
                    reason="sensitivity not run")
def test_sensitivity_scenarios_do_not_change_the_conclusion():
    d = json.loads((RESULTS / "sensitivity_analyses.json").read_text())
    assert d["sensitivity_580"]["n_train"] < d["primary"]["n_train"]
    assert abs(d["delta_auroc"]) < 0.01
    assert abs(d["high_callability_training_only"]["auroc"] - d["primary"]["auroc"]) < 0.01


@pytest.mark.skipif(not (RESULTS / "cv_summary.json").exists(), reason="CV not run")
def test_catalogue_rule_does_not_beat_the_catalogue_free_rule_materially():
    s = json.loads((RESULTS / "cv_summary.json").read_text())
    who = s["rule_who_catalogue"]["auroc"]["mean"]
    rrdr = s["rule_rrdr"]["auroc"]["mean"]
    assert abs(who - rrdr) < 0.05          # far inside the fold-to-fold sd
    assert s["rule_who_catalogue"]["auprc"]["mean"] <= s["rule_rrdr"]["auprc"]["mean"]
