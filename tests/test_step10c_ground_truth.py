"""Step 10B claim audit + Step 10C feasibility guards."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pyarrow")

ROOT = Path(__file__).resolve().parents[1]
R10B = ROOT / "results" / "step_10b"
R10C = ROOT / "results" / "step_10c"

from strandxai.step10a.regions import RPOB, RRDR_CODONS, SENTINEL_CODONS   # noqa: E402
from strandxai.step10b import metrics as M                                  # noqa: E402


# --- JSON validity -------------------------------------------------------

def _strict(path: Path):
    def boom(c):
        raise ValueError(f"non-standard JSON constant: {c}")
    return json.loads(path.read_text(), parse_constant=boom)


@pytest.mark.parametrize("name", ["test_results.json", "cv_summary.json",
                                  "preparation.json", "frozen_protocol.json"])
def test_step10b_results_are_strict_json(name):
    p = R10B / name
    if not p.exists():
        pytest.skip(f"{name} not present")
    _strict(p)          # raises on NaN / Infinity


def test_json_safe_replaces_nan_and_inf():
    out = M.json_safe({"a": float("nan"), "b": float("inf"),
                       "c": [float("-inf"), 1.5], "d": {"e": float("nan")}})
    assert out == {"a": None, "b": None, "c": [None, 1.5], "d": {"e": None}}
    json.dumps(out, allow_nan=False)        # must not raise


def test_json_safe_preserves_finite_values_and_numpy_types():
    out = M.json_safe({"f": np.float64(0.25), "i": np.int64(3), "b": np.bool_(True)})
    assert out == {"f": 0.25, "i": 3, "b": True}


# --- marginal-aware agreement -------------------------------------------

def test_kappa_is_zero_when_one_orientation_collapses():
    """The defect: a degenerate marginal makes raw agreement uninformative."""
    p_f = np.concatenate([np.ones(250), np.zeros(750)])
    p_r = np.ones(1000)                      # collapsed to positive
    s = M.orientation_agreement(p_f, p_r)
    assert s["reverse_positive_rate"] == 1.0
    assert s["reverse_prediction_collapsed"] is True
    assert abs(s["cohens_kappa"]) < 1e-9
    # raw agreement equals the forward positive rate, not 0.5
    assert abs(s["observed_agreement"] - 0.25) < 1e-9
    assert abs(s["expected_agreement_under_marginals"] - 0.25) < 1e-9
    assert s["agreement_minus_naive"] < 0      # "below chance" under the wrong baseline


def test_kappa_is_one_for_identical_predictions():
    p = np.array([0.9, 0.1, 0.8, 0.2])
    s = M.orientation_agreement(p, p)
    assert abs(s["cohens_kappa"] - 1.0) < 1e-9
    assert s["observed_agreement"] == 1.0


def test_orientation_agreement_reports_reverse_auroc():
    y = np.array([0, 0, 1, 1])
    fwd = np.array([0.1, 0.2, 0.8, 0.9])
    rev = np.array([0.9, 0.8, 0.2, 0.1])     # ranking inverted
    s = M.orientation_agreement(fwd, rev, y)
    assert s["auroc_forward"] == 1.0
    assert s["auroc_reverse"] == 0.0
    assert abs(s["auroc_lost_under_reverse"] - 1.0) < 1e-12


@pytest.mark.skipif(not (R10B / "rc_marginal_audit.json").exists(),
                    reason="RC marginal audit not run")
def test_reverse_auroc_collapses_only_without_augmentation():
    d = _strict(R10B / "rc_marginal_audit.json")
    un = d["by_setting"]["unaugmented"]
    aug = d["by_setting"]["rc_augmented"]
    # forward performance is indistinguishable between the two settings
    assert abs(un["mean"]["auroc_forward"] - aug["mean"]["auroc_forward"]) < 0.01
    # the reverse orientation is where they diverge
    assert un["mean"]["auroc_reverse"] < 0.6
    assert aug["mean"]["auroc_reverse"] > 0.95
    # and every unaugmented seed collapsed its reverse marginal
    assert un["collapsed_in_all_seeds"] is True
    # kappa carried no information
    assert abs(un["mean"]["cohens_kappa"]) < 1e-6


@pytest.mark.skipif(not (R10B / "species_sensitivity.json").exists(),
                    reason="species sensitivity not run")
def test_species_shortcut_is_negligible():
    d = _strict(R10B / "species_sensitivity.json")
    for name, e in d["by_model"].items():
        assert abs(e["delta_auroc_excluding_non_mtb"]) < 0.01, name
    assert "no model was retrained" in d["note"]


# --- Step 10C ------------------------------------------------------------

@pytest.mark.skipif(not (R10C / "feasibility.json").exists(), reason="10C not run")
def test_feasibility_verdicts_are_recorded():
    d = _strict(R10C / "feasibility.json")
    v = d["verdicts"]
    assert v["mycobacterial_functional_assays"] == "NO-GO"
    assert v["rpob_dms"].startswith("CONDITIONAL")
    assert v["reg_seq"].startswith("GO")
    assert v["step_10d"].startswith("CONDITIONAL")


@pytest.mark.skipif(not (R10C / "feasibility.json").exists(), reason="10C not run")
def test_reg_seq_is_marked_rc_invalid_and_rpob_rc_valid():
    """The distinction that keeps Step 10D from manufacturing a false negative."""
    d = _strict(R10C / "feasibility.json")
    assert d["datasets"]["reg_seq"]["rc_invariance_biologically_valid"] is False
    assert "directional" in d["datasets"]["reg_seq"]["rc_invariance_note"]
    assert d["datasets"]["rpob_dms"]["rc_invariance_biologically_valid"] is True


@pytest.mark.skipif(not (R10C / "feasibility.json").exists(), reason="10C not run")
def test_independence_from_cryptic_and_who_is_explicit():
    d = _strict(R10C / "feasibility.json")
    for name in ("rpob_dms", "reg_seq"):
        assert d["datasets"][name]["independent_of_cryptic"] is True
        assert d["datasets"][name]["independent_of_who"] is True
    assert d["datasets"]["mycobacterial_functional_assays"]["independent_of_who"] is False


@pytest.mark.skipif(not (R10C / "feasibility.json").exists(), reason="10C not run")
def test_step_10d_keeps_the_not_evaluable_discipline():
    d = _strict(R10C / "feasibility.json")["step_10d_proposal"]
    assert "own denominator" in d["not_evaluable_rule"]
    assert "risk-coverage" in d["primary_evaluation"]
    assert any("random flagging" in b for b in d["baselines"])
    conds = " ".join(d["conditions"])
    assert "never test RC invariance on Reg-Seq" in conds
    assert "agreement, never correctness" in conds


# --- coordinate chain ----------------------------------------------------

@pytest.mark.skipif(not (R10C / "coordinate_overlap.json").exists(), reason="10C not run")
def test_coordinate_chain_reproduces_the_canonical_rrdr():
    d = _strict(R10C / "coordinate_overlap.json")["coordinate_chain"]
    assert d["genome_to_uniprot_offset"] == 6
    assert d["uniprot_extra_n_terminal_residues"] == "MLEGCI"
    assert d["remainder_identical"] is True
    assert d["rrdr_genome_codons"] == list(RRDR_CODONS)
    # the independent check: the chain must land on the textbook E. coli RRDR
    assert d["rrdr_ecoli_codons"] == [507, 533]
    assert d["verified_sentinels"] == {k: v for k, v in
                                       {str(a): b for a, b in SENTINEL_CODONS.items()}.items()}


@pytest.mark.skipif(not (R10C / "coordinate_overlap.json").exists(), reason="10C not run")
def test_feature_overlap_concentrates_in_the_rrdr():
    d = _strict(R10C / "coordinate_overlap.json")["step10b_feature_space"]
    assert d["rrdr_codons_covered"] == 26 and d["rrdr_codons_total"] == 27
    assert 0 < d["fraction_inside_rrdr"] < 0.5
    assert d["features_inside_rrdr"] < d["rpoB_snv_features"]


# --- Step 10C follow-up: what the data actually contains ------------------

FOLLOWUP = R10C / "pilot_feasibility.json"
requires_followup = pytest.mark.skipif(not FOLLOWUP.exists(),
                                       reason="Step 10C follow-up not run")


@requires_followup
def test_rpob_dms_has_no_rifampicin_measurement():
    """The reason the rifampicin ground-truth axis is withdrawn."""
    d = _strict(FOLLOWUP)["rpob_dms"]
    assert d["source_data_retrieved"] is True
    assert d["mentions_rifampicin"] is False
    assert not any("ifampicin" in q for q in d["measured_quantities"])
    # coverage was never the problem
    assert d["rrdr_positions_covered"] == d["rrdr_positions_total"] == 27


@requires_followup
def test_growth_fitness_is_never_labelled_resistance():
    d = _strict(FOLLOWUP)
    assert d["verdicts"]["rpob_dms_rifampicin"] == "NO-GO"
    assert "must not be read as resistance" in d["rpob_dms"]["conclusion"]
    assert "phenotype" in d["evaluation_targets"]["A_biological_relevance"]["must_state"]


@requires_followup
def test_zhao_2024_is_recorded_as_existing_but_unobtainable():
    d = _strict(FOLLOWUP)["zhao_2024"]
    assert d["organism"].startswith("Mycobacterium")
    assert d["europepmc_open_access"] is False
    assert d["has_supplementary_indexed"] is False
    assert d["accession_found"] is False
    # the Unpaywall discrepancy must stay on the record
    assert d["unpaywall_said_hybrid_oa"] is True
    assert "paywall" in d["unpaywall_correction"]


@requires_followup
def test_footprint_threshold_label_is_withdrawn():
    d = _strict(FOLLOWUP)
    assert d["verdicts"]["reg_seq_footprint_threshold"] == "WITHDRAWN"
    rs = d["reg_seq"]
    assert rs["footprint_threshold_viable"] is False
    n = rs["footprint_noise_analysis"]
    # mutual information cannot be negative, so negatives measure noise
    assert n["fraction_negative"] > 0.3
    assert n["median_evaluable_positions_per_profile_at_2x_noise"] <= 5


@requires_followup
def test_binding_window_label_is_viable_and_quantified():
    d = _strict(FOLLOWUP)
    assert d["verdicts"]["reg_seq_binding_windows"] == "GO"
    p = d["pilot_feasibility"]
    assert p["evaluable_samples"] == 662
    assert p["positive_positions"] > 20000
    assert 0.1 < p["positive_rate"] < 0.5          # a sane class balance
    # the random baseline must equal the positive rate, not 0.5
    assert abs(p["random_baseline_precision"] - p["positive_rate"]) < 1e-9


@requires_followup
def test_reg_seq_bulk_artifacts_are_inferred_not_measured():
    rs = _strict(FOLLOWUP)["reg_seq"]
    assert rs["bulk_artifacts_are_inferred"] is True
    assert rs["raw_measurements_in_repo"] is False
    assert rs["worked_examples_with_raw_data"] == 1
    assert "PRJNA599253" in rs["raw_measurement_location"]


@requires_followup
def test_two_targets_are_defined_separately():
    t = _strict(FOLLOWUP)["evaluation_targets"]
    assert set(t) == {"A_biological_relevance", "B_model_faithfulness"}
    assert "measurable effects" in t["A_biological_relevance"]["question"]
    assert "actually relies on" in t["B_model_faithfulness"]["question"]
    # the circularity that the splits exist to prevent
    assert "occlusion" in t["B_model_faithfulness"]["circularity_risk"]


@requires_followup
def test_strandguard_cannot_define_its_own_labels():
    s = _strict(FOLLOWUP)["separation_requirements"]
    assert set(s) == {"mutation_level", "promoter_level", "feature_definition_ban"}
    assert "disjoint" in s["mutation_level"]
    assert "no promoter in two splits" in s["promoter_level"]
    ban = s["feature_definition_ban"]
    assert "no reliability feature computed from the label set" in ban
    assert "enforced by test" in ban


@requires_followup
def test_step_10d_conditions_carry_the_withdrawals():
    c = " ".join(_strict(FOLLOWUP)["step_10d_conditions"])
    assert "do not threshold information footprints" in c
    assert "never compute or report RC-based reliability on Reg-Seq" in c
    assert "never average them" in c
    assert "do not reuse the Step 10B sealed test partition" in c


@pytest.mark.skipif(not (R10C / "feasibility.json").exists(), reason="10C not run")
def test_earlier_verdicts_are_marked_superseded_not_deleted():
    d = _strict(R10C / "feasibility.json")
    assert "superseded_by" in d
    assert "verdict_changes" in d
    # the original verdicts stay on the record
    assert d["verdicts"]["rpob_dms"].startswith("CONDITIONAL")
