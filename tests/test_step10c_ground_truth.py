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
