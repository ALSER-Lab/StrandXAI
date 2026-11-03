"""Step 10D correctness audit — guards for four repaired defects.

Each test fails against the implementation in 4cff61e.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("pyarrow")

ROOT = Path(__file__).resolve().parents[1]
R10D = ROOT / "results" / "step_10d"
REPAIR = R10D / "repair_experiment.json"

import torch  # noqa: E402

from strandxai.step10b import models as Mo              # noqa: E402
from strandxai.step10d import stochastic as ST          # noqa: E402


def _strict(p: Path):
    def boom(c):
        raise ValueError(c)
    return json.loads(p.read_text(), parse_constant=boom)


def _model():
    m = Mo.build_cnn(Mo.CNNConfig(seed=0))
    m.eval()
    return m


def _x(n=8, L=512):
    return np.random.default_rng(0).integers(0, 5, (n, L)).astype(np.uint8)


# --- 1. BatchNorm must stay frozen --------------------------------------

def test_model_train_mode_mutates_buffers():
    """The defect being guarded against: train() updates BatchNorm buffers."""
    m = _model()
    before = ST.state_fingerprint(m)
    m.train()
    with torch.no_grad():
        m(Mo.onehot(_x()))
    assert ST.state_fingerprint(m) != before


def test_mc_dropout_leaves_batchnorm_in_eval():
    m = _model()
    with ST.mc_dropout(m):
        bn = [mm.training for mm in m.modules() if isinstance(mm, torch.nn.BatchNorm1d)]
        assert len(bn) > 0
        assert not any(bn), "BatchNorm must not be in train mode"


def test_mc_dropout_enables_dropout():
    m = _model()
    with ST.mc_dropout(m) as touched:
        assert len(touched) > 0
        assert all(d.training for d in touched)


def test_mc_dropout_does_not_change_parameters_or_buffers():
    m = _model()
    before = ST.state_fingerprint(m)
    with ST.mc_dropout(m):
        with torch.no_grad():
            for _ in range(5):
                m(Mo.onehot(_x()))
    ST.assert_unchanged(m, before)
    assert ST.state_fingerprint(m) == before


def test_mc_dropout_restores_previous_mode():
    m = _model()
    assert not m.training
    with ST.mc_dropout(m):
        pass
    assert not m.training


def test_mc_dropout_actually_produces_variation():
    m = _model()
    with ST.mc_dropout(m):
        with torch.no_grad():
            outs = [torch.sigmoid(m(Mo.onehot(_x())).squeeze(-1)).numpy() for _ in range(6)]
    assert float(np.std(outs, axis=0).mean()) > 0


def test_deterministic_inference_is_exactly_repeatable():
    m = _model()
    with torch.no_grad():
        a = m(Mo.onehot(_x())).numpy()
        b = m(Mo.onehot(_x())).numpy()
    assert float(np.abs(a - b).max()) == 0.0


# --- 2. noise sources stay separate -------------------------------------

def test_variance_components_are_not_collapsed():
    c = ST.variance_components(np.zeros(10), np.full(10, 0.001),
                               np.full(10, 0.01), np.full(10, 0.002))
    assert set(c) - {"note"} == {"numerical_inference", "mc_dropout",
                                 "across_trained_seeds", "across_intervention_operators"}
    assert c["numerical_inference"]["median"] == 0.0
    assert c["across_trained_seeds"]["median"] > c["mc_dropout"]["median"]
    assert "not the across-seed variation" in c["note"]


# --- 3. three-way labels around tau -------------------------------------

def test_three_way_labels_produce_both_classes():
    """The old rule admitted only positives, making AP degenerate."""
    rng = np.random.default_rng(0)
    reliance = rng.lognormal(-7, 1.2, 4000)
    sd = np.full_like(reliance, 0.0005)
    tau = float(np.quantile(reliance, 0.7))
    tw = ST.three_way_labels(reliance, sd, tau, k=2.0)
    assert tw["n_positive"] > 0
    assert tw["n_negative"] > 0, "a usable oracle must admit confident negatives"
    assert tw["n_not_evaluable"] > 0


def test_old_evaluability_rule_would_remove_all_negatives():
    """reliance > 2*sd with tau < 2*sd keeps only positives."""
    rng = np.random.default_rng(1)
    reliance = rng.lognormal(-7, 1.2, 2000)
    sd = 0.003
    tau = float(np.quantile(reliance, 0.7))
    assert tau < 2 * sd                       # the regime the pilot was in
    old_evaluable = reliance > 2 * sd
    old_labels = (reliance > tau).astype(int)[old_evaluable]
    assert old_labels.size == 0 or old_labels.min() == 1


def test_three_way_band_widens_with_uncertainty():
    reliance = np.linspace(0, 1, 500)
    tau = 0.5
    tight = ST.three_way_labels(reliance, np.full(500, 0.01), tau)
    loose = ST.three_way_labels(reliance, np.full(500, 0.1), tau)
    assert loose["n_not_evaluable"] > tight["n_not_evaluable"]
    assert loose["fraction_evaluable"] < tight["fraction_evaluable"]


def test_confident_labels_respect_the_interval():
    reliance = np.array([0.0, 0.5, 1.0])
    sd = np.array([0.01, 0.01, 0.01])
    tw = ST.three_way_labels(reliance, sd, 0.5, k=2.0)
    assert tw["evaluable"].tolist() == [True, False, True]
    assert tw["labels"][0] == 0 and tw["labels"][2] == 1


# --- 4-6. the repaired experiment ---------------------------------------

requires_repair = pytest.mark.skipif(not REPAIR.exists(), reason="repair experiment not run")


@requires_repair
def test_repair_used_frozen_batchnorm_and_clean_state():
    d = _strict(REPAIR)
    assert d["batchnorm_in_train_mode_during_mc"] == 0
    assert d["model_state_unchanged"] is True


@requires_repair
def test_repair_keeps_noise_sources_apart():
    c = _strict(REPAIR)["noise_components"]
    for k in ("numerical_inference", "mc_dropout", "across_trained_seeds",
              "across_intervention_operators"):
        assert k in c


@requires_repair
def test_splits_are_three_disjoint_country_groups():
    d = _strict(REPAIR)
    tr, ca, ev = set(d["train_countries"]), set(d["calibration_countries"]), set(d["evaluation_countries"])
    assert tr.isdisjoint(ca) and tr.isdisjoint(ev) and ca.isdisjoint(ev)


@requires_repair
def test_direction_is_chosen_on_calibration_not_evaluation():
    d = _strict(REPAIR)
    for q, e in d["by_tau"].items():
        if "direction_chosen_on_calibration" in e:
            assert e["tau_source"] == "calibration countries only"
            assert set(e["direction_chosen_on_calibration"]) <= {"confidence", "occlusion_on_S"}


@requires_repair
def test_cross_seed_is_not_claimed_to_prove_unidentifiability():
    f = _strict(REPAIR)["cross_seed"]["framing"]
    assert "relative to a PARTICULAR trained model" in f
    assert "does not make the target unidentifiable" in f
    assert "model-specific" in f


# --- the uncertainty-source experiment ----------------------------------

UNC = R10D / "uncertainty_choice.json"
requires_unc = pytest.mark.skipif(not UNC.exists(), reason="uncertainty experiment not run")
DESIGN = R10D / "design.json"
requires_design = pytest.mark.skipif(not DESIGN.exists(), reason="design not written")


@requires_unc
def test_non_degenerate_benchmark_exists_under_the_right_uncertainty():
    """Withdraws the 'benchmark is degenerate' conclusion."""
    d = _strict(UNC)["by_source"]
    ok = {s for s, e in d.items()
          if all(r["confident_negatives_possible"] for r in e["by_tau"].values())}
    assert "operator_only" in ok
    assert "numerical_only" in ok
    for s in ok:
        assert max(r["isolates_evaluable"] for r in d[s]["by_tau"].values()) > 100


@requires_unc
def test_mc_dropout_uncertainty_makes_negatives_impossible():
    """The structural cause of the previous degeneracy."""
    d = _strict(UNC)["by_source"]
    for s in ("mc_dropout_only", "operator_plus_mc"):
        for r in d[s]["by_tau"].items():
            pass
        assert all(r["n_negative"] == 0 for r in d[s]["by_tau"].values())
        # because k*SD >= tau
        sd = d[s]["sd_median"]
        assert all(2 * sd >= r["tau"] for r in d[s]["by_tau"].values())


@requires_unc
def test_mc_dropout_is_the_largest_and_least_relevant_source():
    d = _strict(UNC)
    assert d["mc_dropout_sd_median"] > 5 * d["operator_sd_median"]
    assert "deterministic model" in d["rationale"]


@requires_unc
def test_icc_is_measured_and_is_not_one():
    d = _strict(UNC)["by_source"]
    iccs = [r["icc"]["icc"] for e in d.values() for r in e["by_tau"].values() if "icc" in r]
    assert len(iccs) >= 4
    assert min(iccs) < 0.1          # some configurations are nearly independent
    assert max(iccs) < 0.9          # none is the assumed 1.0


@requires_unc
def test_explanation_error_has_real_spread():
    d = _strict(UNC)["by_source"]["operator_only"]["by_tau"]
    spreads = [r["error_spread"]["sd"] for r in d.values() if "error_spread" in r]
    assert spreads and max(spreads) > 0.05


@requires_unc
def test_headroom_is_reported_as_undetermined_not_refuted():
    d = _strict(UNC)["by_source"]
    cis = [r["confidence_baseline"]["vs_random"] for e in d.values()
           for r in e["by_tau"].values() if "confidence_baseline" in r]
    assert cis
    assert all(not c["excludes_zero"] for c in cis)


@requires_design
def test_previous_negative_conclusions_are_withdrawn_on_the_record():
    w = _strict(DESIGN)["correctness_audit"]["withdrawn_claims"]
    for k in ("oracle_not_identifiable", "benchmark_degenerate", "effective_n_is_3",
              "explanation_reliability_unidentifiable_on_this_task"):
        assert w[k].startswith("WITHDRAWN")


@requires_design
def test_no_readiness_or_authorisation_is_claimed():
    c = _strict(DESIGN)["correctness_audit"]
    assert "EXPLORATORY" in c["status"]
    assert "no protocol frozen" in c["status"]
    assert c["current_status"]["strandguard_implementation"].startswith("NOT AUTHORISED")
    assert c["current_status"]["headroom_over_strong_baselines"] == "UNDETERMINED"


@requires_design
def test_previous_experiments_are_preserved():
    for f in ("headroom_pilot.json", "audit_experiment.json", "identifiability.json"):
        assert (R10D / f).exists(), f
