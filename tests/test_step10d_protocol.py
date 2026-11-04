"""Step 10D final protocol — guards for the design and the decision."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pyarrow")

ROOT = Path(__file__).resolve().parents[1]
R10D = ROOT / "results" / "step_10d"
PROTO, STAT = R10D / "protocol_experiment.json", R10D / "protocol_statistics.json"
PRE, DESIGN = R10D / "preregistration_draft.json", R10D / "design.json"

from strandxai.step10d import estimand as E      # noqa: E402
from strandxai.step10d.oracle import explanation_error   # noqa: E402


def _s(p: Path):
    def boom(c):
        raise ValueError(c)
    return json.loads(p.read_text(), parse_constant=boom)


req_proto = pytest.mark.skipif(not PROTO.exists(), reason="protocol experiment not run")
req_stat = pytest.mark.skipif(not STAT.exists(), reason="statistics not computed")
req_design = pytest.mark.skipif(not DESIGN.exists(), reason="design not written")


# --- 1. consensus is not a confidence interval --------------------------

def test_consensus_requires_unanimity_and_is_not_an_interval():
    r = {"a": np.array([1.0, 0.1, 0.6]), "b": np.array([0.9, 0.2, 0.4])}
    c = E.operator_consensus_labels(r, tau=0.5)
    assert c["labels"].tolist() == [1, 0, 0]   # the disagreeing position is masked, not labelled 1
    assert c["evaluable"].tolist() == [True, True, False]   # operators disagree on the third
    assert c["not_a_confidence_interval"] is True
    assert "unanimous" in c["rule"]


def test_half_range_is_not_a_standard_deviation():
    """The arithmetic behind the withdrawn uncertainty construct."""
    a, b = 0.004, 0.001
    half_range = abs(a - b) / 2
    sample_sd = abs(a - b) / np.sqrt(2)
    assert half_range != pytest.approx(sample_sd)
    assert half_range < sample_sd


def test_margin_widens_the_dead_band():
    r = {"a": np.linspace(0, 1, 400), "b": np.linspace(0, 1, 400)}
    tight = E.margin_consensus_labels(r, 0.5, 0.0)
    loose = E.margin_consensus_labels(r, 0.5, 0.5)
    assert loose["n_not_evaluable"] > tight["n_not_evaluable"]


# --- 2. the positive control --------------------------------------------

def test_quality_ladder_levels_do_not_saturate():
    """Weights >= 0.5 let the label dominate every draw and collapse the ladder."""
    rng = np.random.default_rng(0)
    lab = (rng.random(300) < 0.3).astype(int)
    lad = E.quality_ladder(lab, rng)
    errs = {k: explanation_error(lab, v, seed=1)["error"] for k, v in lad.items()}
    assert len(set(round(v, 6) for v in errs.values())) == len(errs)


def test_quality_ladder_is_recovered_monotonically():
    rng = np.random.default_rng(1)
    agg = {}
    for t in range(30):
        lab = (rng.random(300) < 0.3).astype(int)
        for k, v in E.quality_ladder(lab, rng).items():
            agg.setdefault(k, []).append(explanation_error(lab, v, seed=t)["error"])
    out = E.ladder_is_ordered({k: float(np.mean(v)) for k, v in agg.items()})
    assert out["monotone"] is True and out["inversions"] == 0


@req_proto
def test_benchmark_passes_its_own_positive_control():
    d = _s(PROTO)["quality_ladder"]["ordering"]
    assert d["monotone"] is True
    assert d["concordance"] == 1.0


# --- 3. denominators and fragility --------------------------------------

@req_proto
def test_all_three_denominators_are_reported_per_fold():
    for f in _s(PROTO)["folds"]:
        if "fraction_evaluable" not in f:
            continue
        for k in ("n_positive", "n_negative", "n_not_evaluable", "isolates_evaluable"):
            assert k in f, (f["country"], k)


@req_stat
def test_protocol_fragility_is_recorded():
    s = _s(STAT)
    assert s["folds_with_usable_aurc"] < s["folds_total"]
    assert len(s["fragile_folds"]) == s["folds_total"] - s["folds_with_usable_aurc"]


@req_proto
def test_operators_are_only_moderately_concordant():
    rhos = [f["operator_rank_agreement"] for f in _s(PROTO)["folds"]
            if "operator_rank_agreement" in f]
    assert len(rhos) >= 10
    assert 0.3 < float(np.mean(rhos)) < 0.9     # different estimands, not duplicates


@req_proto
def test_masking_with_n_shifts_predictions_more_than_substitution():
    d = _s(PROTO)
    assert d["n_token_frequency"] < 1e-3               # N is effectively absent
    assert d["ood"]["ratio"] > 1.2                     # and masking inflates reliance


# --- 4. pre-registration -------------------------------------------------

@pytest.mark.skipif(not PRE.exists(), reason="pre-registration not written")
def test_preregistration_fixes_the_required_items():
    p = _s(PRE)
    assert p["minimum_meaningful_improvement"]["delta_aurc"] == 0.05
    assert "random ranking" in " ".join(b["name"] for b in p["baselines"])
    assert "calibration" in p["score_directions"]["rule"]
    assert p["positive_control_gate"].startswith("the metric must order")
    assert any("sealed test" in x for x in p["prohibitions"])
    assert any("not evidence of methodological novelty" in x.lower() for x in p["prohibitions"])


# --- 6-7. the decision ---------------------------------------------------

@req_design
def test_occlusion_does_not_beat_free_confidence():
    g = _s(DESIGN)["final_protocol"]["gates"]
    assert g["G3_signal_exists"]["status"] == "PASS"
    g4 = g["G4_headroom_above_free_baseline"]
    assert g4["status"] == "FAIL"
    assert abs(g4["evidence"]["mean"]) < 0.01
    assert g4["evidence"]["excludes_zero"] is False
    assert g4["shortfall_factor"] > 10


@req_design
def test_decision_is_nogo_and_distinguishes_feasibility_from_novelty():
    f = _s(DESIGN)["final_protocol"]["decision"]
    assert f["strandguard"] == "NO-GO"
    assert "SUBSTANTIVE" in f["character_of_this_negative"]
    assert "already captured by" in f["feasibility_is_not_novelty"]


@req_design
def test_no_adequate_confirmatory_dataset_is_claimed():
    c = _s(DESIGN)["final_protocol"]["confirmatory_data_audit"]
    assert c["only_genuinely_unused_country"]["clusters"] == 1
    assert "no adequate confirmatory dataset" in c["verdict"]
    assert _s(DESIGN)["final_protocol"]["gates"]["G5_confirmatory_data"]["status"] == "FAIL"


@req_design
def test_status_is_exploratory_and_nothing_is_frozen():
    s = _s(DESIGN)["final_protocol"]["status"]
    assert "EXPLORATORY" in s and "no confirmatory protocol frozen" in s
