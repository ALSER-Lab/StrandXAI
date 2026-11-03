"""Step 10D design guards.

Step 10D is not implemented. These tests pin the design decisions that are
easy to erode during implementation: the family ban that stops StrandGuard
grading its own homework, the reclassification of Reg-Seq from ground truth
to proxy, and the effective-sample-size warning on the independent labels.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
R10D = ROOT / "results" / "step_10d"
DESIGN = R10D / "design.json"
PNAS = R10D / "pnas_independent_labels.json"


def _strict(p: Path):
    def boom(c):
        raise ValueError(f"non-standard JSON constant: {c}")
    return json.loads(p.read_text(), parse_constant=boom)


requires_design = pytest.mark.skipif(not DESIGN.exists(), reason="Step 10D design not written")
requires_pnas = pytest.mark.skipif(not PNAS.exists(), reason="PNAS labels not recorded")


# --- PNAS independent labels --------------------------------------------

@requires_pnas
def test_experimental_evidence_is_separated_from_clinical_association():
    d = _strict(PNAS)
    p = d["provenance_split"]
    # exact, not permissive: the file has no trailing newline, so wc -l was
    # one short and the two Origin classes must account for every data row
    assert p["s1_rows"] == 1393
    assert p["lab_generated"] + p["isolate"] == p["s1_rows"]
    assert p["lab_generated"] == 759 and p["isolate"] == 634
    # the Mtb evidence is overwhelmingly clinical, which is the circular kind
    assert p["mtb_isolate"] > 10 * p["mtb_lab_generated"]


@requires_pnas
def test_mtb_lab_references_predate_cryptic():
    refs = _strict(PNAS)["m_tuberculosis_specific"]["lab_references"]
    assert len(refs) >= 4
    for name, r in refs.items():
        assert int(r["year"]) < 2017, f"{name} does not predate CRyPTIC"


@requires_pnas
def test_independence_from_who_is_not_claimed():
    """Absence of a citation is not independence, and must not be reported as such."""
    ind = _strict(PNAS)["independence"]
    assert ind["from_cryptic"]["verdict"] == "INDEPENDENT"
    assert ind["from_who_catalogue"]["verdict"] == "NOT ESTABLISHED"
    assert "not independence" in ind["from_who_catalogue"]["why_this_is_weak"]
    assert "NOT a clean external check" in ind["from_who_catalogue"]["practical_consequence"]


@requires_pnas
def test_lab_evidence_maps_inside_our_rrdr_window():
    d = _strict(PNAS)["independent_experimental_evidence"]
    codons = d["mapped_genome_codons"]
    assert all(426 <= c <= 452 for c in codons)
    assert d["all_mapped_codons_inside_our_rrdr"] is True
    assert d["lab_only_substitutions"] > 0      # evidence not derivable from isolates


@requires_pnas
def test_compilation_caveat_is_recorded():
    d = _strict(PNAS)
    assert "COMPILATION" in d["source"]["caveat"].upper()
    assert any("compilation" in l.lower() for l in d["limitations"])


# --- Reg-Seq reclassification -------------------------------------------

@requires_design
def test_reg_seq_is_a_proxy_not_ground_truth():
    d = _strict(DESIGN)["reg_seq_reclassification"]
    assert d["corrected"] == "biological-concordance proxy"
    assert "ground truth" in d["previous"]
    assert "inferred" in d["reason"]
    assert d["forbidden_wording"] == "independent experimental ground truth"
    # the inference chain must show measurement is upstream of the label
    assert d["inference_chain"][0].startswith("sequencing counts (measured")
    assert all("inferred" in s for s in d["inference_chain"][1:])


# --- the family ban ------------------------------------------------------

@requires_design
def test_intervention_family_type_ban_is_withdrawn_as_incoherent():
    """The type-based ban forbade nothing: a zero-mask IS an occlusion."""
    d = _strict(DESIGN)
    w = d["intervention_family_ban_WITHDRAWN"]
    assert w["status"] == "WITHDRAWN"
    assert "not conceptually disjoint" in w["defect"]
    assert d["component_decisions"]["intervention_family_type_ban"].startswith("WITHDRAWN")


@requires_design
def test_separation_is_now_by_position_not_by_type():
    r = _strict(DESIGN)["separation_redesign"]
    assert r["primary_guarantee"].startswith("POSITION disjointness")
    assert "ONLY at label positions" in r["rule"]
    assert r["global_transforms"]["permitted"] is True
    assert "not label leakage" in r["global_transforms"]["condition"]


@requires_design
def test_leakage_is_distinguished_from_trivial_predictability():
    d = _strict(DESIGN)["separation_redesign"]["leakage_vs_trivial_predictability"]
    assert "reads the label" in d["leakage"]
    assert "NOT leakage" in d["trivial_predictability"]
    assert "headroom test" in d["trivial_predictability"]


def test_position_split_rejects_overlap():
    """The structural guarantee is enforced at construction."""
    import numpy as np

    from strandxai.step10d.oracle import PositionSplit, split_positions
    s = split_positions(500, seed=3, n_scoring=50, n_label=50)
    assert np.intersect1d(s.scoring, s.label).size == 0
    with pytest.raises(ValueError):
        PositionSplit(scoring=np.array([1, 2, 3]), label=np.array([3, 4, 5]))


@requires_design
def test_rc_family_is_restricted_to_tb():
    fam = _strict(DESIGN)["intervention_families"]
    assert "invalid on Reg-Seq" in fam["F_rc"]["restriction"]


@requires_design
def test_oracle_is_model_internal_and_not_biology():
    o = _strict(DESIGN)["oracle"]
    assert "biology-free" in o["nature"]
    assert "does this model rely on this position" in o["nature"]
    assert o["tau"].startswith("quantile of the training-unit")
    assert len(o["tau_sensitivity"]) == 3


# --- error target, leakage, baselines, splits ---------------------------

@requires_design
def test_error_target_keeps_the_not_evaluable_denominator():
    t = _strict(DESIGN)["explanation_error_target"]
    assert "AveragePrecision" in t["definition"]
    assert "own denominator" in t["not_evaluable_rule"]
    assert len(t["uncertainty"]) >= 3


@requires_design
def test_leakage_controls_cover_every_level():
    c = " ".join(_strict(DESIGN)["leakage_controls"])
    for level in ("position-level", "unit-level", "family-level", "threshold-level", "sealed data"):
        assert level in c


@requires_design
def test_the_hardest_baseline_is_present_and_named_as_decisive():
    b = _strict(DESIGN)["baselines"]
    ids = {x["id"] for x in b}
    assert ids == set(range(1, 8))
    hard = [x for x in b if x["id"] == 3][0]
    assert "occlusion on scoring positions" in hard["name"].lower()
    assert "decides" in hard["note"]
    assert any("random ranking" in x["name"] for x in b)


@requires_design
def test_splits_are_by_unit_and_positions_are_split_within_units():
    s = _strict(DESIGN)["splits"]
    assert s["reg_seq"]["unit"] == "promoter"
    assert s["tb"]["unit"] == "country"
    assert abs(sum([s["reg_seq"]["train"], s["reg_seq"]["calibration"],
                    s["reg_seq"]["test"]]) - 1.0) < 1e-9
    assert "scoring set S and label set L" in s["positions"]
    assert "not reused" in s["tb"]["note"]


# --- the honest contribution assessment ---------------------------------

@requires_design
def test_contribution_assessment_is_candid_about_headroom():
    a = _strict(DESIGN)["contribution_assessment"]
    assert "robustness" in a["strongly_supported"]
    assert "algorithm" in a["weakly_supported"]
    assert any("effective sample size" in r for r in a["reasons"])
    ht = a["headroom_test"]
    assert "correlation between reliance on S and reliance on L" in ht
    assert "cannot demonstrate a method contribution" in ht
    assert "pre-registered margin" in a["recommendation"]


@requires_design
def test_effective_sample_size_warning_is_explicit():
    d = _strict(DESIGN)
    w = d["effective_sample_size_warning"]
    assert "15 codons" in w and "not the" in w
    assert d["component_decisions"]["new_explanation_reliability_algorithm"].startswith("CONDITIONAL")


@requires_design
def test_withdrawn_and_nogo_decisions_are_carried_forward():
    c = _strict(DESIGN)["component_decisions"]
    assert c["reg_seq_footprint_threshold"].startswith("WITHDRAWN")
    assert c["rpob_dms_rifampicin"] == "NO-GO"
    assert c["zhao2024"] == "NO-GO"


# --- audit: oracle formalisation ----------------------------------------

def test_random_explanation_scores_zero_skill():
    """A prevalence correction alone would reward an uninformative explanation."""
    from strandxai.step10d.oracle import explanation_error
    rng = np.random.default_rng(0)
    skills = []
    for s in range(200):
        lab = (rng.random(40) < rng.uniform(0.1, 0.5)).astype(int)
        if lab.sum() in (0, 40):
            continue
        skills.append(explanation_error(lab, rng.random(40), seed=s)["skill"])
    assert abs(float(np.mean(skills))) < 0.05


def test_tied_attribution_does_not_inherit_label_order():
    """Index tie-breaking made a constant explanation look informative."""
    from strandxai.step10d.oracle import explanation_error
    rng = np.random.default_rng(1)
    skills = []
    for s in range(200):
        lab = (rng.random(40) < 0.3).astype(int)
        if lab.sum() == 0:
            continue
        skills.append(explanation_error(lab, np.full(40, 0.5), seed=s)["skill"])
    assert abs(float(np.mean(skills))) < 0.05


def test_zero_positive_isolate_is_not_evaluable():
    from strandxai.step10d.oracle import explanation_error
    e = explanation_error(np.zeros(10, int), np.random.default_rng(0).random(10))
    assert e["evaluable"] is False and e["n_positive"] == 0
    f = explanation_error(np.ones(10, int), np.random.default_rng(0).random(10))
    assert f["evaluable"] is False


def test_tau_comes_from_training_units():
    from strandxai.step10d.oracle import reliance_threshold
    tr = np.linspace(0, 1, 101)
    assert abs(reliance_threshold(tr, 0.8) - 0.8) < 1e-9


# --- audit: pilot machinery ---------------------------------------------

def test_risk_coverage_prefers_an_informative_ranking():
    from strandxai.step10d.pilot import risk_coverage
    rng = np.random.default_rng(0)
    err = rng.random(200)
    good = -err + rng.normal(0, 0.05, 200)
    assert risk_coverage(good, err)["aurc"] < risk_coverage(rng.random(200), err)["aurc"]


def test_effective_sample_size_collapses_to_cluster_count():
    from strandxai.step10d.pilot import effective_sample_size
    g = np.repeat(np.arange(5), 100)
    ess = effective_sample_size(g, within_cluster_corr=1.0)
    assert ess["n_rows"] == 500 and ess["n_clusters"] == 5
    assert abs(ess["effective_n"] - 5.0) < 1e-9


# --- audit: the headroom result must stay on the record -----------------

HEADROOM = R10D / "headroom_pilot.json"
requires_pilot = pytest.mark.skipif(not HEADROOM.exists(), reason="headroom pilot not run")


@requires_pilot
def test_headroom_test_was_run_on_development_only():
    d = _strict(HEADROOM)
    assert len(d["held_out_countries"]) == 3
    assert d["n_eval"] > 100


@requires_pilot
def test_headroom_is_high_at_every_threshold():
    """The pre-registered decision criterion."""
    d = _strict(HEADROOM)
    rhos = [e["headroom_test"]["spearman_reliance_S_vs_L"]
            for e in d["by_tau"].values() if "headroom_test" in e]
    assert len(rhos) == 3
    assert min(rhos) > 0.85, rhos


@requires_pilot
def test_feature_error_correlation_is_sign_unstable():
    """Evidence the signal tracks label prevalence, not explanation quality."""
    d = _strict(HEADROOM)
    rhos = [e["features"]["confidence"]["spearman_with_error"]
            for e in d["by_tau"].values() if "features" in e]
    assert min(rhos) < 0 < max(rhos), rhos


@requires_design
def test_final_decision_follows_the_preregistration():
    f = _strict(DESIGN)["final_decision"]
    assert f["novel_explanation_reliability_algorithm"] == "NO-GO"
    assert f["step_10d_as_method_benchmark"] == "NO-GO"
    assert f["robustness_and_evaluation_methodology"] == "GO"
    assert "pre-registration" in f["basis"]
    assert len(f["three_independent_findings"]) == 3


@requires_design
def test_effective_sample_sizes_are_reported_separately():
    e = _strict(DESIGN)["effective_sample_size_separated"]
    assert e["biological_validation"]["effective_n"] == 15
    assert e["model_faithfulness"]["effective_n_ceiling"] == 11
    assert e["biological_validation"]["labels_shared_across_isolates"] is True
    assert e["model_faithfulness"]["labels_shared_across_isolates"] is False
    assert "raises neither" in e["warning"]


# --- independent audit of the headroom pilot ----------------------------

IDENT = R10D / "identifiability.json"
AUDITX = R10D / "audit_experiment.json"
requires_ident = pytest.mark.skipif(not IDENT.exists(), reason="identifiability test not run")


@requires_pilot
def test_original_pilot_contradicted_its_own_conclusion():
    """rho(S,L)=0.94 was used to claim occlusion-on-S nearly solves the oracle."""
    d = _strict(HEADROOM)
    beat = []
    for e in d["by_tau"].values():
        if "features" not in e:
            continue
        beat.append(e["features"]["occlusion_on_S"]["aurc"] < e["features"]["random"]["aurc"])
    # it failed to beat random at a majority of thresholds, contradicting the claim
    assert sum(beat) <= 1, beat


@requires_design
def test_previous_nogo_reasoning_is_withdrawn_not_silently_dropped():
    w = _strict(DESIGN)["independent_audit"]["withdrawn_reasoning"]
    assert w["status"] == "WITHDRAWN as unsupported"
    assert "does not measure" in w["defect"]
    assert "direction was never checked" in w["second_defect"]
    assert "assumed to be 1.0" in w["third_defect"]


@requires_design
def test_original_preregistered_pilot_is_preserved():
    a = _strict(DESIGN)["independent_audit"]
    assert "unchanged" in a["preserved"]
    assert a["separate_experiment"]["disjoint_from_original"] is True
    # the audit used different held-out countries
    orig = set(_strict(HEADROOM)["held_out_countries"]) if HEADROOM.exists() else set()
    assert set(a["separate_experiment"]["held_out_countries"]).isdisjoint(orig)


@requires_design
def test_every_threshold_sat_below_the_noise_floor():
    ne = _strict(DESIGN)["independent_audit"]["not_evaluable_implemented"]
    assert all(v < 1.0 for v in ne["tau_over_noise"].values()), ne["tau_over_noise"]
    assert ne["fraction_above_noise"]["2x_dropout_sd"] < 0.1


@requires_ident
def test_oracle_is_not_reproducible_across_equally_good_models():
    """The decisive result: equal AUROC, unrelated reliance."""
    d = _strict(IDENT)
    assert abs(d["auroc_seed_a"] - d["auroc_seed_b"]) < 0.01     # equally good
    s = d["seed_to_seed"]
    assert abs(s["spearman_position_level"]) < 0.05              # yet unrelated
    # the disagreement is the same magnitude as the signal
    assert s["median_abs_difference"] > 0.5 * s["median_reliance"]


@requires_ident
def test_label_reproducibility_is_near_chance():
    d = _strict(IDENT)["label_reproducibility"]
    expected = {"0.7": 0.176, "0.8": 0.111, "0.9": 0.053}
    for q, v in d.items():
        j = v["jaccard_of_positive_labels"]
        assert j < 4 * expected[q], (q, j)       # nowhere near reproducible
    assert d["0.7"]["jaccard_of_positive_labels"] < expected["0.7"]   # below chance


@requires_design
def test_icc_is_no_longer_assumed():
    c = _strict(DESIGN)["independent_audit"]["cluster_dependence"]
    assert "assumed to be 1.0" in c["previous"]
    assert "must be estimated" in c["correction"]
    assert "not determined" in c["honest_statement"]


def test_best_oriented_rescues_a_backwards_feature():
    from strandxai.step10d.audit import best_oriented
    rng = np.random.default_rng(0)
    err = rng.random(300)
    backwards = err + rng.normal(0, 0.05, 300)   # higher feature = worse explanation
    out = best_oriented(backwards, err)
    assert out["chosen"] == "negated"
    assert out["aurc"] < out["orientations"]["as_is"]["aurc"]


def test_intracluster_correlation_is_estimated_not_assumed():
    from strandxai.step10d.audit import intracluster_correlation
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(8), 60)
    clustered = np.repeat(rng.normal(0, 1, 8), 60) + rng.normal(0, 0.2, 480)
    flat = rng.normal(0, 1, 480)
    assert intracluster_correlation(clustered, g)["icc"] > 0.7
    assert intracluster_correlation(flat, g)["icc"] < 0.1


def test_partial_correlation_removes_a_common_driver():
    from strandxai.step10d.audit import partial_spearman
    from strandxai.step10d.pilot import spearman
    rng = np.random.default_rng(2)
    s = rng.normal(0, 1, 600)
    a, b = s + rng.normal(0, 0.3, 600), s + rng.normal(0, 0.3, 600)
    assert spearman(a, b) > 0.8
    assert abs(partial_spearman(a, b, s)) < 0.2


@requires_design
def test_decisions_distinguish_task_specific_from_general_claims():
    a = _strict(DESIGN)["independent_audit"]
    assert a["decisions"]["novel_algorithm_on_this_task"].startswith("NO-GO")
    assert a["decisions"]["ensemble_defined_above_noise_oracle"].startswith("EXPLORATORY")
    assert a["decisions"]["robustness_and_evaluation_methodology"].startswith("GO")
    assert "instance" in a["identifiability"]["interpretation"]
    assert len(a["what_would_establish_headroom"]) >= 5
