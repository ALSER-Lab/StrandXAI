"""Step 10D design guards.

Step 10D is not implemented. These tests pin the design decisions that are
easy to erode during implementation: the family ban that stops StrandGuard
grading its own homework, the reclassification of Reg-Seq from ground truth
to proxy, and the effective-sample-size warning on the independent labels.
"""

from __future__ import annotations

import json
from pathlib import Path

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
    assert p["lab_generated"] + p["isolate"] == p["s1_rows"] - 1 or \
           p["lab_generated"] + p["isolate"] == p["s1_rows"]
    assert p["lab_generated"] > 0 and p["isolate"] > 0
    # the Mtb evidence is overwhelmingly clinical, which is the circular kind
    assert p["mtb_isolate"] > 10 * p["mtb_lab_generated"]


@requires_pnas
def test_mtb_lab_references_predate_cryptic_and_who():
    """Independence by construction of history."""
    refs = _strict(PNAS)["m_tuberculosis_specific"]["lab_references"]
    assert len(refs) >= 4
    for name, r in refs.items():
        assert int(r["year"]) < 2017, f"{name} does not predate CRyPTIC"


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
def test_scoring_and_label_intervention_families_are_disjoint():
    """StrandGuard must not define the labels it is graded against."""
    fam = _strict(DESIGN)["intervention_families"]
    scoring = {k for k, v in fam.items() if v["role"] == "scoring"}
    label = {k for k, v in fam.items() if v["role"] == "label"}
    assert scoring and label
    assert scoring.isdisjoint(label)
    assert scoring == {"F_rc", "F_var"}
    assert label == {"F_occ", "F_sub"}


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
