"""Step 9A deliverables must stay internally consistent and recomputable.

No network access. Headline counts are recomputed from the cached CRyPTIC
Release 1 tables where possible, so a later edit cannot quietly change a
reported number or soften a stated limitation.
"""

from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "step_09a"
REPORT = ROOT / "reports" / "step_09a_data_evidence_update.md"
CACHE = Path(os.environ.get("WORK", "/nonexistent")) / "strandxai" / "step09"

requires_results = pytest.mark.skipif(
    not (RESULTS / "revised_feasibility.json").exists(),
    reason="Step 9A results not present",
)
requires_cache = pytest.mark.skipif(
    not (CACHE / "cryptic" / "reuse.csv").exists(),
    reason="cached CRyPTIC tables not present",
)

P_REUSE = re.compile(r"^site\.(\w+)\.subj\.(.+)\.lab\.(.+)\.iso\.(\d+)$")
P_EXC = re.compile(r"^site\.(\w+)\.iso\.(\d+)\.subject\.(.+)\.lab_id\.(.+)\.seq_reps\.([\d_]+)$")


@pytest.fixture
def decision():
    return json.loads((RESULTS / "revised_feasibility.json").read_text())


@pytest.fixture
def sources():
    with (RESULTS / "source_comparison.csv").open() as fh:
        return {r["source_id"]: r for r in csv.DictReader(fh)}


@pytest.fixture
def reuse_rows():
    with (CACHE / "cryptic" / "reuse.csv").open() as fh:
        return list(csv.DictReader(fh))


@pytest.fixture
def excluded_rows():
    with (CACHE / "cryptic" / "excluded.tsv").open() as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


# --- deliverables exist -------------------------------------------------

@requires_results
def test_all_three_deliverables_exist():
    assert (RESULTS / "revised_feasibility.json").exists()
    assert (RESULTS / "source_comparison.csv").exists()
    assert REPORT.exists()


@requires_results
def test_five_sources_compared(sources):
    assert set(sources) == {"cryptic_r1", "cryptic_r3", "who_2nd", "who_3rd", "tbdb"}


# --- Task 1: cohort counts recomputed from cached source ----------------

@requires_cache
def test_r1_candidate_count_is_10310(reuse_rows):
    cand = [
        r for r in reuse_rows
        if r["RIF_BINARY_PHENOTYPE"] in ("R", "S")
        and r["RIF_PHENOTYPE_QUALITY"] in ("HIGH", "MEDIUM")
    ]
    assert len(reuse_rows) == 12287
    assert len(cand) == 10310
    assert sum(1 for r in cand if r["RIF_BINARY_PHENOTYPE"] == "R") == 4247


@requires_results
@requires_cache
def test_recorded_r1_counts_match_source(decision, reuse_rows):
    cand = [
        r for r in reuse_rows
        if r["RIF_BINARY_PHENOTYPE"] in ("R", "S")
        and r["RIF_PHENOTYPE_QUALITY"] in ("HIGH", "MEDIUM")
    ]
    v = decision["task_1_recommended_release"]["verified_counts"]
    assert v["r1_usable_rif"] == len(cand)
    assert abs(v["r1_prevalence"] - 4247 / len(cand)) < 1e-4


@requires_results
def test_r3_usable_is_not_the_headline_record_count(decision):
    v = decision["task_1_recommended_release"]["verified_counts"]
    # 54057 genomes -> 48081 usable -> 29816 site-labelled. The point of the step.
    assert v["r3_genomes"] > v["r3_usable_rif_with_genome"] > v["r3_genuine_site_labelled"]
    assert v["r3_usable_rif_with_genome"] == 48081
    assert v["r3_genuine_site_labelled"] == 29816
    assert v["r3_pooled_ENA_label"] + v["r3_site00_not_cryptic"] + 29816 == 48081


# --- Task 2: WHO version discipline -------------------------------------

@requires_results
def test_latest_who_catalogue_is_third_edition(decision, sources):
    t2 = decision["task_2_who_version"]
    assert "3rd edition" in t2["latest_catalogue"]
    assert "2026" in t2["latest_catalogue"]
    assert sources["who_3rd"]["version"] == "3rd edition"
    # the 2023 edition must never be recorded as latest
    assert sources["who_2nd"]["version"] == "2nd edition"


@requires_results
def test_third_edition_graded_list_recorded_unavailable(decision):
    t2 = decision["task_2_who_version"]
    assert t2["machine_readable_graded_list_available"] is False
    assert t2["tb_profiler_incorporated"] is False
    assert "404" in t2["evidence"]["annex_doi_status"]


@requires_results
def test_141_825_labelled_as_second_edition(decision):
    s = decision["task_2_who_version"]["status_of_141_825_figures"]
    assert "2nd-edition" in s or "second edition" in s.lower()
    assert "CANNOT" in s or "cannot" in s


# --- Task 3: independence withdrawn -------------------------------------

@requires_results
def test_who_grading_not_independent_of_cryptic(decision):
    t3 = decision["task_3_independence"]
    assert t3["independent_study_population"] is False
    assert t3["independent_source_or_document"] is True
    assert "NOT INDEPENDENT" in t3["verdict"]
    assert len(t3["direct_evidence_from_who_2nd_edition_text"]) >= 3


@requires_results
def test_unknown_grades_are_not_evaluable(decision):
    rule = decision["task_3_independence"]["unknown_grades_rule"]
    assert "NOT EVALUABLE" in rule
    assert "never" in rule.lower()


# --- Task 4: overlap, parsed not string-matched -------------------------

@requires_cache
def test_excluded_and_candidates_are_disjoint_after_parsing(reuse_rows, excluded_rows):
    assert len(excluded_rows) == 2922
    cand = {
        r["UNIQUEID"] for r in reuse_rows
        if r["RIF_BINARY_PHENOTYPE"] in ("R", "S")
        and r["RIF_PHENOTYPE_QUALITY"] in ("HIGH", "MEDIUM")
    }
    pr = {u: P_REUSE.match(u) for u in cand}
    pe = {r["UNIQUEID"]: P_EXC.match(r["UNIQUEID"]) for r in excluded_rows}
    assert all(m is not None for m in pr.values()), "reuse schema must parse"
    assert all(m is not None for m in pe.values()), "excluded schema must parse"
    a = {(m.group(1), m.group(2), m.group(3)) for m in pr.values()}
    b = {(m.group(1), m.group(3), m.group(4)) for m in pe.values()}
    assert len(a & b) == 0
    # ENA_SAMPLE likewise disjoint
    ea = {r["ENA_SAMPLE"] for r in reuse_rows if r["UNIQUEID"] in cand and r.get("ENA_SAMPLE")}
    eb = {r["ENA_SAMPLE"] for r in excluded_rows if r.get("ENA_SAMPLE")}
    assert len(ea & eb) == 0


@requires_cache
def test_exclusions_concentrate_at_site_04(excluded_rows):
    sites = [P_EXC.match(r["UNIQUEID"]).group(1) for r in excluded_rows]
    assert sites.count("04") == 2527
    assert sites.count("04") / len(sites) > 0.86


@requires_results
@requires_cache
def test_site_17_present_and_not_truncated(decision, reuse_rows):
    cand = [
        r for r in reuse_rows
        if r["RIF_BINARY_PHENOTYPE"] in ("R", "S")
        and r["RIF_PHENOTYPE_QUALITY"] in ("HIGH", "MEDIUM")
        and P_REUSE.match(r["UNIQUEID"]).group(1) == "17"
    ]
    assert len(cand) == 70
    assert sum(1 for r in cand if r["RIF_BINARY_PHENOTYPE"] == "R") == 61
    assert "site 17" in REPORT.read_text().lower()
    assert "PRESENT" in decision["task_4_cohort_reconciliation"]["site_reconciliation"]["site_17_status"]


@requires_results
def test_snp_distance_matrix_recorded_unavailable(decision):
    rel = decision["task_4_cohort_reconciliation"]["relatedness"]
    assert rel["snp_distance_matrix_available"] is False
    assert "VARIANTS.parquet" in rel["snp_distance_note"]


# --- Task 5: prespecified, prevalence-blind design ----------------------

@requires_results
def test_partitions_share_no_country(decision):
    s = decision["task_5_decision"]["leakage_safe_strategy"]
    assert set(s["sequestered_test_countries"]).isdisjoint(set(s["development_countries"]))
    assert len(s["sequestered_test_countries"]) + len(s["development_countries"]) == 15


@requires_results
def test_selection_was_prevalence_blind(decision):
    s = decision["task_5_decision"]["leakage_safe_strategy"]
    assert "SIZE ONLY" in s["principle"]
    assert "never consulted" in s["principle"]
    assert "phenotype NEVER consulted" in s["eligibility_rule"]
    assert isinstance(s["seed"], int)
    # the rule revision must stay disclosed
    assert "revision" in s["rule_revision_disclosed"].lower()


@requires_results
def test_prevalence_resemblance_declared_incidental(decision):
    note = decision["task_5_decision"]["leakage_safe_strategy"][
        "prevalence_shift_is_expected_and_must_be_reported"
    ]["note"]
    assert "INCIDENTAL" in note
    assert "not a selection criterion" in note


@requires_results
def test_test_partition_is_roughly_a_quarter(decision):
    s = decision["task_5_decision"]["leakage_safe_strategy"]
    n_test = s["test"]["n"]
    n_dev = s["development"]["n"]
    frac = n_test / (n_test + n_dev)
    assert 0.25 <= frac <= 0.35


@requires_results
def test_explanation_error_not_claimed_independent(decision):
    e = decision["task_5_decision"]["is_explanation_error_measurable_independently_of_strandguard_features"]
    assert "NOT usable as an independent measure" in e["conclusion"]


# --- verdict and history ------------------------------------------------

@requires_results
def test_verdict_and_blocking_conditions(decision):
    assert decision["recommendation"] == "CONDITIONAL GO"
    blocking = [c for c in decision["conditions_before_step_10"] if c.startswith("BLOCKING")]
    assert len(blocking) == 2


@requires_results
def test_step_9_findings_retained_not_overwritten(decision):
    assert (ROOT / "results" / "step_09" / "feasibility_decision.json").exists()
    assert (ROOT / "reports" / "step_09_application_feasibility.md").exists()
    assert "remain on file" in decision["step_9_findings_retained"]
