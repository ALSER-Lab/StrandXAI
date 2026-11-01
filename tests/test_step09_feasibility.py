"""Step 9 deliverables must stay internally consistent and honest.

These tests do not hit the network: they check that the recorded feasibility
numbers agree with each other and with the cached source tables, so a later
edit cannot quietly change a reported count or soften a stated limitation.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import pytest

RESULTS = Path(__file__).resolve().parents[1] / "results" / "step_09"
CACHE = Path(os.environ.get("WORK", "/nonexistent")) / "strandxai" / "step09"

requires_results = pytest.mark.skipif(
    not (RESULTS / "feasibility_decision.json").exists(),
    reason="Step 9 results not present",
)
requires_cache = pytest.mark.skipif(
    not (CACHE / "cryptic" / "reuse.csv").exists(),
    reason="cached CRyPTIC tables not present",
)


@pytest.fixture
def decision():
    return json.loads((RESULTS / "feasibility_decision.json").read_text())


@pytest.fixture
def provenance():
    return json.loads((RESULTS / "data_provenance.json").read_text())


@requires_results
def test_decision_is_one_of_the_three_allowed_verdicts(decision):
    assert decision["recommendation"] in {"GO", "CONDITIONAL GO", "NO-GO"}


@requires_results
def test_conditional_go_actually_lists_conditions(decision):
    """A conditional verdict with no conditions would be a GO in disguise."""
    if decision["recommendation"] == "CONDITIONAL GO":
        assert len(decision["conditions_that_must_be_met_before_step_10"]) >= 3


@requires_results
def test_class_counts_sum_to_the_reported_cohort(decision):
    cohort = decision["usable_cohort"]
    assert sum(cohort["class_counts"].values()) == cohort["n_isolates"]


@requires_results
def test_reported_prevalence_matches_the_counts(decision):
    cohort = decision["usable_cohort"]
    expected = cohort["class_counts"]["R"] / cohort["n_isolates"]
    assert abs(cohort["resistance_prevalence"] - expected) < 1e-3


@requires_results
def test_split_sizes_sum_to_the_cohort(decision):
    split = decision["proposed_split"]
    total = split["train_n"] + split["val_n"] + split["test_n"]
    assert total == decision["usable_cohort"]["n_isolates"]


@requires_results
def test_split_sites_are_disjoint(decision):
    """A site appearing in two splits would defeat the whole design."""
    split = decision["proposed_split"]
    train, val, test = (set(split[f"{k}_sites"]) for k in ("train", "val", "test"))
    assert not (train & val) and not (train & test) and not (val & test)


@requires_results
def test_site_confounding_is_recorded_and_substantial(decision):
    c = decision["confounding"]
    assert c["site_resistance_rate_max"] > c["site_resistance_rate_min"]
    assert c["site_spread_fold"] > 1.0


@requires_results
def test_external_cohort_is_not_claimed(decision):
    """Site-holdout is within-study; claiming otherwise would overstate."""
    assert decision["external_cohort"]["status"] == "NOT ESTABLISHED"


@requires_results
def test_who_grades_are_declared_non_training_labels(provenance):
    control = provenance["who_catalogue"]["circularity_control"].lower()
    assert "never used as a training label" in control


@requires_results
def test_uncertain_rpob_variants_outnumber_confirmed_ones(provenance):
    """The headline caveat: the catalogue is mostly silent for rpoB."""
    grades = provenance["who_catalogue"]["rpoB_confidence_grades"]
    confirmed = grades["Assoc w R"] + grades["Assoc w R - Interim"]
    assert grades["Uncertain significance"] > confirmed


@requires_results
def test_rpob_grade_counts_sum_to_the_reported_total(provenance):
    who = provenance["who_catalogue"]
    assert sum(who["rpoB_confidence_grades"].values()) == who["rpoB_rifampicin_entries"]


@requires_results
def test_inventory_marks_who_catalogue_as_evidence_not_labels():
    rows = list(csv.DictReader((RESULTS / "dataset_inventory.csv").open()))
    who = [r for r in rows if "WHO" in r["dataset"]]
    assert who, "WHO catalogue must appear in the inventory"
    assert "NOT a phenotype source" in who[0]["rif_labels"]


@requires_results
def test_every_inventory_row_records_a_verification_status():
    rows = list(csv.DictReader((RESULTS / "dataset_inventory.csv").open()))
    assert rows
    for row in rows:
        assert row["status"].startswith("VERIFIED"), row["dataset"]
        assert row["url"].startswith("http")


@requires_results
@requires_cache
def test_recorded_checksums_match_the_cached_files(provenance):
    import hashlib

    pairs = [
        (CACHE / "cryptic" / "reuse.csv", provenance["cryptic"]["reuse_table_sha256"]),
        (CACHE / "who" / "tbdb_mutations.csv", provenance["who_catalogue"]["proxy_sha256"]),
    ]
    for path, recorded in pairs:
        if path.exists() and recorded:
            assert hashlib.sha256(path.read_bytes()).hexdigest() == recorded, path


@requires_cache
def test_cohort_definition_reproduces_from_the_source_table(decision):
    """Recompute the headline cohort straight from the downloaded CRyPTIC file."""
    rows = list(csv.DictReader((CACHE / "cryptic" / "reuse.csv").open()))
    usable = [
        r for r in rows
        if r["RIF_PHENOTYPE_QUALITY"] in ("HIGH", "MEDIUM")
        and r["RIF_BINARY_PHENOTYPE"] in ("R", "S")
    ]
    assert len(usable) == decision["usable_cohort"]["n_isolates"]
    resistant = sum(1 for r in usable if r["RIF_BINARY_PHENOTYPE"] == "R")
    assert resistant == decision["usable_cohort"]["class_counts"]["R"]


@requires_cache
def test_no_training_label_is_derived_from_the_who_catalogue():
    """Guard against circularity: phenotype columns must come from the assay."""
    rows = list(csv.DictReader((CACHE / "cryptic" / "reuse.csv").open()))
    assert "RIF_BINARY_PHENOTYPE" in rows[0]
    assert not any("WHO" in c.upper() for c in rows[0]), "phenotype table must not carry WHO grades"
