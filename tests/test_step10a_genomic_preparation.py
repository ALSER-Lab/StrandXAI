"""Step 10A (Phase A) — genomic preparation and leakage validation.

Tests that need only small cached tables or pure logic run anywhere. Tests
needing the 1.3 GB VARIANTS.parquet are skipped when it is absent, so the
suite stays runnable on the login node.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "step_10a"
WORK = Path(os.environ.get("WORK", "/nonexistent"))
CATALOGUE = WORK / "strandxai" / "step09" / "who" / "tbdb_mutations.csv"
STRUCTURE = WORK / "strandxai" / "step10a" / "structure" / "5uhb.cif"
CARD = WORK / "strandxai" / "step10a" / "card_raw" / "card.json"
REFERENCE = WORK / "strandxai" / "step10a" / "r3" / "NC_000962.3.fasta"

pytest.importorskip("pyarrow")

from strandxai.step10a import clonality as cl           # noqa: E402
from strandxai.step10a import evidence as ev            # noqa: E402
from strandxai.step10a import regions as rg             # noqa: E402
from strandxai.step10a import representations as rp     # noqa: E402

requires_r3 = pytest.mark.skipif(
    not (WORK / "strandxai" / "step09a" / "r3" / "GENOMES.parquet").exists(),
    reason="Release 3 metadata tables not present",
)
requires_variants = pytest.mark.skipif(
    not (WORK / "strandxai" / "step10a" / "r3" / "VARIANTS.parquet").exists(),
    reason="VARIANTS.parquet not present",
)
requires_results = pytest.mark.skipif(
    not (RESULTS / "cohort_summary.json").exists(), reason="Step 10A results not present"
)


def mk(snps, nulls=(), minors=()):
    return cl.IsolateCalls(snps=dict(snps), null_positions=set(nulls),
                           minor_positions=set(minors))


# --- Task 1: cohort -----------------------------------------------------

@requires_r3
def test_cohort_matches_step_09a():
    from strandxai.step10a.cohort import build_cohort
    cohort, _ = build_cohort()
    assert len(cohort) == 28824
    assert len({r.site for r in cohort}) == 16
    assert len({r.country for r in cohort}) == 15
    # dedup rule: exactly one isolate per (site, subject)
    assert len({(r.site, r.subject) for r in cohort}) == len(cohort)


@requires_r3
def test_partition_is_country_disjoint_and_matches_step_09a():
    from strandxai.step10a.cohort import build_cohort, partition
    cohort, _ = build_cohort()
    p = partition(cohort)
    assert set(p["test"]) == {"China", "India", "Italy", "Vietnam"}
    assert set(p["test"]).isdisjoint(p["development"])
    assert len(p["test"]) + len(p["development"]) == 15
    test = [r for r in cohort if r.country in set(p["test"])]
    dev = [r for r in cohort if r.country not in set(p["test"])]
    assert len(test) == 8051 and len(dev) == 20773
    assert sum(r.resistant for r in test) == 3156
    assert sum(r.resistant for r in dev) == 5989


@requires_r3
def test_no_site_spans_partitions():
    from strandxai.step10a.cohort import assign_partition, build_cohort
    cohort, _ = build_cohort()
    a = assign_partition(cohort)
    by_site = {}
    for r in cohort:
        by_site.setdefault(r.site, set()).add(a[r.uniqueid])
    assert all(len(v) == 1 for v in by_site.values())


def test_selection_rules_do_not_read_phenotype():
    """Eligibility and partitioning must be phenotype-blind by construction.

    Checked on the executable code with docstrings stripped, so prose about
    phenotype-blindness does not mask a real read of the label.
    """
    import ast
    import inspect

    from strandxai.step10a import cohort as co
    for fn in (co.partition, co.country_groups, co.assign_partition):
        tree = ast.parse(inspect.getsource(fn).strip())
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.Module)):
                if (node.body and isinstance(node.body[0], ast.Expr)
                        and isinstance(node.body[0].value, ast.Constant)
                        and isinstance(node.body[0].value.value, str)):
                    node.body.pop(0)
        code = ast.unparse(tree)
        assert "phenotype" not in code, f"{fn.__name__} reads phenotype"
        assert "resistant" not in code, f"{fn.__name__} reads the label"


# --- Task 2: distance semantics -----------------------------------------

def test_identical_isolates_are_distance_zero():
    a = mk({100: 0, 200: 1, 300: 2})
    assert cl.snp_distance(a, mk({100: 0, 200: 1, 300: 2})) == 0


def test_multiallelic_position_counts_once():
    a = mk({100: 0, 200: 1, 300: 2})
    b = mk({100: 0, 200: 1, 300: 3})
    assert cl.snp_distance(a, b) == 1


def test_missing_call_is_not_a_reference_allele():
    """The central correctness requirement of the audit."""
    a = mk({100: 0, 200: 1, 300: 2})
    b = mk({100: 0, 200: 1}, nulls=[300])          # uncallable at 300
    assert cl.snp_distance(a, b) == 0
    c = mk({100: 0, 200: 1, 300: 2}, nulls=[400])  # a is blind at 400
    d = mk({100: 0, 200: 1, 300: 2, 400: 3})
    assert cl.snp_distance(c, d) == 0


def test_heteroresistant_position_is_excluded():
    a = mk({100: 0, 200: 1, 300: 2})
    b = mk({100: 0, 200: 1}, minors=[300])
    assert cl.snp_distance(a, b) == 0


def test_distance_is_symmetric():
    a = mk({1: 0, 2: 1}, nulls=[9])
    b = mk({1: 0, 3: 2}, minors=[4])
    assert cl.snp_distance(a, b) == cl.snp_distance(b, a)


def test_blocked_search_equals_brute_force():
    import random
    random.seed(11)
    base = {i * 37: random.randint(0, 3) for i in range(1, 150)}
    calls = {}
    for k in range(30):
        s = dict(base)
        for _ in range(random.randint(0, 25)):
            s[random.randint(1, 20000)] = random.randint(0, 3)
        calls[f"u{k:03d}"] = mk(s, random.sample(range(1, 20000), 4))
    uids = sorted(calls)
    brute = sorted(
        (uids[i], uids[j], cl.snp_distance(calls[uids[i]], calls[uids[j]]))
        for i in range(len(uids)) for j in range(i + 1, len(uids))
        if cl.snp_distance(calls[uids[i]], calls[uids[j]]) <= max(cl.SNP_THRESHOLDS)
    )
    pairs, stats = cl.blocked_pairs(calls, {"blk": uids})
    assert sorted(pairs) == brute
    assert stats["candidates"] >= len(brute)


def test_screen_is_an_upper_bound_never_an_underestimate():
    """The bitwise screen may overcount, but must never miss a close pair."""
    a = mk({10: 0, 20: 1, 30: 2})
    b = mk({10: 0, 20: 1, 30: 3})     # multi-allelic at 30
    exact = cl.snp_distance(a, b)
    cands = cl.block_candidates({"a": a, "b": b}, ["a", "b"], screen_at=100)
    assert cands and cands[0][2] >= exact


def test_cluster_is_single_linkage():
    uids = ["a", "b", "c", "d"]
    pairs = [(0, 1, 2), (1, 2, 3)]          # a-b-c chain, d alone
    out = cl.cluster(uids, pairs, threshold=5)
    assert out["a"] == out["b"] == out["c"]
    assert out["d"] != out["a"]


# --- Task 3: regions and representations --------------------------------

@pytest.mark.skipif(not REFERENCE.exists(), reason="reference FASTA not present")
def test_rpob_coordinates_validate_against_reference():
    seq = "".join(l.strip() for l in REFERENCE.open() if not l.startswith(">")).upper()
    info = rg.validate_rpob(seq)
    assert info["length_bp"] == 3519 and info["codons"] == 1173
    assert info["internal_stops"] == 0
    assert info["sentinel_codons"] == {"435": "D", "445": "H", "450": "S"}


def test_codon_to_genome_matches_known_s450_position():
    assert rg.codon_to_genome(rg.RPOB, 450) == (761154, 761155, 761156)


def test_reverse_complement_is_an_involution():
    s = "ACGTTTGNNACG"
    assert rp.reverse_complement(rp.reverse_complement(s)) == s
    assert len(rp.reverse_complement(s)) == len(s)
    assert rp.reverse_complement("ACGT") == "ACGT"[::-1].translate(rp.COMPLEMENT)


def test_rc_position_mapping_is_an_involution():
    n = 3519
    for i in (0, 1, 1759, n - 1):
        assert rp.rc_position(n, rp.rc_position(n, i)) == i


def test_reconstruction_applies_snps_and_masks_uncertainty():
    ref = "A" * 100
    region = rg.Region("t", "T1", 11, 20, "+", "target")
    calls = mk({12: 1}, nulls=[14], minors=[16])     # C at 12, N at 14 and 16
    seq = rp.reconstruct_region(ref, region, calls)
    assert len(seq) == 10
    assert seq[1] == "C"          # position 12 -> index 1
    assert seq[3] == "N"          # uncallable
    assert seq[5] == "N"          # heteroresistant
    assert seq[0] == "A"          # untouched


def test_variant_encoding_keeps_missing_as_a_third_state():
    feats = [(100, 0), (200, 1), (300, 2)]
    calls = mk({100: 0}, nulls=[300])
    enc = rp.encode_variants(calls, feats)
    assert enc == [rp.STATE_ALTERNATE, rp.STATE_REFERENCE, rp.STATE_MISSING]
    assert rp.STATE_MISSING not in (rp.STATE_REFERENCE, rp.STATE_ALTERNATE)


def test_control_regions_do_not_overlap_rpob():
    for ctrl in (rg.CONTROL_PRIMARY, rg.CONTROL_SECONDARY):
        assert ctrl.end < rg.RPOB.start or ctrl.start > rg.RPOB.end


# --- Task 4: evidence ---------------------------------------------------

def test_unknown_and_uncertain_grades_are_not_evaluable():
    assert ev.who_bucket("Uncertain significance") == ev.NOT_EVALUABLE
    assert ev.who_bucket("") == ev.NOT_EVALUABLE
    assert ev.who_bucket("something unseen") == ev.NOT_EVALUABLE
    assert ev.who_bucket("Assoc w R") == ev.GRADED_ASSOCIATED
    assert ev.who_bucket("Assoc w R - Interim") == ev.GRADED_ASSOCIATED
    assert ev.who_bucket("Not assoc w R") == ev.GRADED_NOT_ASSOCIATED


def test_hgvs_protein_and_nucleotide_forms_agree():
    codon_p, pos_p = ev.hgvs_to_genome("p.Ser450Leu")
    codon_c, pos_c = ev.hgvs_to_genome("c.1349C>T")
    assert codon_p == codon_c == 450
    assert pos_c[0] in pos_p


@pytest.mark.skipif(not CATALOGUE.exists(), reason="WHO catalogue cache not present")
def test_frozen_catalogue_bucket_counts():
    entries = ev.load_catalogue(CATALOGUE)
    s = ev.catalogue_summary(entries)
    assert s["entries"] == 1599
    assert s["by_bucket"][ev.GRADED_ASSOCIATED] == 141
    assert s["by_bucket"][ev.GRADED_NOT_ASSOCIATED] == 559
    assert s["by_bucket"][ev.NOT_EVALUABLE] == 899
    assert s["catalogue_version"] == "2.0"
    assert s["independent_validation_on_cryptic"] is False


@pytest.mark.skipif(not STRUCTURE.exists(), reason="PDB 5UHB not present")
def test_structural_contacts_exclude_the_commonest_resistance_codons():
    """The reason structural contact cannot be the explanation-error target."""
    from strandxai.step10a.structure_evidence import (contact_residues,
                                                      min_distance, parse_atom_site)
    atoms = parse_atom_site(STRUCTURE)
    contacts = set(contact_residues(atoms, 4.5)["C"])
    assert 435 in contacts                      # D435 is a genuine contact
    assert 450 not in contacts and 445 not in contacts
    assert min_distance(atoms, "C", 450) > 5.0
    assert min_distance(atoms, "C", 445) > 5.0


def test_four_evaluation_categories_stay_separate():
    cats = ev.EVALUATION_CATEGORIES
    assert set(cats) == {"1_association", "2_model_reliance", "3_causality",
                         "4_explanation_reliability"}
    assert cats["1_association"]["independent_of_cryptic"] is False
    assert cats["3_causality"]["measurable_now"] is False


# --- deliverables -------------------------------------------------------

@requires_results
def test_cohort_summary_is_self_consistent():
    d = json.loads((RESULTS / "cohort_summary.json").read_text())
    c = d["cohort"]
    assert c["n"] == d["expected_from_step_09a"]["n"] == 28824
    assert c["n_resistant"] + c["n_susceptible"] == c["n"]
    assert c["n_sites"] == 16 and c["n_countries"] == 15
    byp = d["partition"]["by_partition"]
    assert byp["test"]["n"] + byp["development"]["n"] == c["n"]
    assert d["selection_rules"]["phenotype_used_in_selection"] is False
    assert d["source"]["phenotype_definitions"].startswith("Release 3")
    assert any(f["name"] == "VARIANTS.parquet" for f in d["file_manifest_sha256"])


@pytest.mark.skipif(not (RESULTS / "clonality_audit.json").exists(),
                    reason="clonality audit not present")
def test_clonality_audit_records_its_assumptions():
    d = json.loads((RESULTS / "clonality_audit.json").read_text())
    dd = d["distance_definition"]
    assert "never read as reference" in dd["uncallable_positions"]
    assert set(d["by_threshold"]) == {"5", "12", "20"}
    s = d["search"]
    # the audit must be exact: every pair examined, nothing blocked away
    assert "EXACT all-pairs" in s["strategy"]
    assert s["pairs_examined"] == s["total_pairs"]
    assert s["early_exit_bound"].startswith("d(a,b) >=")
    # the refuted sublineage-blocking approach stays on the record
    assert d["rejected_blocking_approach"]["fraction_of_cohort"] > 0.2
    # recomputed without the degenerate 235-isolate clique that inflated the
    # superseded figure of 0.372; blocking is still unsafe, at 0.13
    assert d["rejected_blocking_approach"][
        "fraction_of_close_pairs_blocking_would_have_missed"] > 0.1


@pytest.mark.skipif(not (RESULTS / "clonality_audit.json").exists(),
                    reason="clonality audit not present")
def test_validity_floor_is_applied_and_leakage_correction_preserves_test():
    d = json.loads((RESULTS / "clonality_audit.json").read_text())
    c = d["leakage_correction_recommended"]["12"]
    assert c["phenotype_consulted"] is False
    assert c["test_partition_unchanged"] is True
    assert c["after"]["test"] == c["before"]["test"]
    assert c["after"]["development"]["n"] < c["before"]["development"]["n"]
    assert c["isolates_dropped"] == (
        c["before"]["development"]["n"] - c["after"]["development"]["n"])
    # pair-level must not be inflated by single-linkage chaining
    assert c["isolates_dropped"] < d[
        "leakage_correction_cluster_level_alternative"]["12"]["isolates_dropped"]
    assert d["headline"]["cross_partition_leakage_exists"] is True


def test_pairwise_correction_drops_only_development_side():
    from strandxai.step10a import postprocess as pp

    class M:
        def __init__(self, resistant, site="01", country="X"):
            self.resistant = resistant
            self.site = site
            self.country = country

    meta = {"d1": M(True), "d2": M(False), "t1": M(True), "t2": M(False)}
    assign = {"d1": "development", "d2": "development",
              "t1": "test", "t2": "test"}
    pairs = [
        # cross-partition, both genomes callable -> d1 must be dropped
        pp.Pair("d1", "t1", 3, 500, "development", "test", True, True),
        # cross-partition, but t2's genome fails callability -> no evidence
        pp.Pair("d2", "t2", 3, 500, "development", "test", True, False),
        # within development -> never a leakage pair
        pp.Pair("d1", "d2", 2, 500, "development", "development", True, True),
    ]
    out = pp.pairwise_correction(pairs, meta, assign, threshold=12)
    assert out["isolates_dropped"] == 1          # only d1
    assert out["after"]["test"]["n"] == 2        # test untouched
    assert out["test_isolates_with_a_development_clone"] == 1
    assert out["phenotype_consulted"] is False


def test_validity_report_still_describes_variant_overlap():
    """Kept as a descriptive statistic only; it is no longer a validity rule."""
    from strandxai.step10a import postprocess as pp
    pairs = [pp.Pair("a", "b", 0, 0, "development", "test"),
             pp.Pair("c", "d", 0, 500, "development", "test")]
    rep = pp.validity_report(pairs)
    sup = rep["superseded_criterion_for_comparison_only"]
    assert sup["pairs_with_zero_variant_overlap"] == 1
    assert "not a measure of genomic information" in sup["why_it_was_wrong"]
    # validity itself is now genome-level, so both pairs are valid
    assert rep["pairs_valid"] == 2


def test_exact_search_matches_brute_force_including_masking():
    """The search must reproduce the reference distance exactly."""
    import random

    from strandxai.step10a import exact_search as ex
    random.seed(23)
    base = {i * 37: random.randint(0, 3) for i in range(1, 300)}
    calls = {}
    for k in range(60):
        s = dict(base)
        for _ in range(random.randint(0, 35)):
            s[random.randint(1, 30000)] = random.randint(0, 3)
        calls[f"u{k:03d}"] = mk(s, random.sample(range(1, 30000), 5),
                                random.sample(range(1, 30000), 3))
    uids = sorted(calls)
    brute = sorted(
        (i, j, cl.snp_distance(calls[uids[i]], calls[uids[j]]))
        for i in range(len(uids)) for j in range(i + 1, len(uids))
        if cl.snp_distance(calls[uids[i]], calls[uids[j]]) <= 20
    )
    hits, stats = ex.search(calls, uids, threshold=20)
    assert sorted(hits) == brute
    assert stats["pairs_examined"] == len(uids) * (len(uids) - 1) // 2


def test_early_exit_never_discards_a_close_pair():
    """The early-exit bound must only ever understate the true distance."""
    import random

    from strandxai.step10a import exact_search as ex
    random.seed(31)
    for _ in range(300):
        a = {random.randint(1, 500): random.randint(0, 3) for _ in range(40)}
        b = dict(a)
        for _ in range(random.randint(0, 25)):
            b[random.randint(1, 500)] = random.randint(0, 3)
        ca = mk(a, random.sample(range(1, 500), 6))
        cb = mk(b, random.sample(range(1, 500), 6))
        pa, pb = ex.prepare({"a": ca, "b": cb}, ["a", "b"])
        bound = len(pa.codes ^ pb.codes) - pa.n_skip - pb.n_skip
        assert bound <= ex.exact_distance(pa, pb)


@pytest.mark.skipif(not (RESULTS / "representation_validation.json").exists(),
                    reason="representation validation not present")
def test_representation_validation_records_the_strand_caveat():
    d = json.loads((RESULTS / "representation_validation.json").read_text())
    assert d["coordinate_validation"]["sentinel_codons"] == {"435": "D", "445": "H", "450": "S"}
    assert d["sequence_representation"]["reverse_complement_checks"]["double_rc_is_identity"] is True
    assert "vacuous" in d["strand_caveat"]
    assert d["variant_representation"]["missing_is_explicit"] is True


def test_evidence_plan_refuses_independence_claim():
    p = RESULTS / "explanation_evidence_plan.md"
    text = p.read_text()
    assert "not independent validation" in text.lower()
    assert "NOT_EVALUABLE" in text
    assert "5UHB" in text
