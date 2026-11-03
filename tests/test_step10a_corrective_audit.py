"""Step 10A corrective audit — regression tests for four review findings.

Each test here corresponds to a defect found in review of commit 2514d7d and
fails against the original implementation.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "step_10a"
SUPERSEDED = ROOT / "results" / "step_10a_superseded"
WORK = Path(os.environ.get("WORK", "/nonexistent"))

from strandxai.step10a import clonality as cl            # noqa: E402
from strandxai.step10a import exact_search as ex         # noqa: E402
from strandxai.step10a import postprocess as pp          # noqa: E402
from strandxai.step10a import regions as rg              # noqa: E402
from strandxai.step10a import representations as rp      # noqa: E402


def mk(snps, nulls=(), minors=(), indels=None):
    return cl.IsolateCalls(snps=dict(snps), null_positions=set(nulls),
                           minor_positions=set(minors), indels=dict(indels or {}))


def pair(a, b):
    return ex.prepare({"a": a, "b": b}, ["a", "b"])


# --- Finding 1: unsafe pruning -----------------------------------------

def test_reviewer_counterexample_multiallelic_position():
    """A has allele a at 100, B has allele c at 100: xor is 2, distance is 1."""
    pa, pb = pair(mk({100: 0}), mk({100: 1}))
    assert len(pa.codes ^ pb.codes) == 2
    assert ex.exact_distance(pa, pb) == 1
    assert ex.lower_bound(pa, pb) <= ex.exact_distance(pa, pb)


def test_previously_missed_pair_at_the_threshold_is_found():
    """True distance 20 with one multi-allelic position: the old bound said 21."""
    shared = {i: 0 for i in range(1, 500)}
    a, b = dict(shared), dict(shared)
    for p in range(1000, 1019):
        b[p] = 1
    a[2000], b[2000] = 0, 1
    ca, cb = mk(a), mk(b)
    assert cl.snp_distance(ca, cb) == 20
    hits, _ = ex.search({"a": ca, "b": cb}, ["a", "b"], threshold=20)
    assert hits == [(0, 1, 20)]


@pytest.mark.parametrize("seed", [1, 7, 13, 29, 101])
def test_lower_bound_never_exceeds_true_distance(seed):
    """Adversarial: dense multi-allelic overlap plus masking."""
    rng = random.Random(seed)
    for _ in range(800):
        pos = list(range(1, 60))          # small space -> many shared positions
        a = {p: rng.randint(0, 3) for p in rng.sample(pos, 25)}
        b = {p: rng.randint(0, 3) for p in rng.sample(pos, 25)}
        ca = mk(a, rng.sample(pos, 4), rng.sample(pos, 3))
        cb = mk(b, rng.sample(pos, 4), rng.sample(pos, 3))
        pa, pb = pair(ca, cb)
        assert ex.lower_bound(pa, pb) <= cl.snp_distance(ca, cb)


@pytest.mark.parametrize("seed", [2, 11, 23])
def test_search_equals_brute_force_under_multiallelic_pressure(seed):
    rng = random.Random(seed)
    pos = list(range(1, 80))
    calls = {}
    for k in range(40):
        s = {p: rng.randint(0, 3) for p in rng.sample(pos, 30)}
        calls[f"u{k:03d}"] = mk(s, rng.sample(pos, 3), rng.sample(pos, 2))
    uids = sorted(calls)
    brute = sorted(
        (i, j, cl.snp_distance(calls[uids[i]], calls[uids[j]]))
        for i in range(len(uids)) for j in range(i + 1, len(uids))
        if cl.snp_distance(calls[uids[i]], calls[uids[j]]) <= 20
    )
    hits, _ = ex.search(calls, uids, threshold=20)
    assert sorted(hits) == brute


def test_bound_is_defined_on_positions_not_codes():
    """Guards against a regression to the code-based form."""
    a = mk({10: 0, 20: 1, 30: 2})
    b = mk({10: 1, 20: 2, 30: 3})        # three multi-allelic positions
    pa, pb = pair(a, b)
    assert len(pa.codes ^ pb.codes) == 6
    assert len(pa.positions ^ pb.positions) == 0
    assert ex.lower_bound(pa, pb) == 0
    assert ex.exact_distance(pa, pb) == 3


def test_masking_still_only_removes_differences():
    a = mk({10: 0, 20: 1, 30: 2})
    b = mk({10: 0, 20: 1}, nulls=[30])
    pa, pb = pair(a, b)
    assert ex.exact_distance(pa, pb) == 0
    assert ex.lower_bound(pa, pb) <= 0


def test_heteroresistant_position_excluded_and_bound_safe():
    a = mk({10: 0, 20: 1, 30: 2})
    b = mk({10: 0, 20: 1}, minors=[30])
    pa, pb = pair(a, b)
    assert ex.exact_distance(pa, pb) == 0
    assert ex.lower_bound(pa, pb) <= 0


# --- Finding 2: validity criterion -------------------------------------

def test_identical_isolates_are_not_scored_as_uninformative():
    """The old floor would reject two genuinely identical genomes."""
    a = mk({100: 0})
    b = mk({100: 0})
    pa, pb = pair(a, b)
    assert ex.exact_distance(pa, pb) == 0
    assert ex.comparable_positions(pa, pb) == 1   # tiny union, yet fully informative


def test_validity_is_genome_level_not_pair_level():
    p_ok = pp.Pair("a", "b", 0, 1, "development", "test", True, True)
    p_bad = pp.Pair("c", "d", 0, 5000, "development", "test", True, False)
    assert pp.valid(p_ok) is True       # tiny union but both genomes callable
    assert pp.valid(p_bad) is False     # huge union but one genome not callable


def test_callability_uses_coverage_and_depth():
    from strandxai.step10a.cohort import MIN_TB_COVERAGE, MIN_TB_DEPTH, Isolate
    base = dict(uniqueid="x", site="01", subject="s", lab="l", iso=1,
                phenotype="R", lineage="lineage4", sublineage="lineage4",
                country="X")
    assert Isolate(**base, tb_coverage=99.0, tb_depth=50.0).passes_callability
    assert not Isolate(**base, tb_coverage=99.0,
                       tb_depth=MIN_TB_DEPTH - 1).passes_callability
    assert not Isolate(**base, tb_coverage=MIN_TB_COVERAGE - 1,
                       tb_depth=50.0).passes_callability
    assert not Isolate(**base, tb_coverage=None, tb_depth=None).passes_callability


# --- Finding 3: indel information --------------------------------------

def test_indel_records_are_retained_with_coordinates():
    c = mk({10: 0}, indels={761102: "761102_ins_ttc"})
    assert c.indels == {761102: "761102_ins_ttc"}
    assert c.n_indel == 1


@pytest.mark.parametrize("variant,span", [
    ("761102_ins_ttc", 1),
    ("761115_del_aac", 3),
    ("761101_del_aattcatgg", 9),
    ("100_del_5", 5),
    ("761115_minorindel", 1),
])
def test_indel_span_is_computed_from_the_variant_string(variant, span):
    assert rp.indel_span(variant) == span


def test_indel_span_is_masked_in_the_reconstructed_sequence():
    ref = "A" * 200
    region = rg.Region("t", "T", 11, 40, "+", "target")
    rep = rp.ReconstructionReport()
    seq = rp.reconstruct_region(ref, region,
                                mk({12: 1}, indels={15: "15_del_aac"}), report=rep)
    assert len(seq) == region.length      # coordinate anchoring preserved
    assert seq[4:7] == "NNN"              # positions 15,16,17 masked
    assert rep.indels_in_region == 1
    assert rep.masked_indel_span == 3


def test_rpob_indel_features_are_exposed():
    calls = {"a": mk({}, indels={761102: "761102_ins_ttc"}),
             "b": mk({}, indels={1: "1_ins_a"})}     # outside rpoB
    feats = rp.region_indel_features(calls, rg.RPOB)
    assert feats == [(761102, "761102_ins_ttc")]


def test_known_rpob_indel_positions_fall_inside_the_rrdr():
    """Observed rpoB indels include RRDR positions, so they cannot be dropped."""
    lo = rg.codon_to_genome(rg.RPOB, rg.RRDR_CODONS[0])[0]
    hi = rg.codon_to_genome(rg.RPOB, rg.RRDR_CODONS[1])[2]
    for pos in (761083, 761101, 761102, 761115, 761134):
        assert lo <= pos <= hi


# --- Finding 4: feature-selection leakage ------------------------------

def test_frequency_features_can_be_fitted_on_a_partition_only():
    calls = {"d1": mk({1: 0, 2: 1}), "d2": mk({1: 0}), "t1": mk({9: 3, 1: 0})}
    whole = rp.genome_wide_feature_space(calls, min_freq=0.5)
    dev = rp.genome_wide_feature_space(calls, min_freq=0.5, fit_on={"d1", "d2"})
    assert (9, 3) in whole          # test genome decided a feature exists
    assert (9, 3) not in dev        # fitted on development only
    assert set(dev) <= set(whole)


# --- Finding 5: history preserved --------------------------------------

def test_superseded_results_are_preserved():
    assert (SUPERSEDED / "clonality_audit.json").exists()
    readme = (SUPERSEDED / "README.md").read_text()
    assert "superseded" in readme.lower()
    for token in ("multi-allelic", "callability", "missing", "indel"):
        assert token in readme.lower()


@pytest.mark.skipif(not (RESULTS / "clonality_audit.json").exists(),
                    reason="corrected clonality audit not present")
def test_corrected_audit_records_the_fixes():
    d = json.loads((RESULTS / "clonality_audit.json").read_text())
    assert d["isolates_excluded_no_variant_data"]["count"] > 0
    assert d["indels"]["indels_inside_rpoB"] > 0
    assert "positions" in d["search"]["early_exit_bound"].lower()
