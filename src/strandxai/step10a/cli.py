"""Step 10A command line: cohort, clonality audit, representations.

Phase A only. Nothing here trains a model or touches the sequestered test
partition's labels.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

from . import clonality as cl
from . import exact_search as ex
from . import regions as rg
from . import representations as rp
from .cohort import (PARTITION_SEED, SITE_SIZE_FLOOR, assign_partition,
                     build_cohort, country_groups, partition)
from .paths import (RELEASE_DATE, RELEASE_LICENSE, RELEASE_VERSION, ZENODO_DOI,
                    manifest, r3_file)

R3_FILES = ["DST_MEASUREMENTS.parquet", "GENOMES.parquet", "SITES.csv.gz",
            "VARIANTS.parquet", "EFFECTS.parquet", "NC_000962.3.fasta"]


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_reference() -> str:
    parts = []
    with r3_file("NC_000962.3.fasta").open() as fh:
        for line in fh:
            if not line.startswith(">"):
                parts.append(line.strip())
    return "".join(parts).upper()


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=False) + "\n")
    _log(f"wrote {path}")


# --- cohort -------------------------------------------------------------

def cmd_cohort(args) -> int:
    _log("rebuilding cohort from Release 3")
    cohort, audit = build_cohort()
    part = partition(cohort)
    assign = assign_partition(cohort)
    groups = country_groups(cohort)

    by_site = collections.defaultdict(lambda: {"n": 0, "R": 0})
    by_country = collections.defaultdict(lambda: {"n": 0, "R": 0, "sites": set()})
    by_lineage = collections.defaultdict(lambda: {"n": 0, "R": 0})
    by_part = collections.defaultdict(lambda: {"n": 0, "R": 0,
                                               "lineage": collections.Counter()})
    for r in cohort:
        for d, key in ((by_site, r.site), (by_lineage, r.lineage)):
            d[key]["n"] += 1
            d[key]["R"] += int(r.resistant)
        by_country[r.country]["n"] += 1
        by_country[r.country]["R"] += int(r.resistant)
        by_country[r.country]["sites"].add(r.site)
        p = assign[r.uniqueid]
        by_part[p]["n"] += 1
        by_part[p]["R"] += int(r.resistant)
        by_part[p]["lineage"][r.lineage] += 1

    def prev(d):
        return round(d["R"] / d["n"], 4) if d["n"] else None

    summary = {
        "step": "10A",
        "phase": "A (data preparation and leakage validation)",
        "source": {
            "dataset": "CRyPTIC Consortium Dataset",
            "version": RELEASE_VERSION, "release_date": RELEASE_DATE,
            "doi": ZENODO_DOI, "license": RELEASE_LICENSE,
            "reference": rg.REFERENCE_ACCESSION,
            "phenotype_definitions": "Release 3 (TMAS plate reading); Release 1 labels are NOT reused",
        },
        "file_manifest_sha256": [f.as_dict() for f in manifest(R3_FILES)],
        "selection_rules": {
            "drug": "RIF",
            "phenotype": "R or S",
            "quality": "HIGH or MEDIUM",
            "repeat_measurements": "all usable measurements for an isolate must agree",
            "genome_required": True,
            "site_label": "genuine CRyPTIC site only; pooled 'ENA' and site.00 'Not CRyPTIC' excluded",
            "deduplication": "one isolate per (site, subject), lowest iso number",
            "site_size_floor": SITE_SIZE_FLOOR,
            "phenotype_used_in_selection": False,
        },
        "filter_audit": audit.as_dict(),
        "cohort": {
            "n": len(cohort),
            "n_resistant": sum(r.resistant for r in cohort),
            "n_susceptible": sum(not r.resistant for r in cohort),
            "prevalence": round(sum(r.resistant for r in cohort) / len(cohort), 4),
            "n_sites": len({r.site for r in cohort}),
            "n_countries": len({r.country for r in cohort}),
            "n_subjects": len({(r.site, r.subject) for r in cohort}),
        },
        "expected_from_step_09a": {"n": 28824, "n_sites": 16, "n_countries": 15},
        "by_site": {k: {**v, "prevalence": prev(v)} for k, v in sorted(by_site.items())},
        "by_country": {k: {"n": v["n"], "R": v["R"], "prevalence": prev(v),
                           "sites": sorted(v["sites"])}
                       for k, v in sorted(by_country.items())},
        "by_lineage": {k: {**v, "prevalence": prev(v)} for k, v in sorted(by_lineage.items())},
        "partition": {
            "seed": PARTITION_SEED,
            "rule": "country groups shuffled with fixed seed, taken until test >= 25% of isolates; "
                    "resistance prevalence never consulted",
            "test_countries": part["test"],
            "development_countries": part["development"],
            "by_partition": {
                k: {"n": v["n"], "R": v["R"], "prevalence": prev(v),
                    "lineage_fraction": {lk: round(lv / v["n"], 4)
                                         for lk, lv in v["lineage"].most_common(6)}}
                for k, v in sorted(by_part.items())
            },
        },
        "country_groups": groups,
    }
    out = Path(args.out_dir) / "cohort_summary.json"
    _write(out, summary)

    work = Path(args.work_dir) if args.work_dir else None
    if work:
        work.mkdir(parents=True, exist_ok=True)
        tsv = work / "cohort.tsv"
        with tsv.open("w") as fh:
            fh.write("UNIQUEID\tsite\tcountry\tsubject\tphenotype\tlineage\tsublineage\tpartition\n")
            for r in sorted(cohort, key=lambda r: r.uniqueid):
                fh.write(f"{r.uniqueid}\t{r.site}\t{r.country}\t{r.subject}\t{r.phenotype}\t"
                         f"{r.lineage}\t{r.sublineage}\t{assign[r.uniqueid]}\n")
        _log(f"wrote {tsv}")

    ok = (len(cohort) == 28824 and len({r.site for r in cohort}) == 16
          and len({r.country for r in cohort}) == 15)
    _log(f"cohort n={len(cohort)} sites={len({r.site for r in cohort})} "
         f"countries={len({r.country for r in cohort})} -> "
         f"{'MATCHES' if ok else 'DOES NOT MATCH'} Step 9A")
    return 0 if ok else 1


# --- clonality ----------------------------------------------------------

def cmd_clonality(args) -> int:
    cohort, _ = build_cohort()
    assign = assign_partition(cohort)
    meta = {r.uniqueid: r for r in cohort}
    wanted = set(meta)
    _log(f"loading variant calls for {len(wanted)} isolates (streaming)")

    def progress(bi, rows):
        if bi % 20 == 0:
            _log(f"  batch {bi}: {rows:,} cohort rows kept")

    calls, audit = cl.load_calls(wanted, progress=progress)
    _log(f"call audit: {audit.as_dict()}")

    # Isolates with no rows in VARIANTS are NOT reference-identical. Their
    # genome quality is excellent (coverage >=97.6%, median depth 77.8x) and
    # they span lineages 1-4, yet a lineage-2 genome cannot differ from the
    # lineage-4 H37Rv reference by zero SNPs. Most of them still carry rows in
    # EFFECTS, so their variant data is missing from VARIANTS, not absent
    # because they match the reference. They are excluded from the relatedness
    # search rather than treated as a clique of identical genomes.
    no_variant_data = sorted(wanted - set(calls))
    _log(f"{len(no_variant_data)} isolates have NO rows in VARIANTS; excluded from "
         f"the relatedness search (missing data, not reference-identical)")
    sizes = sorted(len(c.snps) for c in calls.values())
    nulls = sorted(len(c.null_positions) for c in calls.values())
    minors = sorted(len(c.minor_positions) for c in calls.values())

    uids = sorted(calls)
    packed = ex.prepare(calls, uids)
    _log("packed; starting EXACT all-pairs search (no blocking assumption)")

    t0 = time.time()
    n = len(uids)

    def rprog(i, examined, hits):
        if i % 1000 == 0:
            el = time.time() - t0
            frac = examined / max(1, n * (n - 1) / 2)
            _log(f"  row {i}/{n}  {examined:,} pairs ({frac:.1%})  {hits} hits  "
                 f"{el/60:.1f} min elapsed")

    pairs_idx, stats = ex.search(packed, uids, threshold=max(cl.SNP_THRESHOLDS),
                                 progress=rprog)
    elapsed = time.time() - t0
    _log(f"exact search done in {elapsed/60:.1f} min: {len(pairs_idx)} pairs "
         f"<= {max(cl.SNP_THRESHOLDS)} SNPs")

    pairs = [(uids[i], uids[j], d) for i, j, d in pairs_idx]
    comparable = [ex.comparable_positions(packed[i], packed[j])
                  for i, j, _ in pairs_idx]
    comparable_sorted = sorted(comparable)

    # The sublineage-blocking approach this replaces, kept as a reported
    # refutation rather than quietly dropped.
    _log("quantifying why sublineage blocking was rejected")
    sub_of = {u: str(meta[u].sublineage) for u in uids}
    labels = set(sub_of.values())
    nested_labels = {s for s in labels if any(t != s and t.startswith(s + ".")
                                              for t in labels)}
    n_nested = sum(1 for u in uids if sub_of[u] in nested_labels)
    cross_block = sum(1 for i, j, _ in pairs_idx if sub_of[uids[i]] != sub_of[uids[j]])
    blocking_note = {
        "approach_rejected": "blocking pairwise comparisons by SUBLINEAGE",
        "reason": "sublineage labels are hierarchical, so an isolate called at a parent "
                  "level (e.g. lineage2.2) and a near-identical one called at a child "
                  "level (lineage2.2.7) fall in different blocks",
        "isolates_with_a_parent_level_label": n_nested,
        "fraction_of_cohort": round(n_nested / len(uids), 4),
        "ambiguous_labels_containing_slash": sum(1 for u in uids if "/" in sub_of[u]),
        "close_pairs_that_cross_sublineage_blocks": cross_block,
        "close_pairs_total": len(pairs_idx),
        "fraction_of_close_pairs_blocking_would_have_missed":
            round(cross_block / len(pairs_idx), 4) if pairs_idx else None,
        "resolution": "blocking abandoned; every pair is compared exactly",
    }
    _log(f"  {blocking_note}")

    results = {}
    for t in cl.SNP_THRESHOLDS:
        lab = ex.cluster_single_linkage(n, pairs_idx, t)
        members = collections.defaultdict(list)
        for k, uid in enumerate(uids):
            members[lab[k]].append(uid)
        multi = {cid: m for cid, m in members.items() if len(m) > 1}
        cross_subject = cross_site = cross_country = cross_part = 0
        iso_cross_part = set()
        detail = []
        for cid, m in multi.items():
            subjects = {(meta[u].site, meta[u].subject) for u in m}
            sites = {meta[u].site for u in m}
            countries = {meta[u].country for u in m}
            parts = {assign[u] for u in m}
            if len(subjects) > 1:
                cross_subject += 1
            if len(sites) > 1:
                cross_site += 1
            if len(countries) > 1:
                cross_country += 1
            if len(parts) > 1:
                cross_part += 1
                iso_cross_part.update(m)
                detail.append({
                    "cluster_id": int(cid), "size": len(m),
                    "countries": sorted(countries), "sites": sorted(sites),
                    "n_test": sum(1 for u in m if assign[u] == "test"),
                    "n_development": sum(1 for u in m if assign[u] == "development"),
                })
        results[str(t)] = {
            "pairs_below_threshold": sum(1 for _, _, d in pairs_idx if d <= t),
            "clusters_with_more_than_one_isolate": len(multi),
            "isolates_in_such_clusters": sum(len(m) for m in multi.values()),
            "largest_cluster": max((len(m) for m in multi.values()), default=0),
            "clusters_spanning_subjects": cross_subject,
            "clusters_spanning_sites": cross_site,
            "clusters_spanning_countries": cross_country,
            "clusters_spanning_partitions": cross_part,
            "isolates_in_partition_spanning_clusters": len(iso_cross_part),
            "isolates_in_partition_spanning_clusters_fraction":
                round(len(iso_cross_part) / len(uids), 5),
            "partition_spanning_clusters": sorted(detail, key=lambda d: -d["size"])[:50],
        }
        _log(f"  threshold {t}: {len(multi)} clusters, {cross_part} cross-partition, "
             f"{len(iso_cross_part)} isolates affected")

    audit_out = {
        "step": "10A", "task": "2 (genomic clonality audit)",
        "distance_definition": {
            "unit": "core-genome SNP differences over positions callable in BOTH isolates",
            "min_coverage": cl.MIN_COVERAGE,
            "repeat_regions_excluded": list(cl.REPEAT_PREFIXES),
            "indels": "excluded from the distance and counted separately",
            "uncallable_positions": "excluded for that isolate; never read as reference",
            "heteroresistant_positions": "excluded; neither reference nor alternate",
            "multi_allelic_positions": "counted once, not twice",
            "absence_of_a_row": "treated as a called reference base, justified because the "
                                "release emits a row for every non-reference and every "
                                "uncallable position",
        },
        "thresholds": list(cl.SNP_THRESHOLDS),
        "primary_threshold": cl.PRIMARY_THRESHOLD,
        "call_audit": audit.as_dict(),
        "indels": {
            "isolates_with_at_least_one_indel": sum(1 for c in calls.values() if c.indels),
            "total_indel_records_retained": sum(len(c.indels) for c in calls.values()),
            "indels_inside_rpoB": sum(
                1 for c in calls.values() for p in c.indels
                if rg.RPOB.start <= p <= rg.RPOB.end),
            "isolates_with_an_rpoB_indel": sum(
                1 for c in calls.values()
                if any(rg.RPOB.start <= p <= rg.RPOB.end for p in c.indels)),
        },
        "isolates": {
            "n_in_cohort": len(wanted),
            "n_searched": len(calls),
            "excluded_no_variant_rows": len(no_variant_data),
            "snps_per_isolate_median": sizes[len(sizes) // 2],
            "snps_per_isolate_p05": sizes[len(sizes) // 20],
            "snps_per_isolate_p95": sizes[int(len(sizes) * 0.95)],
            "uncallable_positions_median": nulls[len(nulls) // 2],
            "uncallable_positions_p95": nulls[int(len(nulls) * 0.95)],
            "heteroresistant_positions_median": minors[len(minors) // 2],
            "heteroresistant_positions_p95": minors[int(len(minors) * 0.95)],
        },
        "search": {
            "strategy": "EXACT all-pairs; no blocking. The dense matrix is never "
                        "materialised: pairs are streamed and only close ones kept.",
            "total_pairs": n * (n - 1) // 2,
            "pairs_examined": stats["pairs_examined"],
            "discarded_by_provable_early_exit": stats["early_exit"],
            "pairs_fully_evaluated": stats["pairs_fully_evaluated"],
            "early_exit_bound": ex.EARLY_EXIT_BOUND_DESCRIPTION,
            "runtime_minutes": round(elapsed / 60, 1),
        },
        "rejected_blocking_approach": blocking_note,
        "isolates_excluded_no_variant_data": {
            "count": len(no_variant_data),
            "reason": "no rows in VARIANTS.parquet; genome quality is high and lineage "
                      "assignments are incompatible with being reference-identical, so "
                      "this is missing variant data rather than an identical genome",
            "examples": no_variant_data[:10],
        },
        "comparison_validity": {
            "note": "variant_positions_compared counts only the union of OBSERVED "
                    "variant positions that were evaluable. It is NOT a measure of "
                    "genomic information: two genuinely identical isolates have a tiny "
                    "union and would score low. Validity is judged instead by "
                    "genome-level callability (TB_COVERAGE, TB_DEPTH) per isolate.",
            "comparable_positions_median":
                comparable_sorted[len(comparable_sorted) // 2] if comparable_sorted else None,
            "comparable_positions_p05":
                comparable_sorted[len(comparable_sorted) // 20] if comparable_sorted else None,
            "pairs_with_fewer_than_100_comparable_positions":
                sum(1 for c in comparable if c < 100),
        },
        "by_threshold": results,
    }
    _write(Path(args.out_dir) / "clonality_audit.json", audit_out)

    work = Path(args.work_dir) if args.work_dir else None
    if work:
        work.mkdir(parents=True, exist_ok=True)
        p = work / "clonal_pairs.tsv"
        with p.open("w") as fh:
            fh.write("uniqueid_a\tuniqueid_b\tsnp_distance\tvariant_positions_compared\t"
                     "country_a\tcountry_b\tpartition_a\tpartition_b\t"
                     "callable_a\tcallable_b\n")
            for (a, b, d), comp in sorted(zip(pairs, comparable), key=lambda x: x[0][2]):
                fh.write(f"{a}\t{b}\t{d}\t{comp}\t{meta[a].country}\t{meta[b].country}\t"
                         f"{assign[a]}\t{assign[b]}\t"
                         f"{int(meta[a].passes_callability)}\t"
                         f"{int(meta[b].passes_callability)}\n")
        _log(f"wrote {p}")
    return 0


# --- finalize: validity filtering, clusters, leakage correction ----------

def cmd_finalize(args) -> int:
    """Rebuild the clonality audit from the saved pair list.

    Separated from the search so the validity floor and the leakage
    correction can be revised without repeating a 10-hour all-pairs pass.
    """
    from . import postprocess as pp

    cohort, _ = build_cohort()
    meta = {r.uniqueid: r for r in cohort}
    assign = assign_partition(cohort)
    pairs_path = Path(args.work_dir or ".") / "clonal_pairs.tsv"
    _log(f"loading pairs from {pairs_path}")
    pairs = pp.load_pairs(pairs_path)
    _log(f"{len(pairs)} raw pairs")

    validity = pp.validity_report(pairs)
    _log(f"validity: {validity}")

    # isolates that cannot support a relatedness judgement at all
    low_ids = collections.Counter()
    for q in pairs:
        if q.comparable < pp.MIN_COMPARABLE_POSITIONS:
            low_ids[q.a] += 1
            low_ids[q.b] += 1
    only_low = sorted(
        u for u in low_ids
        if not any(q.comparable >= pp.MIN_COMPARABLE_POSITIONS
                   for q in pairs if q.a == u or q.b == u)
    ) if args.slow_scan else sorted(low_ids)

    analysis = pp.analyse(pairs, meta, assign)
    for t, v in analysis.items():
        _log(f"  threshold {t}: {v['clusters']} clusters, "
             f"{v['clusters_spanning_partitions']} cross-partition, "
             f"{v['isolates_in_partition_spanning_clusters']} isolates affected")

    corr = {str(t): pp.pairwise_correction(pairs, meta, assign, t) for t in (5, 12, 20)}
    corr_cluster = {str(t): pp.correction(pairs, meta, assign, t) for t in (5, 12, 20)}
    for t, c in corr.items():
        _log(f"  pair-level correction at {t}: drop {c['isolates_dropped']} "
             f"({c['fraction_of_cohort_dropped']:.2%}), test preserved="
             f"{c['test_partition_unchanged']}, "
             f"cluster-level alternative would drop "
             f"{corr_cluster[t]['isolates_dropped']}")

    existing = json.loads((Path(args.out_dir) / "clonality_audit.json").read_text())
    existing["raw_by_threshold_unfiltered"] = existing.pop("by_threshold")
    # a description written by an earlier run must not outlive the fix
    existing["search"]["early_exit_bound"] = ex.EARLY_EXIT_BOUND_DESCRIPTION
    existing["validity_filter"] = validity
    existing["isolates_with_insufficient_callable_data"] = {
        "count": len(low_ids),
        "note": "these isolates appear only in pairs with too few mutually callable "
                "positions; the search cannot tell an identical genome from absent "
                "data for them, so they support no relatedness judgement",
        "examples": sorted(low_ids)[:10],
    }
    existing["by_threshold"] = analysis
    existing["leakage_correction_recommended"] = corr
    existing["leakage_correction_cluster_level_alternative"] = corr_cluster
    existing["headline"] = {
        "primary_threshold": 12,
        "valid_clonal_pairs": analysis["12"]["valid_pairs_at_or_below_threshold"],
        "clusters": analysis["12"]["clusters"],
        "clusters_spanning_partitions": analysis["12"]["clusters_spanning_partitions"],
        "isolates_affected": analysis["12"]["isolates_in_partition_spanning_clusters"],
        "cross_partition_leakage_exists": analysis["12"]["clusters_spanning_partitions"] > 0,
        "test_isolates_with_a_development_clone": corr["12"]["test_isolates_with_a_development_clone"],
        "recommended_correction_drops": corr["12"]["isolates_dropped"],
        "cohort_after_correction": corr["12"]["after"]["all"]["n"],
    }
    _write(Path(args.out_dir) / "clonality_audit.json", existing)
    return 0


# --- representations ----------------------------------------------------

def cmd_representations(args) -> int:
    cohort, _ = build_cohort()
    meta = {r.uniqueid: r for r in cohort}
    reference = load_reference()
    _log("validating rpoB coordinates against the reference")
    coord = rg.validate_rpob(reference)
    _log(f"  {coord}")

    sample_n = args.sample
    uids = sorted(meta)[:sample_n] if sample_n else sorted(meta)
    _log(f"loading calls for {len(uids)} isolates")
    calls, audit = cl.load_calls(set(uids))
    for uid in uids:
        calls.setdefault(uid, cl.IsolateCalls())

    rep = rp.ReconstructionReport()
    checks = []
    n_count = []
    for uid in uids:
        seq = rp.reconstruct_region(reference, rg.RPOB, calls[uid], report=rep)
        v = rp.validate_reconstruction(reference, rg.RPOB, seq)
        n_count.append(v["n_count"])
        if len(checks) < 5:
            checks.append({"uniqueid": uid, **v})
    n_count.sort()

    ref_rpob = reference[rg.RPOB.start - 1:rg.RPOB.end]
    rc_ref = rp.reverse_complement(ref_rpob)
    rc_checks = {
        "double_rc_is_identity": rp.reverse_complement(rc_ref) == ref_rpob,
        "rc_length_preserved": len(rc_ref) == len(ref_rpob),
        "rc_position_mapping_is_involution": all(
            rp.rc_position(len(ref_rpob), rp.rc_position(len(ref_rpob), i)) == i
            for i in (0, 1, 17, 1759, len(ref_rpob) - 1)
        ),
        "rc_of_codon450_maps_to_expected_index": rp.rc_position(
            len(ref_rpob), rg.codon_to_genome(rg.RPOB, 450)[0] - rg.RPOB.start),
    }

    rpob_feats = rp.region_feature_space(calls, rg.RPOB)
    ctrl_feats = rp.region_feature_space(calls, rg.CONTROL_PRIMARY)
    ctrl2_feats = rp.region_feature_space(calls, rg.CONTROL_SECONDARY)
    rpob_indels = rp.region_indel_features(calls, rg.RPOB)
    # Frequency-based feature selection must never be fitted across the whole
    # cohort for predictive use: that lets the test partition's genomes decide
    # which features exist. Both are reported so the gap is visible.
    assign_all = assign_partition(cohort)
    dev_ids = {u for u, part in assign_all.items() if part == "development"}
    gw_feats = rp.genome_wide_feature_space(calls, fit_on=dev_ids)
    gw_feats_cohort = rp.genome_wide_feature_space(calls)

    out = {
        "step": "10A", "task": "3 (input representations)",
        "isolates_used": len(uids),
        "is_sample": bool(sample_n),
        "reference": {"accession": rg.REFERENCE_ACCESSION, "length": len(reference),
                      "annotation": rg.ANNOTATION},
        "coordinate_validation": coord,
        "regions": {r.name: {"locus_tag": r.locus_tag, "start": r.start, "end": r.end,
                             "strand": r.strand, "length": r.length, "role": r.role}
                    for r in rg.REGIONS},
        "control_region_rule": (
            "forward-strand CDS within +/-20% of rpoB length, absent from the WHO v2 "
            "catalogue for every drug, not PE/PPE, valid ORF; then closest GC to rpoB. "
            "Selects dnaE1; narG retained as a declared secondary control."
        ),
        "variant_representation": {
            "encoding": {"reference": rp.STATE_REFERENCE, "alternate": rp.STATE_ALTERNATE,
                         "missing": rp.STATE_MISSING},
            "missing_is_explicit": True,
            "genome_wide_min_freq": rp.GENOME_WIDE_MIN_FREQ,
            "feature_counts": {
                "rpoB_snv": len(rpob_feats),
                "rpoB_indel": len(rpob_indels),
                rg.CONTROL_PRIMARY.name: len(ctrl_feats),
                rg.CONTROL_SECONDARY.name: len(ctrl2_feats),
                "genome_wide_baseline_fitted_on_development": len(gw_feats),
                "genome_wide_baseline_fitted_on_whole_cohort_LEAKY": len(gw_feats_cohort),
            },
            "feature_selection_rule": (
                "frequency thresholds are fitted on the DEVELOPMENT partition only. "
                "Fitting across the whole cohort lets the sequestered test genomes "
                "decide which features exist, which is feature leakage even though no "
                "label is read. Phase B must refit per fold on that fold's training "
                "split and freeze the feature set before calibration and testing."
            ),
            "rpoB_indel_features_sample": [list(x) for x in rpob_indels[:10]],
            "missingness_rpoB": rp.missingness_profile(calls, rpob_feats),
            "missingness_control": rp.missingness_profile(calls, ctrl_feats),
        },
        "sequence_representation": {
            "region": rg.RPOB.name,
            "length_bp": rg.RPOB.length,
            "coordinate_anchored": True,
            "indel_handling": "not applied as length changes; the region stays 3519 bp so "
                              "position i always means the same genomic base, which is what "
                              "makes reverse-complement attribution alignment well defined. "
                              "Indels are carried as separate variant features.",
            "uncertain_alleles": "uncallable and heteroresistant positions become N",
            "reconstruction_report": rep.as_dict(),
            "n_bases_per_isolate_median": n_count[len(n_count) // 2] if n_count else 0,
            "n_bases_per_isolate_p95": n_count[int(len(n_count) * 0.95)] if n_count else 0,
            "per_isolate_checks_sample": checks,
            "reverse_complement_checks": rc_checks,
        },
        "strand_caveat": (
            "Reverse-complement agreement is a meaningful test for the sequence model, "
            "where the input genuinely changes. It is close to vacuous for an "
            "orientation-normalised variant matrix, whose features are defined on the "
            "forward reference regardless of read strand. Phase B must not report one as "
            "though it were the other."
        ),
        "call_audit": audit.as_dict(),
    }
    _write(Path(args.out_dir) / "representation_validation.json", out)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="strandxai.step10a")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("cohort", cmd_cohort), ("clonality", cmd_clonality),
                     ("representations", cmd_representations),
                     ("finalize", cmd_finalize)):
        s = sub.add_parser(name)
        s.add_argument("--out-dir", default="results/step_10a")
        s.add_argument("--work-dir", default=None)
        s.add_argument("--threads", type=int, default=1)
        s.add_argument("--validation-size", type=int, default=cl.BLOCKING_VALIDATION_SIZE)
        s.add_argument("--sample", type=int, default=0)
        s.add_argument("--slow-scan", action="store_true")
        s.set_defaults(func=fn)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
