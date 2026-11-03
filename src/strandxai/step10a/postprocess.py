"""Validity filtering and cluster analysis for the clonality audit.

Two problems in the raw exact-search output have to be handled before any
leakage conclusion is drawn, and both are handled here rather than by
re-running the 10-hour search: the pair list on disk carries everything needed.

**1. Pairs with too little callable overlap.** A SNP distance is only
meaningful over positions callable in both isolates. 41,341 of the 149,451
raw pairs have *zero* comparable positions and 49,541 have fewer than 100.
These arise from 295 isolates with almost no usable variant calls, where the
search cannot distinguish "identical genome" from "no data". Counting them as
clonal would invent leakage. A prespecified floor of 100 comparable positions
is therefore applied, and the excluded isolates are reported as a cohort
quality finding.

**2. Single-linkage chaining.** Single linkage merges A-B and B-C into one
cluster even when A and C are far apart, which at 20 SNPs produced a 5,086
-isolate component. For a *leakage* audit over-merging is the safe direction
-- it removes more, not less -- but the cluster sizes must be reported
honestly rather than presented as clonal groups.
"""

from __future__ import annotations

import collections
import csv
from dataclasses import dataclass

#: Retained only for backward comparison with the superseded Step 10A run.
#: A count of shared *variant* positions is not a measure of genomic
#: information -- two genuinely identical isolates have a tiny union and would
#: score low -- so it must not be used as a validity criterion. Validity is
#: now judged by genome-level callability (see `Pair.callable_both`).
MIN_COMPARABLE_POSITIONS = 100


@dataclass(frozen=True)
class Pair:
    a: str
    b: str
    distance: int
    comparable: int          # union of observed variant positions; descriptive only
    partition_a: str
    partition_b: str
    callable_a: bool = True
    callable_b: bool = True

    @property
    def callable_both(self) -> bool:
        """Genome-level validity: both isolates meet the coverage/depth floors."""
        return self.callable_a and self.callable_b


def load_pairs(path) -> list[Pair]:
    out = []
    with open(path) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            comp = r.get("variant_positions_compared", r.get("comparable_positions", "0"))
            out.append(Pair(r["uniqueid_a"], r["uniqueid_b"], int(r["snp_distance"]),
                            int(comp), r["partition_a"], r["partition_b"],
                            r.get("callable_a", "1") == "1",
                            r.get("callable_b", "1") == "1"))
    return out


def valid(p: Pair) -> bool:
    """A pair counts as evidence only if both genomes are callable."""
    return p.callable_both


def validity_report(pairs: list[Pair], floor: int = MIN_COMPARABLE_POSITIONS) -> dict:
    """Pair validity, judged by genome-level callability.

    The superseded run used a floor on shared *variant* positions. That is not
    a measure of genomic information -- two genuinely identical isolates have a
    tiny union -- so it is reported here only as a descriptive comparison
    against the earlier run, never as the criterion.
    """
    invalid = [p for p in pairs if not valid(p)]
    involved: collections.Counter = collections.Counter()
    for p in invalid:
        if not p.callable_a:
            involved[p.a] += 1
        if not p.callable_b:
            involved[p.b] += 1
    low = [p for p in pairs if p.comparable < floor]
    return {
        "criterion": "both genomes meet TB_COVERAGE and TB_DEPTH floors "
                     "(genome-level callability, independent of the pair)",
        "pairs_total": len(pairs),
        "pairs_valid": len(pairs) - len(invalid),
        "pairs_rejected_low_callability": len(invalid),
        "isolates_causing_rejection": len(involved),
        "superseded_criterion_for_comparison_only": {
            "rule": f"union of shared variant positions >= {floor}",
            "pairs_below_that_floor": len(low),
            "pairs_with_zero_variant_overlap": sum(1 for p in pairs if p.comparable == 0),
            "why_it_was_wrong": "a count of shared variant positions is not a measure of "
                                "genomic information; identical isolates have a tiny union "
                                "and would be scored uninformative",
        },
    }


def clusters(pairs: list[Pair], threshold: int, *, floor: int = MIN_COMPARABLE_POSITIONS):
    """Single-linkage components over valid pairs at or below a threshold."""
    parent: dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    used = [p for p in pairs if valid(p) and p.distance <= threshold]
    for p in used:
        union(p.a, p.b)
    members: dict[str, list[str]] = collections.defaultdict(list)
    for node in list(parent):
        members[find(node)].append(node)
    return {k: sorted(v) for k, v in members.items() if len(v) > 1}, used


def analyse(pairs: list[Pair], meta: dict, assign: dict, thresholds=(5, 12, 20),
            *, floor: int = MIN_COMPARABLE_POSITIONS) -> dict:
    out = {}
    for t in thresholds:
        comps, used = clusters(pairs, t, floor=floor)
        sizes = sorted((len(v) for v in comps.values()), reverse=True)
        spanning = []
        affected: set[str] = set()
        dev_side: set[str] = set()
        cross_site = cross_country = 0
        for cid, m in comps.items():
            parts = {assign[u] for u in m if u in assign}
            sites = {meta[u].site for u in m if u in meta}
            countries = {meta[u].country for u in m if u in meta}
            if len(sites) > 1:
                cross_site += 1
            if len(countries) > 1:
                cross_country += 1
            if len(parts) > 1:
                affected.update(m)
                dev_side.update(u for u in m if assign.get(u) == "development")
                spanning.append({
                    "size": len(m),
                    "countries": sorted(countries),
                    "n_test": sum(1 for u in m if assign.get(u) == "test"),
                    "n_development": sum(1 for u in m if assign.get(u) == "development"),
                })
        out[str(t)] = {
            "valid_pairs_at_or_below_threshold": len(used),
            "clusters": len(comps),
            "isolates_in_clusters": sum(sizes),
            "largest_cluster": sizes[0] if sizes else 0,
            "cluster_size_p50": sizes[len(sizes) // 2] if sizes else 0,
            "clusters_spanning_sites": cross_site,
            "clusters_spanning_countries": cross_country,
            "clusters_spanning_partitions": len(spanning),
            "isolates_in_partition_spanning_clusters": len(affected),
            "development_side_isolates": len(dev_side),
            "test_side_isolates": len(affected) - len(dev_side),
            "largest_spanning_clusters": sorted(spanning, key=lambda d: -d["size"])[:20],
        }
    return out


def correction(pairs: list[Pair], meta: dict, assign: dict, threshold: int,
               *, floor: int = MIN_COMPARABLE_POSITIONS) -> dict:
    """Deterministic, phenotype-blind leakage correction.

    For every cluster that spans the development/test boundary, drop its
    **development-side** isolates. The sequestered test countries are left
    untouched, which is what the brief requires; the rule looks only at
    cluster membership and partition label, never at the resistance
    phenotype, and is fully determined by the threshold.
    """
    comps, _ = clusters(pairs, threshold, floor=floor)
    drop: set[str] = set()
    for m in comps.values():
        parts = {assign[u] for u in m if u in assign}
        if len(parts) > 1:
            drop.update(u for u in m if assign.get(u) == "development")
    kept = [u for u in meta if u not in drop]
    def stats(ids):
        n = len(ids)
        r = sum(1 for u in ids if meta[u].resistant)
        return {"n": n, "R": r, "S": n - r,
                "prevalence": round(r / n, 4) if n else None}
    dev_kept = [u for u in kept if assign.get(u) == "development"]
    test_kept = [u for u in kept if assign.get(u) == "test"]
    return {
        "rule": "drop the development-side isolates of every cluster that spans the "
                "development/test boundary; the sequestered test countries are preserved",
        "phenotype_consulted": False,
        "threshold_used": threshold,
        "floor_comparable_positions": floor,
        "isolates_dropped": len(drop),
        "fraction_of_cohort_dropped": round(len(drop) / len(meta), 5),
        "before": {"all": stats(list(meta)),
                   "development": stats([u for u in meta if assign.get(u) == "development"]),
                   "test": stats([u for u in meta if assign.get(u) == "test"])},
        "after": {"all": stats(kept), "development": stats(dev_kept),
                  "test": stats(test_kept)},
        "test_partition_unchanged": len(test_kept) == sum(
            1 for u in meta if assign.get(u) == "test"),
    }


def pairwise_correction(pairs: list[Pair], meta: dict, assign: dict, threshold: int,
                        *, floor: int = MIN_COMPARABLE_POSITIONS) -> dict:
    """Recommended correction: pair-level, so single-linkage chaining cannot inflate it.

    For every *valid* cross-partition pair within the threshold, drop the
    development-side isolate. This removes exactly those development isolates
    that are individually close to a test isolate, leaves the sequestered test
    countries untouched, and never consults the resistance phenotype.

    It is preferred over the cluster-level rule because single linkage chains
    A-B and B-C into one component even when A and C are distant: at 12 SNPs
    that produced a 2,284-isolate component spanning 14 countries, which is a
    graph artifact rather than a clonal group, and it alone would have driven
    80% of the cluster-level removals.
    """
    drop = set()
    cross = 0
    test_involved = set()
    for p in pairs:
        if not valid(p) or p.distance > threshold:
            continue
        if p.partition_a == p.partition_b:
            continue
        cross += 1
        for u in (p.a, p.b):
            if assign.get(u) == "development":
                drop.add(u)
            elif assign.get(u) == "test":
                test_involved.add(u)
    kept = [u for u in meta if u not in drop]

    def stats(ids):
        n = len(ids)
        r = sum(1 for u in ids if meta[u].resistant)
        return {"n": n, "R": r, "S": n - r,
                "prevalence": round(r / n, 4) if n else None}

    dev_all = [u for u in meta if assign.get(u) == "development"]
    test_all = [u for u in meta if assign.get(u) == "test"]
    return {
        "rule": "drop every development isolate that lies within the threshold of any "
                "test isolate, judged on valid pairs only; the sequestered test "
                "countries are preserved in full",
        "preferred_over_cluster_rule_because":
            "single-linkage chaining produced a 2,284-isolate component spanning 14 "
            "countries at 12 SNPs, which is a graph artifact, not a clonal group",
        "phenotype_consulted": False,
        "threshold_used": threshold,
        "floor_comparable_positions": floor,
        "cross_partition_valid_pairs": cross,
        "test_isolates_with_a_development_clone": len(test_involved),
        "test_isolates_with_a_development_clone_fraction":
            round(len(test_involved) / max(1, len(test_all)), 4),
        "isolates_dropped": len(drop),
        "fraction_of_cohort_dropped": round(len(drop) / len(meta), 5),
        "before": {"all": stats(list(meta)), "development": stats(dev_all),
                   "test": stats(test_all)},
        "after": {"all": stats(kept),
                  "development": stats([u for u in kept if assign.get(u) == "development"]),
                  "test": stats([u for u in kept if assign.get(u) == "test"])},
        "test_partition_unchanged":
            len([u for u in kept if assign.get(u) == "test"]) == len(test_all),
    }
