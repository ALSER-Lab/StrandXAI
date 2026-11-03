"""Task 1 — reconstruct the Step 9A eligible cohort from CRyPTIC Release 3.

Every rule here was prespecified in Step 9A (`results/step_09a/
revised_feasibility.json`) and is reproduced verbatim so the cohort is a
deterministic function of the release files. Phenotype is never consulted by
any selection rule: eligibility and partitioning use size and identity only.

R3 phenotype definitions are used throughout. R1 labels are not read.
"""

from __future__ import annotations

import collections
import csv
import gzip
import random
import re
from dataclasses import dataclass, field

import pyarrow.parquet as pq

from .paths import r3_file

# --- prespecified constants (Step 9A) -----------------------------------

DRUG = "RIF"
USABLE_PHENOTYPES = ("R", "S")
USABLE_QUALITIES = ("HIGH", "MEDIUM")
SITE_SIZE_FLOOR = 250
PARTITION_SEED = 20260901
TEST_TARGET_FRACTION = 0.25
#: site labels that carry no genuine site identity and cannot support holdout
NON_SITE_LABELS = ("ENA", "00")

#: R3 UNIQUEID schema. R1's excluded.tsv uses a *different* schema
#: (site.NN.iso.N.subject.X.lab_id.Y.seq_reps.N); never string-match across them.
UNIQUEID_RE = re.compile(r"^site\.(\w+)\.subj\.(.+)\.lab\.(.+)\.iso\.(\d+)$")


#: genome-level callability floors, from the release's own quality metrics.
#: These are independent of any pair's variant content, unlike a count of
#: shared variant positions.
MIN_TB_COVERAGE = 95.0   # percent of the reference covered
MIN_TB_DEPTH = 15.0      # mean depth over the reference


@dataclass(frozen=True)
class Isolate:
    uniqueid: str
    site: str
    subject: str
    lab: str
    iso: int
    phenotype: str
    lineage: str
    sublineage: str
    country: str
    tb_coverage: float | None = None
    tb_depth: float | None = None

    @property
    def passes_callability(self) -> bool:
        """Genome-level quality, judged per isolate and not per pair."""
        if self.tb_coverage is None or self.tb_depth is None:
            return False
        return (self.tb_coverage >= MIN_TB_COVERAGE
                and self.tb_depth >= MIN_TB_DEPTH)

    @property
    def resistant(self) -> bool:
        return self.phenotype == "R"


def parse_uniqueid(uid: str):
    m = UNIQUEID_RE.match(uid)
    if m is None:
        return None
    return m.group(1), m.group(2), m.group(3), int(m.group(4))


def load_sites() -> dict[str, dict]:
    with gzip.open(r3_file("SITES.csv.gz"), "rt") as fh:
        return {r["SITEID"]: r for r in csv.DictReader(fh)}


@dataclass
class PhenotypeAudit:
    """Counts for every isolate dropped, and why."""

    rif_rows: int = 0
    phenotype_counts: dict = field(default_factory=dict)
    quality_counts: dict = field(default_factory=dict)
    isolates_any_rif: int = 0
    isolates_usable_measurement: int = 0
    dropped_discordant: int = 0
    dropped_no_genome: int = 0
    dropped_unparsed_id: int = 0
    dropped_non_site_label: dict = field(default_factory=dict)
    dropped_subject_duplicate: int = 0
    dropped_small_site: int = 0

    def as_dict(self) -> dict:
        return {
            "rif_dst_rows": self.rif_rows,
            "rif_phenotype_counts": self.phenotype_counts,
            "rif_quality_counts": self.quality_counts,
            "isolates_with_any_rif_dst": self.isolates_any_rif,
            "isolates_with_usable_measurement": self.isolates_usable_measurement,
            "dropped_discordant_repeat_measurements": self.dropped_discordant,
            "dropped_no_genome_record": self.dropped_no_genome,
            "dropped_unparsable_uniqueid": self.dropped_unparsed_id,
            "dropped_non_site_label": self.dropped_non_site_label,
            "dropped_subject_duplicate": self.dropped_subject_duplicate,
            "dropped_site_below_size_floor": self.dropped_small_site,
        }


def build_cohort() -> tuple[list[Isolate], PhenotypeAudit]:
    """Deterministically rebuild the eligible cohort from R3 files."""
    audit = PhenotypeAudit()
    sites = load_sites()

    genomes = pq.read_table(r3_file("GENOMES.parquet")).to_pydict()
    lineage = dict(zip(genomes["UNIQUEID"], genomes["LINEAGE"]))
    sublineage = dict(zip(genomes["UNIQUEID"], genomes["SUBLINEAGE"]))
    coverage = dict(zip(genomes["UNIQUEID"], genomes["TB_COVERAGE"]))
    depth = dict(zip(genomes["UNIQUEID"], genomes["TB_DEPTH"]))
    have_genome = set(genomes["UNIQUEID"])

    dst = pq.read_table(r3_file("DST_MEASUREMENTS.parquet")).to_pydict()
    per_isolate: dict[str, list[str]] = collections.defaultdict(list)
    phen: collections.Counter = collections.Counter()
    qual: collections.Counter = collections.Counter()
    seen_any: set[str] = set()
    for i, drug in enumerate(dst["DRUG"]):
        if drug != DRUG:
            continue
        audit.rif_rows += 1
        p, q, uid = dst["PHENOTYPE"][i], dst["QUALITY"][i], dst["UNIQUEID"][i]
        phen[p] += 1
        qual[q] += 1
        seen_any.add(uid)
        if p in USABLE_PHENOTYPES and q in USABLE_QUALITIES:
            per_isolate[uid].append(p)
    audit.phenotype_counts = {str(k): v for k, v in phen.items()}
    audit.quality_counts = {str(k): v for k, v in qual.items()}
    audit.isolates_any_rif = len(seen_any)
    audit.isolates_usable_measurement = len(per_isolate)

    # rule: all usable repeat measurements for an isolate must agree
    concordant = {}
    for uid, calls in per_isolate.items():
        if len(set(calls)) == 1:
            concordant[uid] = calls[0]
        else:
            audit.dropped_discordant += 1

    non_site: collections.Counter = collections.Counter()
    rows: list[Isolate] = []
    for uid, p in concordant.items():
        if uid not in have_genome:
            audit.dropped_no_genome += 1
            continue
        parsed = parse_uniqueid(uid)
        if parsed is None:
            audit.dropped_unparsed_id += 1
            continue
        site, subject, lab, iso = parsed
        if site in NON_SITE_LABELS:
            non_site[site] += 1
            continue
        rows.append(
            Isolate(
                uniqueid=uid, site=site, subject=subject, lab=lab, iso=iso,
                phenotype=p,
                lineage=lineage.get(uid) or "Unknown",
                sublineage=sublineage.get(uid) or "Unknown",
                country=sites.get(site, {}).get("COUNTRY", "Unknown"),
                tb_coverage=coverage.get(uid),
                tb_depth=depth.get(uid),
            )
        )
    audit.dropped_non_site_label = {str(k): v for k, v in non_site.items()}

    # rule: one isolate per (site, subject); lowest iso number, uid as tiebreak
    best: dict[tuple[str, str], Isolate] = {}
    for r in sorted(rows, key=lambda r: (r.site, r.subject, r.iso, r.uniqueid)):
        best.setdefault((r.site, r.subject), r)
    audit.dropped_subject_duplicate = len(rows) - len(best)
    deduped = sorted(best.values(), key=lambda r: r.uniqueid)

    # rule: site size floor, applied AFTER dedup, phenotype-blind
    counts = collections.Counter(r.site for r in deduped)
    eligible_sites = {s for s, n in counts.items() if n >= SITE_SIZE_FLOOR}
    cohort = [r for r in deduped if r.site in eligible_sites]
    audit.dropped_small_site = len(deduped) - len(cohort)
    return cohort, audit


def country_groups(cohort: list[Isolate]) -> dict[str, list[str]]:
    g: dict[str, set[str]] = collections.defaultdict(set)
    for r in cohort:
        g[r.country].add(r.site)
    return {c: sorted(v) for c, v in sorted(g.items())}


def partition(cohort: list[Isolate]) -> dict[str, list[str]]:
    """Step 9A partition: seeded, country-grouped, phenotype-blind.

    Country groups are shuffled with a fixed seed and taken in that order
    until the test side reaches >=25% of isolates. Resistance prevalence is
    never consulted.
    """
    groups = country_groups(cohort)
    per_country = collections.Counter(r.country for r in cohort)
    order = sorted(groups)
    random.Random(PARTITION_SEED).shuffle(order)
    total = len(cohort)
    test: list[str] = []
    acc = 0
    for c in order:
        if acc >= TEST_TARGET_FRACTION * total:
            break
        test.append(c)
        acc += per_country[c]
    test_set = set(test)
    return {
        "test": sorted(test_set),
        "development": sorted(c for c in groups if c not in test_set),
    }


def assign_partition(cohort: list[Isolate]) -> dict[str, str]:
    part = partition(cohort)
    test = set(part["test"])
    return {r.uniqueid: ("test" if r.country in test else "development") for r in cohort}
