"""Task 2 — genomic relatedness from high-quality callable core-genome SNPs.

Design decisions, all prespecified before any distance was computed:

*Callable core.* ``VARIANTS.parquet`` emits one row per isolate for every
position that is non-reference **or** uncallable. A position with no row is
therefore a position that was called and matched the reference; that is the
justification for treating absence as a reference call, and it is checked at
run time by :func:`audit_call_states` (every row falls into exactly one of
null / minor / indel / clean, so there is no unaccounted fourth state).

*Missing calls are not reference calls.* Rows with ``IS_NULL`` carry the
``pos ref>x`` form and mean the base could not be called. Such positions are
removed from the comparison **for that isolate**, so a pair is only ever
compared over positions callable in both.

*Heteroresistance.* Rows with ``IS_MINOR`` carry ``pos ref>z`` and a separate
``MINOR_VARIANT``. The isolate is neither confidently reference nor
confidently alternate there, so these positions are also excluded from the
distance and reported separately rather than silently resolved.

*Repetitive regions.* PE/PPE/PE_PGRS genes and the other repeat families are
excluded by default: short-read alignment in them is unreliable and inflates
apparent SNP differences. This is the standard core-genome convention and is
exposed as a sensitivity switch rather than hard-coded.

*Indels* are excluded from the SNP distance (they are not SNPs) and counted.

*Scalability.* A dense 28,824 x 28,824 matrix is 415M pairs and is not needed:
we only care about near-identical pairs. Candidate pairs come from MinHash LSH
banding over each isolate's variant set, and exact distances are then computed
for candidates only. Recall of the blocking is measured against exact
all-pairs distances on a random subsample (:func:`validate_blocking`).
"""

from __future__ import annotations

import collections
import hashlib
import re
from dataclasses import dataclass, field

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .paths import r3_file

# --- prespecified parameters -------------------------------------------

MIN_COVERAGE = 10
#: primary clustering threshold, with the two sensitivity thresholds
SNP_THRESHOLDS = (5, 12, 20)
PRIMARY_THRESHOLD = 12
#: gene-name prefixes excluded from the callable core genome
REPEAT_PREFIXES = ("PE", "PPE")
MINHASH_PERMUTATIONS = 128
LSH_BANDS = 32
LSH_ROWS = 4  # BANDS * ROWS must equal PERMUTATIONS
MINHASH_SEED = 20260901
BLOCKING_VALIDATION_SIZE = 3000

CLEAN_SNP_RE = re.compile(r"^(\d+)([acgt])>([acgt])$")
ALT_CODE = {"a": 0, "c": 1, "g": 2, "t": 3}


@dataclass
class CallAudit:
    rows_total: int = 0
    rows_null: int = 0
    rows_minor: int = 0
    rows_indel: int = 0
    rows_clean_snp: int = 0
    rows_low_coverage: int = 0
    rows_repeat_region: int = 0
    rows_unclassified: int = 0
    isolates_seen: int = 0

    def as_dict(self) -> dict:
        return {
            "variant_rows_scanned": self.rows_total,
            "rows_null_uncallable": self.rows_null,
            "rows_minor_heteroresistant": self.rows_minor,
            "rows_indel": self.rows_indel,
            "rows_clean_homozygous_snp": self.rows_clean_snp,
            "rows_dropped_low_coverage": self.rows_low_coverage,
            "rows_dropped_repeat_region": self.rows_repeat_region,
            "rows_unclassified": self.rows_unclassified,
            "isolates_with_variant_rows": self.isolates_seen,
        }


@dataclass
class IsolateCalls:
    """Per-isolate genotype summary over the callable core genome.

    ``indels`` keeps the actual indel records (position -> variant string)
    rather than only a count: an earlier version retained ``n_indel`` alone,
    which made it impossible to check whether any indel falls inside rpoB and
    left the claim that indels are "carried as separate variant features"
    unsupported by the data structure.
    """

    snps: dict[int, int] = field(default_factory=dict)   # position -> alt code
    null_positions: set[int] = field(default_factory=set)
    minor_positions: set[int] = field(default_factory=set)
    indels: dict[int, str] = field(default_factory=dict)  # position -> VARIANT

    @property
    def n_indel(self) -> int:
        return len(self.indels)


def _is_repeat(gene) -> bool:
    if gene is None:
        return False
    g = str(gene)
    return g.startswith(REPEAT_PREFIXES)


def load_calls(
    wanted: set[str],
    *,
    min_coverage: int = MIN_COVERAGE,
    exclude_repeats: bool = True,
    columns: tuple[str, ...] = (
        "UNIQUEID", "VARIANT", "NUCLEOTIDE_INDEX", "IS_NULL", "IS_MINOR",
        "INDEL_LENGTH", "COVERAGE", "GENE",
    ),
    batch_size: int = 2_000_000,
    progress=None,
) -> tuple[dict[str, IsolateCalls], CallAudit]:
    """Stream VARIANTS.parquet and build per-isolate call sets.

    Streaming keeps peak memory bounded: the file holds 83.6M rows and is
    never materialised in full.
    """
    audit = CallAudit()
    out: dict[str, IsolateCalls] = {}
    pf = pq.ParquetFile(r3_file("VARIANTS.parquet"))
    keep = pa.array(sorted(wanted), type=pa.string())
    for bi, batch in enumerate(pf.iter_batches(batch_size=batch_size, columns=list(columns))):
        # drop non-cohort rows at the Arrow level: converting 83.6M rows to
        # Python objects only to discard most of them dominates the runtime
        batch = batch.filter(pc.is_in(batch.column("UNIQUEID"), value_set=keep))
        if batch.num_rows == 0:
            if progress is not None:
                progress(bi, audit.rows_total)
            continue
        d = batch.to_pydict()
        uids = d["UNIQUEID"]
        for i in range(len(uids)):
            uid = uids[i]
            audit.rows_total += 1
            rec = out.get(uid)
            if rec is None:
                rec = out[uid] = IsolateCalls()
            pos = d["NUCLEOTIDE_INDEX"][i]
            if d["IS_NULL"][i]:
                audit.rows_null += 1
                if pos is not None:
                    rec.null_positions.add(int(pos))
                continue
            if d["IS_MINOR"][i]:
                audit.rows_minor += 1
                if pos is not None:
                    rec.minor_positions.add(int(pos))
                continue
            if d["INDEL_LENGTH"][i] != 0:
                audit.rows_indel += 1
                if pos is not None:
                    rec.indels[int(pos)] = str(d["VARIANT"][i])
                continue
            m = CLEAN_SNP_RE.match(str(d["VARIANT"][i]))
            if m is None:
                audit.rows_unclassified += 1
                continue
            audit.rows_clean_snp += 1
            cov = d["COVERAGE"][i]
            if cov is not None and cov < min_coverage:
                audit.rows_low_coverage += 1
                # too shallow to trust either way -> uncallable, not reference
                rec.null_positions.add(int(pos))
                continue
            if exclude_repeats and _is_repeat(d["GENE"][i]):
                audit.rows_repeat_region += 1
                continue
            rec.snps[int(pos)] = ALT_CODE[m.group(3)]
        if progress is not None:
            progress(bi, audit.rows_total)
    audit.isolates_seen = len(out)
    return out, audit


# --- exact distance -----------------------------------------------------

def snp_distance(a: IsolateCalls, b: IsolateCalls) -> int:
    """Core-genome SNP difference over positions callable in BOTH isolates.

    A position is skipped when either isolate is null, low-coverage or
    heteroresistant there, so missing data never masquerades as a reference
    allele and never inflates the distance.
    """
    skip_a = a.null_positions | a.minor_positions
    skip_b = b.null_positions | b.minor_positions
    diff = 0
    for pos, alt in a.snps.items():
        if pos in skip_b or pos in skip_a:
            continue
        if b.snps.get(pos, -1) != alt:
            diff += 1
    for pos, alt in b.snps.items():
        if pos in skip_a or pos in skip_b:
            continue
        if pos not in a.snps:
            diff += 1
    return diff


def comparable_positions(a: IsolateCalls, b: IsolateCalls) -> int:
    """How many of the union-of-variant positions were actually comparable."""
    skip = a.null_positions | a.minor_positions | b.null_positions | b.minor_positions
    union = set(a.snps) | set(b.snps)
    return len(union - skip)


# --- MinHash LSH blocking ----------------------------------------------

def _variant_ids(calls: dict[str, IsolateCalls]) -> tuple[list[str], list[np.ndarray]]:
    vocab: dict[tuple[int, int], int] = {}
    uids = sorted(calls)
    sets = []
    for uid in uids:
        rec = calls[uid]
        ids = np.fromiter(
            (vocab.setdefault((p, a), len(vocab)) for p, a in sorted(rec.snps.items())),
            dtype=np.int64,
            count=len(rec.snps),
        )
        sets.append(ids)
    return uids, sets


def minhash_signatures(sets: list[np.ndarray], *, permutations: int = MINHASH_PERMUTATIONS,
                       seed: int = MINHASH_SEED) -> np.ndarray:
    """Deterministic MinHash signatures (universal hashing over a prime)."""
    rng = np.random.default_rng(seed)
    prime = (1 << 61) - 1
    a = rng.integers(1, prime, size=permutations, dtype=np.int64)
    b = rng.integers(0, prime, size=permutations, dtype=np.int64)
    sig = np.full((len(sets), permutations), np.iinfo(np.int64).max, dtype=np.int64)
    for i, ids in enumerate(sets):
        if ids.size == 0:
            continue
        # (a*x + b) mod prime, vectorised over permutations x members
        h = (np.multiply.outer(a, ids) + b[:, None]) % prime
        sig[i] = h.min(axis=1)
    return sig


def lsh_candidates(uids: list[str], sig: np.ndarray, *, bands: int = LSH_BANDS,
                   rows: int = LSH_ROWS) -> set[tuple[int, int]]:
    assert bands * rows == sig.shape[1], "bands*rows must equal permutations"
    cands: set[tuple[int, int]] = set()
    for band in range(bands):
        block = sig[:, band * rows:(band + 1) * rows]
        buckets: dict[bytes, list[int]] = collections.defaultdict(list)
        for i in range(block.shape[0]):
            buckets[block[i].tobytes()].append(i)
        for members in buckets.values():
            if len(members) < 2 or len(members) > 5000:
                continue
            for x in range(len(members)):
                for y in range(x + 1, len(members)):
                    cands.add((members[x], members[y]))
    return cands


def validate_blocking(calls: dict[str, IsolateCalls], *, size: int = BLOCKING_VALIDATION_SIZE,
                      seed: int = MINHASH_SEED, thresholds=SNP_THRESHOLDS) -> dict:
    """Exact all-pairs distances on a random subsample vs the LSH candidates.

    Reports recall of the blocking at each threshold. A blocking scheme that
    misses true near-identical pairs would understate leakage, so this is
    reported rather than assumed.
    """
    rng = np.random.default_rng(seed)
    uids_all = sorted(calls)
    take = min(size, len(uids_all))
    idx = rng.choice(len(uids_all), size=take, replace=False)
    sub = {uids_all[i]: calls[uids_all[i]] for i in idx}
    uids, sets = _variant_ids(sub)
    sig = minhash_signatures(sets)
    cand = lsh_candidates(uids, sig)
    exact_pairs = {t: set() for t in thresholds}
    for i in range(len(uids)):
        for j in range(i + 1, len(uids)):
            d = snp_distance(sub[uids[i]], sub[uids[j]])
            for t in thresholds:
                if d <= t:
                    exact_pairs[t].add((i, j))
    found = {t: sum(1 for p in exact_pairs[t] if p in cand) for t in thresholds}
    return {
        "subsample_size": take,
        "exact_pairs_evaluated": take * (take - 1) // 2,
        "candidate_pairs_from_lsh": len(cand),
        "true_pairs_by_threshold": {str(t): len(exact_pairs[t]) for t in thresholds},
        "recalled_by_threshold": {str(t): found[t] for t in thresholds},
        "recall_by_threshold": {
            str(t): (found[t] / len(exact_pairs[t]) if exact_pairs[t] else None)
            for t in thresholds
        },
    }


# --- clustering ---------------------------------------------------------

class _DSU:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, x: int, y: int) -> None:
        rx, ry = self.find(x), self.find(y)
        if rx != ry:
            self.p[ry] = rx


def cluster(uids: list[str], pairs: list[tuple[int, int, int]], threshold: int) -> dict[str, int]:
    """Single-linkage clusters from exact pairwise distances <= threshold."""
    dsu = _DSU(len(uids))
    for i, j, d in pairs:
        if d <= threshold:
            dsu.union(i, j)
    root_to_id: dict[int, int] = {}
    out: dict[str, int] = {}
    for k, uid in enumerate(uids):
        r = dsu.find(k)
        if r not in root_to_id:
            root_to_id[r] = len(root_to_id)
        out[uid] = root_to_id[r]
    return out


def digest(obj) -> str:
    return hashlib.sha256(repr(obj).encode()).hexdigest()[:16]


# --- blocked exact search ----------------------------------------------
#
# Isolates in different sublineages differ by far more than any clonal
# threshold, so distances are computed inside sublineage blocks. That is an
# assumption, not a fact, so :func:`validate_blocking_sublineage` tests it
# directly by computing exact cross-block distances on a random subsample.
#
# Inside a block the screen is bitwise. Each isolate becomes two bit vectors
# over the block's (position, alt) feature index: its variant calls, and a
# mask that is zero wherever the isolate is uncallable or heteroresistant.
# popcount((A ^ B) & mask_A & mask_B) is then the symmetric difference over
# mutually callable features. That equals the exact SNP distance except at
# multi-allelic positions, where it counts 2 instead of 1, so it is an upper
# bound and never hides a close pair. Exact distances are recomputed for every
# screened candidate.

SCREEN_SLACK = 50


def _pack_block(calls: dict[str, IsolateCalls], uids: list[str]):
    feats: dict[tuple[int, int], int] = {}
    for uid in uids:
        for item in calls[uid].snps.items():
            if item not in feats:
                feats[item] = len(feats)
    n, v = len(uids), len(feats)
    words = (v + 63) // 64 if v else 1
    A = np.zeros((n, words), dtype=np.uint64)
    M = np.full((n, words), np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    # positions that are uncallable for an isolate blank out every feature at
    # that position, so a missing call can never read as a reference allele
    by_pos: dict[int, list[int]] = collections.defaultdict(list)
    for (p, a), fi in feats.items():
        by_pos[p].append(fi)
    for i, uid in enumerate(uids):
        rec = calls[uid]
        for item in rec.snps.items():
            fi = feats[item]
            A[i, fi >> 6] |= np.uint64(1) << np.uint64(fi & 63)
        for p in (rec.null_positions | rec.minor_positions):
            for fi in by_pos.get(p, ()):
                M[i, fi >> 6] &= ~(np.uint64(1) << np.uint64(fi & 63))
    return A, M, v


def block_candidates(calls: dict[str, IsolateCalls], uids: list[str], *,
                     screen_at: int) -> list[tuple[int, int, int]]:
    """Screened candidate pairs inside one block, as (i, j, upper_bound)."""
    if len(uids) < 2:
        return []
    A, M, _ = _pack_block(calls, uids)
    out: list[tuple[int, int, int]] = []
    for i in range(len(uids) - 1):
        xor = np.bitwise_xor(A[i + 1:], A[i])
        xor &= M[i + 1:]
        xor &= M[i]
        d = np.bitwise_count(xor).sum(axis=1)
        hit = np.nonzero(d <= screen_at)[0]
        for h in hit:
            out.append((i, int(h) + i + 1, int(d[h])))
    return out


def blocked_pairs(calls: dict[str, IsolateCalls], blocks: dict[str, list[str]], *,
                  thresholds=SNP_THRESHOLDS, slack: int = SCREEN_SLACK,
                  progress=None) -> tuple[list[tuple[str, str, int]], dict]:
    """Exact pairs within max(thresholds), searched block by block."""
    screen_at = max(thresholds) + slack
    pairs: list[tuple[str, str, int]] = []
    stats = {"blocks": 0, "pairs_screened": 0, "candidates": 0,
             "screen_upper_equals_exact": 0, "screen_upper_above_exact": 0}
    for bi, (name, uids) in enumerate(sorted(blocks.items())):
        stats["blocks"] += 1
        stats["pairs_screened"] += len(uids) * (len(uids) - 1) // 2
        for i, j, upper in block_candidates(calls, uids, screen_at=screen_at):
            stats["candidates"] += 1
            exact = snp_distance(calls[uids[i]], calls[uids[j]])
            if exact == upper:
                stats["screen_upper_equals_exact"] += 1
            else:
                stats["screen_upper_above_exact"] += 1
            if exact <= max(thresholds):
                pairs.append((uids[i], uids[j], exact))
        if progress is not None:
            progress(bi, name, len(uids))
    return pairs, stats


def validate_blocking_sublineage(calls: dict[str, IsolateCalls], sublineage: dict[str, str], *,
                                 size: int = BLOCKING_VALIDATION_SIZE, seed: int = MINHASH_SEED,
                                 thresholds=SNP_THRESHOLDS) -> dict:
    """Test the sublineage-blocking assumption by exact cross-block search.

    Draws a random subsample, computes every pairwise distance in it, and
    reports whether any pair below a clonal threshold lies in *different*
    sublineages -- which is what blocking would have missed.
    """
    rng = np.random.default_rng(seed)
    uids_all = sorted(calls)
    take = min(size, len(uids_all))
    idx = rng.choice(len(uids_all), size=take, replace=False)
    sub = [uids_all[i] for i in idx]
    missed = {t: 0 for t in thresholds}
    found = {t: 0 for t in thresholds}
    min_cross = None
    for i in range(len(sub)):
        a = calls[sub[i]]
        for j in range(i + 1, len(sub)):
            d = snp_distance(a, calls[sub[j]])
            same = sublineage.get(sub[i]) == sublineage.get(sub[j])
            if not same and (min_cross is None or d < min_cross):
                min_cross = d
            for t in thresholds:
                if d <= t:
                    if same:
                        found[t] += 1
                    else:
                        missed[t] += 1
    return {
        "subsample_size": take,
        "pairs_evaluated": take * (take - 1) // 2,
        "within_sublineage_pairs_below_threshold": {str(t): found[t] for t in thresholds},
        "cross_sublineage_pairs_below_threshold": {str(t): missed[t] for t in thresholds},
        "min_cross_sublineage_distance_observed": min_cross,
        "blocking_assumption_holds": all(missed[t] == 0 for t in thresholds),
    }
