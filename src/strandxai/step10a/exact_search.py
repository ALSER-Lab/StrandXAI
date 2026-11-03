"""Exact all-pairs clonality search, with no blocking assumption.

Step 10A first tried blocking by sublineage. The validation built to test that
assumption refuted it: 30.05% of cohort isolates carry a *parent-level*
sublineage label (``lineage2.2`` alongside ``lineage2.2.7``), so two
near-identical genomes routinely land in different blocks. On a 3,000-isolate
subsample, cross-block pairs within 5 SNPs (649) outnumbered within-block
pairs (172), and the minimum cross-block distance was 0. Blocking by
sublineage therefore *under-counted* clonality, which is the one direction a
leakage audit must never err in.

Rather than replace one blocking heuristic with another, this module drops
blocking and computes every pair exactly. The dense matrix is never
materialised -- 415,397,076 pairs are streamed and only close ones are kept --
so the memory objection to all-pairs does not apply. What makes it affordable
is an early exit that is a provable bound, not a heuristic:

    d(a,b) >= |A xor B| - |skip_a| - |skip_b|

where A, B are the packed variant sets and ``skip`` is the set of positions
that are uncallable or heteroresistant for that isolate. Masking can only
remove differences, and a multi-allelic position can only collapse two
symmetric-difference entries into one, so the right-hand side can never
exceed the true distance. If it already exceeds the threshold, the pair is
discarded after a single set operation.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass

from .clonality import IsolateCalls


#: Single source of truth for how the early exit is described in outputs, so a
#: stale description cannot outlive a corrected implementation.
EARLY_EXIT_BOUND_DESCRIPTION = (
    "d(a,b) >= |pos(A) xor pos(B)| - |skip_a| - |skip_b|, defined over POSITIONS. "
    "Every position in the symmetric difference carries a variant in exactly one "
    "isolate, so the isolates differ there; masking removes at most "
    "|skip_a|+|skip_b|; multi-allelic shared positions only add further differences. "
    "The superseded run used the symmetric difference of (position, allele) CODES, "
    "which is invalid: a multi-allelic position contributes two code entries but one "
    "difference, so the expression could exceed the true distance and discard a "
    "genuinely close pair."
)


def pack(pos: int, alt: int) -> int:
    """(position << 2) | alt_code, so a position's identity survives packing."""
    return (pos << 2) | alt


@dataclass
class Packed:
    """Per-isolate sets, built once and reused across every pair.

    ``positions`` is carried alongside ``codes`` because the pruning bound is
    defined on positions, not on (position, allele) codes -- see :func:`search`.
    """
    codes: frozenset
    positions: frozenset
    skip: frozenset
    n_skip: int


def prepare(calls: dict[str, IsolateCalls], uids: list[str]) -> list[Packed]:
    out = []
    for uid in uids:
        rec = calls[uid]
        skip = frozenset(rec.null_positions | rec.minor_positions)
        out.append(Packed(frozenset(pack(p, a) for p, a in rec.snps.items()),
                          frozenset(rec.snps), skip, len(skip)))
    return out


def lower_bound(a: Packed, b: Packed) -> int:
    """A provably valid lower bound on the SNP distance.

        d(a,b) >= |pos(A) xor pos(B)| - |skip_a| - |skip_b|

    *Proof.* Every position in ``pos(A) xor pos(B)`` carries a variant in
    exactly one isolate and the reference allele in the other, so the two
    isolates differ there by construction. Masking can remove at most
    ``|skip_a| + |skip_b|`` of those positions from the comparison. Positions
    present in both isolates with *different* alternate alleles only ever add
    further differences, so they cannot invalidate the inequality.

    The earlier form of this bound used the symmetric difference of the
    (position, allele) codes rather than of the positions. That version is
    **not** valid: a multi-allelic position contributes two code entries but
    only one difference, so the expression could exceed the true distance and
    prune a genuinely close pair. It did: a constructed pair at true distance
    20 with one multi-allelic position scored 21 and was discarded.
    """
    return len(a.positions ^ b.positions) - a.n_skip - b.n_skip


def _distance_from_sym(sym, a_skip: frozenset, b_skip: frozenset) -> int:
    """Exact distance given the symmetric difference of two code sets."""
    seen = set()
    for code in sym:
        p = code >> 2
        if p in a_skip or p in b_skip:
            continue
        seen.add(p)          # multi-allelic position counts once, not twice
    return len(seen)


def exact_distance(a: Packed, b: Packed) -> int:
    return _distance_from_sym(a.codes ^ b.codes, a.skip, b.skip)


def comparable_positions(a: Packed, b: Packed) -> int:
    """Union-of-variant positions that were actually evaluable for the pair."""
    union = {c >> 2 for c in (a.codes | b.codes)}
    return sum(1 for p in union if p not in a.skip and p not in b.skip)


def search(calls_or_packed, uids: list[str], *, threshold: int,
           rows=None, progress=None):
    """Every pair with exact distance <= threshold. No blocking assumption.

    The dense matrix is never built: 415,397,076 pairs are streamed and only
    close ones are kept, so the memory objection to all-pairs does not apply.
    What makes it affordable is the early exit in :func:`lower_bound`, which
    is a proved inequality over *positions*. A pair failing it cannot be
    within the threshold, so nothing close is discarded -- unlike both the
    sublineage blocking this replaces and the earlier code-based form of this
    bound, each of which demonstrably did discard close pairs.
    """
    packed = (calls_or_packed if isinstance(calls_or_packed, list)
              else prepare(calls_or_packed, uids))
    n = len(uids)
    rows = range(n - 1) if rows is None else rows
    hits: list[tuple[int, int, int]] = []
    examined = early = 0
    for i in rows:
        if i >= n - 1:
            continue
        ai = packed[i]
        ac, apos, askip, an = ai.codes, ai.positions, ai.skip, ai.n_skip
        budget = threshold + an
        for j in range(i + 1, n):
            bj = packed[j]
            examined += 1
            # bound on POSITIONS, not codes: a multi-allelic position must not
            # be allowed to inflate the estimate above the true distance
            if len(apos ^ bj.positions) - bj.n_skip > budget:
                early += 1
                continue
            d = _distance_from_sym(ac ^ bj.codes, askip, bj.skip)
            if d <= threshold:
                hits.append((i, j, d))
        if progress is not None:
            progress(i, examined, len(hits))
    return hits, {"pairs_examined": examined, "early_exit": early,
                  "pairs_fully_evaluated": examined - early}


def cluster_single_linkage(n: int, pairs, threshold: int) -> list[int]:
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j, d in pairs:
        if d <= threshold:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[rj] = ri
    remap: dict[int, int] = {}
    out = []
    for k in range(n):
        r = find(k)
        if r not in remap:
            remap[r] = len(remap)
        out.append(remap[r])
    return out
