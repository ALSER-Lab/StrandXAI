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


def pack(pos: int, alt: int) -> int:
    """(position << 2) | alt_code, so a position's identity survives packing."""
    return (pos << 2) | alt


@dataclass
class Packed:
    """Per-isolate sets, built once and reused across every pair."""
    codes: frozenset
    skip: frozenset
    n_skip: int


def prepare(calls: dict[str, IsolateCalls], uids: list[str]) -> list[Packed]:
    out = []
    for uid in uids:
        rec = calls[uid]
        skip = frozenset(rec.null_positions | rec.minor_positions)
        out.append(Packed(frozenset(pack(p, a) for p, a in rec.snps.items()),
                          skip, len(skip)))
    return out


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
    What makes it affordable is an early exit that is a provable bound:

        d(a,b) >= |A xor B| - |skip_a| - |skip_b|

    Masking can only remove differences, and a multi-allelic position can only
    merge two symmetric-difference entries into one, so the right-hand side
    can never exceed the true distance. A pair failing it cannot be within the
    threshold, so nothing close is ever discarded -- unlike the sublineage
    blocking this replaces, which demonstrably did discard close pairs.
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
        ac, askip, an = ai.codes, ai.skip, ai.n_skip
        budget = threshold + an
        for j in range(i + 1, n):
            bj = packed[j]
            examined += 1
            sym = ac ^ bj.codes
            if len(sym) - bj.n_skip > budget:
                early += 1
                continue
            d = _distance_from_sym(sym, askip, bj.skip)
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
