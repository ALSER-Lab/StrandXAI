"""Provably complete candidate generation and exact d1/d2 extraction."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .mapping import (
    CandidateOverflow,
    SeedIndex,
    best_two_loci,
    fitting_distance_matrix,
    revcomp,
)

__all__ = ["SearchResult", "search_read"]


@dataclass
class SearchResult:
    """Outcome of an exhaustive search for one read.

    ``d2_censored`` is True when no second distinct locus was found within the
    search radius D. In that case ``d2`` holds D + 1 as a LOWER BOUND, not an
    exact value, and every downstream use must treat it as such.
    """

    d1: int
    locus1: int
    strand1: int
    d2: int
    locus2: int | None
    d2_censored: bool
    n_candidates: int
    d1_censored: bool = False
    all_dists: np.ndarray = field(default=None, repr=False)
    all_loci: np.ndarray = field(default=None, repr=False)


def _candidate_starts(read: np.ndarray, index: SeedIndex, max_dist: int,
                      ref_len: int, cap: int) -> np.ndarray:
    """Pigeonhole-complete candidate window starts for distance <= max_dist."""
    q = index.q
    L = len(read)
    starts = []
    total = 0
    for s in range(max_dist + 1):
        off = s * q
        if off + q > L:
            break
        hits = index.lookup(read[off:off + q])
        if len(hits):
            total += len(hits)
            if total > cap:
                raise CandidateOverflow(
                    f"read generated more than {cap} seed hits; truncating would "
                    f"break the completeness guarantee")
            starts.append(hits.astype(np.int64) - off)
    if not starts:
        return np.empty(0, np.int64)
    st = np.unique(np.concatenate(starts))
    st = st[(st > -max_dist - 1) & (st < ref_len)]
    return st


def _windows(ref: np.ndarray, starts: np.ndarray, L: int, max_dist: int) -> np.ndarray:
    """Extract padded reference windows; out-of-range padded with 255 (never matches)."""
    W = L + 2 * max_dist
    lo = starts - max_dist
    cols = lo[:, None] + np.arange(W)[None, :]
    ok = (cols >= 0) & (cols < len(ref))
    out = np.full(cols.shape, 255, np.uint8)
    out[ok] = ref[cols[ok]]
    return out


def search_read(read: np.ndarray, ref: np.ndarray, index: SeedIndex,
                max_dist: int, min_separation: int = 75,
                cap: int = 200_000) -> SearchResult:
    """Exhaustively find the best and second-best DISTINCT loci for a read.

    Complete for edit distance <= ``max_dist`` by the pigeonhole lemma. Searches
    both strands by querying the read and its reverse complement against a
    forward-strand index.
    """
    L = len(read)
    dists_all, loci_all, strands_all = [], [], []
    for strand, r in ((0, read), (1, revcomp(read))):
        starts = _candidate_starts(r, index, max_dist, len(ref), cap)
        if len(starts) == 0:
            continue
        win = _windows(ref, starts, L, max_dist)
        dm = fitting_distance_matrix(r, win)
        best = dm.min(axis=1)
        ends = dm.argmin(axis=1)
        keep = best <= max_dist
        if not np.any(keep):
            continue
        dists_all.append(best[keep])
        loci_all.append(starts[keep] - max_dist + ends[keep])
        strands_all.append(np.full(int(keep.sum()), strand, np.int8))

    if not dists_all:
        return SearchResult(d1=max_dist + 1, locus1=-1, strand1=-1,
                            d2=max_dist + 1, locus2=None, d2_censored=True,
                            n_candidates=0, d1_censored=True)

    dists = np.concatenate(dists_all)
    loci = np.concatenate(loci_all)
    strands = np.concatenate(strands_all)
    zeros = np.zeros(len(loci), np.int64)
    d1, loc1, d2, loc2 = best_two_loci(dists, loci, zeros, min_separation)
    s1 = int(strands[np.argmin(np.where(loci == loc1, dists, 1 << 30))])
    if d2 is None:
        return SearchResult(d1=d1, locus1=loc1, strand1=s1, d2=max_dist + 1,
                            locus2=None, d2_censored=True,
                            n_candidates=len(dists), all_dists=dists, all_loci=loci)
    return SearchResult(d1=d1, locus1=loc1, strand1=s1, d2=d2, locus2=loc2,
                        d2_censored=False, n_candidates=len(dists),
                        all_dists=dists, all_loci=loci)
