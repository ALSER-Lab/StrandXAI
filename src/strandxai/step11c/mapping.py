"""Exact, provably complete read-to-reference search for the Step 11c feasibility study.

Two guarantees matter here and they are kept strictly separate everywhere:

  DETERMINISTIC  -- a worst-case statement over an adversarial edit budget.
                    Example: d2 - d1 > 2k implies the best locus cannot change
                    under ANY <= k edits. Sound, never probabilistic.

  PROBABILISTIC  -- a statement over the sequencing-error distribution implied by
                    Phred scores. It bounds a RISK, never guarantees robustness
                    against every possible edit. Phred-aware quantities in this
                    module are named `risk_*` and must never be called certificates.

Search completeness is by the pigeonhole lemma: if the edit distance between a
read and a reference substring is <= D, then splitting the read into D+1 disjoint
segments, at least one segment occurs exactly, because D edits can touch at most D
of the D+1 segments. Candidate generation therefore misses nothing at distance <= D.
Distances above D are reported as censored (> D), never as exact values.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "BASES",
    "CandidateOverflow",
    "SeedIndex",
    "best_two_loci",
    "dedupe_loci",
    "encode",
    "fitting_distance_batch",
    "fitting_distance_matrix",
    "pigeonhole_seed_length",
    "revcomp",
    "poisson_binomial_tail",
    "unique_winner",
]

BASES = "ACGT"
_CODE = np.full(256, 255, np.uint8)
for _i, _b in enumerate(BASES):
    _CODE[ord(_b)] = _i
    _CODE[ord(_b.lower())] = _i


class CandidateOverflow(RuntimeError):
    """Raised when a read generates more candidates than the configured cap.

    Truncating would silently break the completeness guarantee, so we refuse
    rather than return an unsound result.
    """


def encode(seq: str) -> np.ndarray:
    """Map a DNA string to uint8 codes 0..3; anything else becomes 255."""
    return _CODE[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]


def revcomp(codes: np.ndarray) -> np.ndarray:
    """Reverse complement of encoded bases; 255 (non-ACGT) is preserved."""
    out = codes[::-1].copy()
    known = out < 4
    out[known] = 3 - out[known]
    return out


def pigeonhole_seed_length(read_len: int, max_dist: int) -> int:
    """Longest seed length q such that D+1 disjoint seeds of length q fit in the read."""
    return read_len // (max_dist + 1)


class SeedIndex:
    """Exact-match index over fixed-length q-mers of the forward reference strand.

    Only the forward strand is indexed; the reverse complement of each read is
    queried separately, which is equivalent and halves memory.
    """

    def __init__(self, ref_codes: np.ndarray, q: int):
        if q < 1 or q > 15:
            raise ValueError("q must be in 1..15 (codes must fit a uint32)")
        self.q = int(q)
        self.ref = ref_codes
        n = len(ref_codes) - q + 1
        if n <= 0:
            raise ValueError("reference shorter than the seed length")
        codes = np.zeros(n, np.uint32)
        valid = np.ones(n, bool)
        for off in range(q):
            c = ref_codes[off:off + n]
            codes = (codes << np.uint32(2)) | c.astype(np.uint32)
            valid &= c < 4
        self._pos = np.nonzero(valid)[0].astype(np.uint32)
        self._codes = codes[valid]
        order = np.argsort(self._codes, kind="stable")
        self._codes = self._codes[order]
        self._pos = self._pos[order]

    def lookup(self, kmer_codes: np.ndarray) -> np.ndarray:
        """Positions in the reference where this exact q-mer starts."""
        if np.any(kmer_codes >= 4):
            return np.empty(0, np.uint32)
        code = np.uint32(0)
        for c in kmer_codes:
            code = (code << np.uint32(2)) | np.uint32(c)
        lo = np.searchsorted(self._codes, code, "left")
        hi = np.searchsorted(self._codes, code, "right")
        return self._pos[lo:hi]


def fitting_distance_matrix(read: np.ndarray, windows: np.ndarray) -> np.ndarray:
    """Exact edit distance between `read` (in full) and the best substring of each window.

    `windows` has shape (n_windows, W). Returns shape (n_windows, W+1): entry [c, j]
    is the edit distance between the whole read and the best substring of window c
    ending at offset j. Free start and free end in the window, read consumed entirely.

    The left dependency D[i][j-1]+1 is resolved exactly, not approximately, via
    D[j] = j + running_min(t[j] - j), which unrolls min(t[j], D[j-1]+1).
    """
    read = np.asarray(read)
    windows = np.asarray(windows)
    n, W = windows.shape
    L = len(read)
    idx = np.arange(W + 1, dtype=np.int32)[None, :]
    prev = np.zeros((n, W + 1), np.int32)          # i = 0: empty read, free start
    t = np.empty((n, W + 1), np.int32)
    for i in range(1, L + 1):
        ch = read[i - 1]
        cost = (windows != ch).astype(np.int32)     # non-ACGT (255) never matches
        np.minimum(prev[:, :-1] + cost, prev[:, 1:] + 1, out=t[:, 1:])
        t[:, 0] = i
        prev = idx + np.minimum.accumulate(t - idx, axis=1)
    return prev


def fitting_distance_batch(reads: np.ndarray, windows: np.ndarray) -> np.ndarray:
    """Batched variant: `reads` (B, L) paired elementwise with `windows` (B, W).

    Same exact recurrence as :func:`fitting_distance_matrix`, but each batch row
    carries its own read. Returns (B, W+1). Used for perturbation sweeps, where
    many different reads are scored against a handful of loci.
    """
    reads = np.asarray(reads)
    windows = np.asarray(windows)
    B, W = windows.shape
    L = reads.shape[1]
    idx = np.arange(W + 1, dtype=np.int32)[None, :]
    prev = np.zeros((B, W + 1), np.int32)
    t = np.empty((B, W + 1), np.int32)
    for i in range(1, L + 1):
        cost = (windows != reads[:, i - 1][:, None]).astype(np.int32)
        np.minimum(prev[:, :-1] + cost, prev[:, 1:] + 1, out=t[:, 1:])
        t[:, 0] = i
        prev = idx + np.minimum.accumulate(t - idx, axis=1)
    return prev


def dedupe_loci(loci: np.ndarray, min_separation: int) -> np.ndarray:
    """Collapse positions within `min_separation` into one representative each."""
    loci = np.sort(np.asarray(loci))
    if len(loci) == 0:
        return loci
    keep = [loci[0]]
    for p in loci[1:]:
        if p - keep[-1] >= min_separation:
            keep.append(p)
    return np.array(keep)


def unique_winner(dists: np.ndarray, loci: np.ndarray, min_separation: int):
    """The strictly-best distinct locus, or None when the best is tied.

    A tie between two distinct loci means there is NO unique best match. Such a
    read is ambiguous, not stable: reporting a winner there would only reflect
    arbitrary tie-breaking (e.g. argmin returning the lowest index), which is an
    artefact of the implementation rather than a property of the read.
    """
    dists = np.asarray(dists)
    loci = np.asarray(loci)
    if len(dists) == 0:
        return None
    m = dists.min()
    winners = dedupe_loci(loci[dists == m], min_separation)
    if len(winners) != 1:
        return None
    return int(winners[0])


def best_two_loci(dists: np.ndarray, ends: np.ndarray, starts: np.ndarray,
                  min_separation: int):
    """Collapse per-candidate distances into the best and second-best DISTINCT locus.

    Two alignments count as the same locus when their reference end positions are
    within `min_separation`. Returns (d1, locus1, d2, locus2); d2 is None when only
    one distinct locus was found.
    """
    order = np.argsort(dists, kind="stable")
    d1 = None
    loc1 = None
    for o in order:
        pos = int(starts[o] + ends[o])
        if d1 is None:
            d1, loc1 = int(dists[o]), pos
            continue
        if abs(pos - loc1) >= min_separation:
            return d1, loc1, int(dists[o]), pos
    return d1, loc1, None, None


def poisson_binomial_tail(probs: np.ndarray, m: int) -> float:
    """P(X >= m) for X = sum of independent Bernoulli(probs). Exact DP, O(n*m).

    Only the states X = 0 .. m-1 are tracked; the answer is 1 minus their total
    mass. This is a PROBABILISTIC quantity over the sequencing-error model and is
    never a deterministic guarantee.
    """
    probs = np.asarray(probs, float)
    if m <= 0:
        return 1.0
    if m > len(probs):
        return 0.0
    pmf = np.zeros(m, float)      # pmf[j] = P(X = j), j < m
    pmf[0] = 1.0
    for p in probs:
        shifted = pmf[:-1] * p    # mass moving from j to j+1
        pmf *= (1.0 - p)
        pmf[1:] += shifted
    return float(min(1.0, max(0.0, 1.0 - pmf.sum())))
