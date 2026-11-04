"""Item 2 - verify that the seeded search is genuinely exhaustive.

The pigeonhole filter is complete in theory. This checks it empirically against
brute force: on a small reference slice, compute the fitting-alignment distance at
EVERY position on BOTH strands, collapse to distinct loci, and compare d1/d2 with
the seeded search. Any disagreement at distance <= D is a completeness failure.

Usage: verify_completeness.py <fasta.gz> <out.json>
"""
import gzip
import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/analysis/", 1)[0] + "/src")
from strandxai.step11c import (  # noqa: E402
    ReadSim, SeedIndex, best_two_loci, encode, fitting_distance_matrix,
    pigeonhole_seed_length, revcomp, search_read,
)


def load_ref(path):
    with gzip.open(path, "rt") as fh:
        seq = "".join(l.strip() for l in fh if not l.startswith(">"))
    return encode(seq)


def brute_force(read, ref, max_dist, min_sep):
    dists, loci = [], []
    for r in (read, revcomp(read)):
        dm = fitting_distance_matrix(r, ref[None, :])[0]
        pos = np.nonzero(dm <= max_dist)[0]
        if len(pos):
            dists.append(dm[pos])
            loci.append(pos)
    if not dists:
        return max_dist + 1, max_dist + 1
    d = np.concatenate(dists)
    lo = np.concatenate(loci)
    d1, _, d2, _ = best_two_loci(d, lo, np.zeros(len(lo), np.int64), min_sep)
    return d1, (max_dist + 1 if d2 is None else d2)


def main():
    fa, outp = sys.argv[1], sys.argv[2]
    full = load_ref(fa)
    SLICE = 120_000
    ref = full[:SLICE]
    L, D, MIN_SEP = 150, 12, 75
    q = pigeonhole_seed_length(L, D)
    print("slice=%d bp  read_len=%d  max_dist=%d  seed_q=%d" % (len(ref), L, D, q))

    index = SeedIndex(ref, q)
    sim = ReadSim(ref=ref, read_len=L, seed=7)
    N = 120
    reads, qual, starts, strands, nsub, nind = sim.sample(N)

    mism = []
    for i in range(N):
        r = reads[i]
        sr = search_read(r, ref, index, D, min_separation=MIN_SEP)
        b1, b2 = brute_force(r, ref, D, MIN_SEP)
        s1 = sr.d1 if not sr.d1_censored else D + 1
        s2 = sr.d2
        if (min(s1, D + 1) != min(b1, D + 1)) or (min(s2, D + 1) != min(b2, D + 1)):
            mism.append({"read": i, "seeded": [int(s1), int(s2)],
                         "brute": [int(b1), int(b2)]})
    print("reads checked           : %d" % N)
    print("d1/d2 mismatches        : %d" % len(mism))
    if mism:
        print("FAILURES:", mism[:5])

    # a deliberately adversarial check: reads mutated right up to the search radius
    rng = np.random.default_rng(3)
    mism2 = 0
    checked2 = 0
    for i in range(60):
        start = int(rng.integers(0, len(ref) - L))
        r = ref[start:start + L].copy()
        nmut = int(rng.integers(1, D + 1))
        pos = rng.choice(L, nmut, replace=False)
        r[pos] = (r[pos].astype(np.int16) + rng.integers(1, 4, nmut)) % 4
        sr = search_read(r, ref, index, D, min_separation=MIN_SEP)
        b1, b2 = brute_force(r, ref, D, MIN_SEP)
        s1 = sr.d1 if not sr.d1_censored else D + 1
        checked2 += 1
        if (min(s1, D + 1) != min(b1, D + 1)) or (min(sr.d2, D + 1) != min(b2, D + 1)):
            mism2 += 1
    print("adversarial reads (1..D mutations) checked: %d  mismatches: %d"
          % (checked2, mism2))

    ok = (len(mism) == 0) and (mism2 == 0)
    print("\nCOMPLETENESS VERIFIED: %s" % ok)
    json.dump({"slice_bp": int(len(ref)), "read_len": L, "max_dist": D, "seed_q": int(q),
               "random_reads_checked": N, "random_mismatches": len(mism),
               "adversarial_reads_checked": checked2, "adversarial_mismatches": mism2,
               "completeness_verified": bool(ok),
               "mismatch_examples": mism[:5]}, open(outp, "w"), indent=2)
    print("wrote %s" % outp)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
