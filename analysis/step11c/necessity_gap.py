"""Corrected necessity gap: how much slack does d2-d1>2k actually leave?

CORRECTION TO AN EARLIER RUN. The first version asked "does argmin move?". With
ties -- which is exactly what an exact repeat produces, d1 == d2 -- argmin returns
the same index every time, so maximally ambiguous reads were scored as STABLE.
That inflated the headroom almost entirely with exact-repeat reads.

A read is stable here only if a STRICTLY best distinct locus exists and is the same
one, before and after every perturbation. A tie means there is no unique best match.

Reads whose unperturbed call is already ambiguous are reported separately: they are
not a missed opportunity for a better certificate, they are unmappable.

Usage: necessity_gap.py <fasta.gz> <label> <out.json> [n_reads] [n_gap]
"""
import gzip
import json
import sys
import time

import numpy as np

sys.path.insert(0, __file__.rsplit("/analysis/", 1)[0] + "/src")
from strandxai.step11c import (  # noqa: E402
    SeedIndex, dedupe_loci, encode, fitting_distance_batch, phred_to_prob,
    pigeonhole_seed_length, revcomp, search_read, unique_winner,
)

L, D, MIN_SEP, PAD = 150, 12, 75, 12
WIN = L + 3 * PAD
STRATA = ("exact-repeat", "segdup-like", "near-repeat", "unique")


def load_ref(path):
    with gzip.open(path, "rt") as fh:
        return encode("".join(l.strip() for l in fh if not l.startswith(">")))


def stratum_of(sep, censored):
    if censored or sep > D:
        return "unique"
    return "exact-repeat" if sep == 0 else ("segdup-like" if sep <= 3 else "near-repeat")


def windows_for(ref, loci):
    lo = np.asarray(loci) - L - PAD
    cols = lo[:, None] + np.arange(WIN)[None, :]
    ok = (cols >= 0) & (cols < len(ref))
    win = np.full(cols.shape, 255, np.uint8)
    win[ok] = ref[cols[ok]]
    return win


def enumerate_1edit(read):
    out = []
    for i in range(len(read)):
        for b in range(4):
            if b != read[i]:
                r = read.copy(); r[i] = b; out.append(r)
    for i in range(len(read)):
        out.append(np.delete(read, i))
    for i in range(len(read) + 1):
        for b in range(4):
            out.append(np.insert(read, i, b))
    return out


def stable_under(perturbations, ref, loci, base_locus):
    """True only if a STRICTLY best distinct locus exists and equals base_locus
    for every perturbation. Ties count as not stable."""
    loci = dedupe_loci(np.asarray(loci), MIN_SEP)
    if len(loci) == 0:
        return False
    win = windows_for(ref, loci)
    nl = len(loci)
    by_len = {}
    for r in perturbations:
        by_len.setdefault(len(r), []).append(r)
    for Lg, group in by_len.items():
        P = len(group)
        arr = np.stack(group)
        both = np.concatenate([arr, np.stack([revcomp(r) for r in group])])
        reads_b = np.repeat(both, nl, axis=0)
        win_b = np.tile(win, (2 * P, 1))
        dm = fitting_distance_batch(reads_b, win_b).min(axis=1).reshape(2 * P, nl)
        best = np.minimum(dm[:P], dm[P:])
        for row in best:
            w = unique_winner(row, loci, MIN_SEP)
            if w is None or abs(w - base_locus) > MIN_SEP:
                return False
    return True


def main():
    fa, label, outp = sys.argv[1], sys.argv[2], sys.argv[3]
    N = int(sys.argv[4]) if len(sys.argv) > 4 else 1500
    NGAP = int(sys.argv[5]) if len(sys.argv) > 5 else 200
    rng = np.random.default_rng(77)
    ref = load_ref(fa)
    q = pigeonhole_seed_length(L, D)
    index = SeedIndex(ref, q)
    print("%s: %s bp  seed_q=%d  N=%d" % (label, f"{len(ref):,}", q, N))

    bad = (ref >= 4).astype(np.int64)
    cs = np.concatenate([[0], np.cumsum(bad)])
    valid = np.nonzero((cs[L:] - cs[:-L]) == 0)[0]
    valid = valid[valid <= len(ref) - L]
    origins = rng.choice(valid, size=N, replace=False)

    # strata from the reference alone
    sep = np.empty(N, np.int32); cens = np.zeros(N, bool)
    for i, p in enumerate(origins):
        sr = search_read(ref[p:p + L], ref, index, D, MIN_SEP)
        sep[i] = sr.d2; cens[i] = sr.d2_censored
    strata = np.array([stratum_of(int(s), bool(c)) for s, c in zip(sep, cens)])

    # reads with errors
    from strandxai.step11c.reads import ReadSim
    sim = ReadSim(ref=ref, read_len=L, seed=99)
    perr = phred_to_prob(sim.quality_profile(N))
    reads = np.empty((N, L), np.uint8)
    for i in range(N):
        seg = ref[origins[i]:origins[i] + L].copy()
        if rng.random() < 0.5:
            seg = revcomp(seg)
        hit = rng.random(L) < perr[i]
        if hit.any():
            seg[hit] = (seg[hit].astype(np.int16) + rng.integers(1, 4, int(hit.sum()))) % 4
        reads[i] = seg

    k = 1
    recs = []
    for i in range(N):
        sr = search_read(reads[i], ref, index, D, MIN_SEP)
        recs.append(sr)
    margin = np.array([r.d2 - r.d1 for r in recs])
    cert = margin > 2 * k
    print("certified at k=1: %.4f   uncertified: %.4f" % (cert.mean(), 1 - cert.mean()))

    idx = np.nonzero(~cert)[0]
    rng.shuffle(idx)
    idx = idx[:NGAP]
    already_ambiguous = 0
    stable = 0
    checked = 0
    per = {s: [0, 0, 0] for s in STRATA}   # stable, ambiguous, checked
    t0 = time.time()
    for i in idx:
        sr = recs[i]
        if sr.all_dists is None:
            continue
        rel = sr.all_loci[sr.all_dists <= sr.d1 + 2 * k]
        if len(rel) == 0:
            continue
        checked += 1
        st = strata[i]
        per[st][2] += 1
        base = unique_winner(sr.all_dists, sr.all_loci, MIN_SEP)
        if base is None:
            already_ambiguous += 1
            per[st][1] += 1
            continue
        if stable_under(enumerate_1edit(reads[i]), ref, rel, base):
            stable += 1
            per[st][0] += 1
    dt = time.time() - t0

    gap = stable / max(checked, 1)
    unc = float(1 - cert.mean())
    print("\nuncertified reads checked : %d   (%.0fs)" % (checked, dt))
    print("   already ambiguous before any perturbation : %d  (%.4f)"
          % (already_ambiguous, already_ambiguous / max(checked, 1)))
    print("   strictly stable but uncertified           : %d  (%.4f)"
          % (stable, gap))
    for s in STRATA:
        a, b, c = per[s]
        if c:
            print("      %-14s stable %d, ambiguous %d, of %d" % (s, a, b, c))
    print("\nCORRECTED headroom (uncertified AND strictly stable) = %.4f of all reads"
          % (unc * gap))

    json.dump({"reference": label, "reference_bp": int(len(ref)), "n_reads": N, "k": k,
               "certified_fraction": float(cert.mean()), "uncertified_fraction": unc,
               "uncertified_checked": int(checked),
               "already_ambiguous": int(already_ambiguous),
               "already_ambiguous_fraction_of_checked":
                   float(already_ambiguous / max(checked, 1)),
               "strictly_stable_but_uncertified": int(stable),
               "gap_fraction_of_uncertified": float(gap),
               "corrected_headroom_fraction_of_all_reads": float(unc * gap),
               "by_stratum": {s: {"stable": per[s][0], "ambiguous": per[s][1],
                                  "checked": per[s][2]} for s in STRATA},
               "tie_rule": "a tie between distinct loci means NO unique best match; "
                           "such reads are ambiguous, not stable",
               "enumeration": "exhaustive single edits"},
              open(outp, "w"), indent=2)
    print("wrote %s" % outp)


if __name__ == "__main__":
    main()
