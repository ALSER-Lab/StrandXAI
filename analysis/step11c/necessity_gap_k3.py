"""Necessity gap at k=2 and k=3, where slack could plausibly exist.

At k=1 an uncertified read has margin d2-d1 <= 2, which is trivially unrecoverable,
so the exhaustive k=1 result cannot be extrapolated. At k=3 uncertified means
margin <= 6, and a read with margin 5 or 6 might survive every 3-edit perturbation,
because an adversary must place all three edits to maximum effect.

Exhaustive enumeration at k=3 is ~3e8 neighbours per read, so this SAMPLES. A sampled
read declared "stable" may still flip under an unsampled perturbation, so the measured
stable fraction is an UPPER BOUND on the true one -- which is exactly what is wanted
for an upper bound on headroom.

Usage: necessity_gap_k3.py <fasta.gz> <label> <out.json> [n_reads] [n_gap] [n_pert]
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


def sample_kedit(read, k, rng, n):
    out = []
    for _ in range(n):
        r = read.copy()
        for _ in range(k):
            op = int(rng.integers(0, 3))
            i = int(rng.integers(0, len(r)))
            if op == 0:
                r[i] = (int(r[i]) + int(rng.integers(1, 4))) % 4
            elif op == 1 and len(r) > 1:
                r = np.delete(r, i)
            else:
                r = np.insert(r, i, int(rng.integers(0, 4)))
        out.append(r)
    return out


def stable_under(perturbations, ref, loci, base_locus):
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
        dm = fitting_distance_batch(np.repeat(both, nl, axis=0),
                                    np.tile(win, (2 * P, 1))).min(axis=1).reshape(2 * P, nl)
        best = np.minimum(dm[:P], dm[P:])
        for row in best:
            w = unique_winner(row, loci, MIN_SEP)
            if w is None or abs(w - base_locus) > MIN_SEP:
                return False
    return True


def main():
    fa, label, outp = sys.argv[1], sys.argv[2], sys.argv[3]
    N = int(sys.argv[4]) if len(sys.argv) > 4 else 700
    NGAP = int(sys.argv[5]) if len(sys.argv) > 5 else 80
    NPERT = int(sys.argv[6]) if len(sys.argv) > 6 else 1500
    rng = np.random.default_rng(1234)
    ref = load_ref(fa)
    index = SeedIndex(ref, pigeonhole_seed_length(L, D))
    print("%s: %s bp  N=%d  sampled perturbations/read=%d"
          % (label, f"{len(ref):,}", N, NPERT))

    bad = (ref >= 4).astype(np.int64)
    cs = np.concatenate([[0], np.cumsum(bad)])
    valid = np.nonzero((cs[L:] - cs[:-L]) == 0)[0]
    valid = valid[valid <= len(ref) - L]
    origins = rng.choice(valid, size=N, replace=False)

    sep = np.empty(N, np.int32); cens = np.zeros(N, bool)
    for i, p in enumerate(origins):
        sr = search_read(ref[p:p + L], ref, index, D, MIN_SEP)
        sep[i] = sr.d2; cens[i] = sr.d2_censored
    strata = np.array([stratum_of(int(s), bool(c)) for s, c in zip(sep, cens)])

    from strandxai.step11c.reads import ReadSim
    sim = ReadSim(ref=ref, read_len=L, seed=4242)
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

    recs = [search_read(reads[i], ref, index, D, MIN_SEP) for i in range(N)]
    margin = np.array([r.d2 - r.d1 for r in recs])

    out = {"reference": label, "n_reads": N, "n_perturbations_sampled": NPERT,
           "sampling_note": "stable fraction is an UPPER bound; unsampled perturbations "
                            "could still flip a read declared stable",
           "by_k": {}}
    for k in (2, 3):
        cert = margin > 2 * k
        idx = np.nonzero(~cert)[0]
        rng.shuffle(idx)
        idx = idx[:NGAP]
        amb = stable = checked = 0
        per = {s: [0, 0, 0] for s in STRATA}
        marg_stable = []
        t0 = time.time()
        for i in idx:
            sr = recs[i]
            if sr.all_dists is None:
                continue
            rel = sr.all_loci[sr.all_dists <= sr.d1 + 2 * k]
            if len(rel) == 0:
                continue
            checked += 1
            st = strata[i]; per[st][2] += 1
            base = unique_winner(sr.all_dists, sr.all_loci, MIN_SEP)
            if base is None:
                amb += 1; per[st][1] += 1
                continue
            if stable_under(sample_kedit(reads[i], k, rng, NPERT), ref, rel, base):
                stable += 1; per[st][0] += 1
                marg_stable.append(int(margin[i]))
        gap = stable / max(checked, 1)
        unc = float((~cert).mean())
        print("\nk=%d  uncertified %.4f   checked %d  (%.0fs)"
              % (k, unc, checked, time.time() - t0))
        print("   already ambiguous          : %d (%.4f)" % (amb, amb / max(checked, 1)))
        print("   stable under sampling      : %d (%.4f)" % (stable, gap))
        if marg_stable:
            print("   margins of the stable ones : %s" % sorted(marg_stable))
        for s in STRATA:
            a, b, c = per[s]
            if c:
                print("      %-14s stable %d, ambiguous %d, of %d" % (s, a, b, c))
        print("   UPPER BOUND on headroom    : %.4f of all reads" % (unc * gap))
        out["by_k"]["k=%d" % k] = {
            "uncertified_fraction": unc, "checked": int(checked),
            "already_ambiguous": int(amb), "stable_sampled": int(stable),
            "gap_fraction_of_uncertified": float(gap),
            "headroom_upper_bound_fraction_of_all_reads": float(unc * gap),
            "margins_of_stable_reads": sorted(marg_stable),
            "by_stratum": {s: {"stable": per[s][0], "ambiguous": per[s][1],
                               "checked": per[s][2]} for s in STRATA}}
    json.dump(out, open(outp, "w"), indent=2)
    print("\nwrote %s" % outp)


if __name__ == "__main__":
    main()
