"""Item 6, limits - where the Phred-aware PROBABILISTIC bound stops being valid.

Phred scores describe base-call (substitution) errors. They carry no information
about indels. If the true error process contains indels, a Phred-derived risk is
stated against the wrong model and should be mis-calibrated.

This measures that directly: identical pipeline, substitution-only vs
substitution+indel error processes, same Phred-derived risk, compared against
ground truth. The DETERMINISTIC certificate d2-d1>2k is unaffected, because it
quantifies over ALL edits including indels -- which is exactly the point of
keeping the two notions apart.

Usage: indel_sensitivity.py <fasta.gz> <out.json> [n_reads]
"""
import gzip
import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/analysis/", 1)[0] + "/src")
from strandxai.step11c import (  # noqa: E402
    SeedIndex, encode, phred_to_prob, pigeonhole_seed_length, revcomp, search_read,
)
from strandxai.step11c.reads import ReadSim  # noqa: E402

L, D, MIN_SEP = 150, 12, 75


def load_ref(path):
    with gzip.open(path, "rt") as fh:
        return encode("".join(l.strip() for l in fh if not l.startswith(">")))


def run(ref, index, rng, n, indel_rate):
    bad = (ref >= 4).astype(np.int64)
    cs = np.concatenate([[0], np.cumsum(bad)])
    valid = np.nonzero((cs[L:] - cs[:-L]) == 0)[0]
    valid = valid[valid <= len(ref) - L]
    sim = ReadSim(ref=ref, read_len=L, indel_rate=indel_rate, seed=int(rng.integers(1e6)))
    origins = rng.choice(valid, size=n, replace=False)
    qual = sim.quality_profile(n)
    perr = phred_to_prob(qual)
    strandv = rng.integers(0, 2, size=n)

    risk, correct = np.empty(n), np.zeros(n, bool)
    n_ind = np.zeros(n, int)
    for i in range(n):
        seg = ref[origins[i]:origins[i] + L].copy()
        if strandv[i]:
            seg = revcomp(seg)
        hit = rng.random(L) < perr[i]
        if hit.any():
            seg[hit] = (seg[hit].astype(np.int16) + rng.integers(1, 4, int(hit.sum()))) % 4
        if indel_rate > 0:
            nev = int(rng.poisson(indel_rate * L))
            for _ in range(nev):
                p = int(rng.integers(0, len(seg)))
                if rng.random() < 0.5 and len(seg) > 1:
                    seg = np.delete(seg, p)
                else:
                    seg = np.insert(seg, p, int(rng.integers(0, 4)))
                n_ind[i] += 1
            seg = seg[:L] if len(seg) >= L else np.concatenate(
                [seg, rng.integers(0, 4, L - len(seg)).astype(np.uint8)])
        sr = search_read(seg, ref, index, D, MIN_SEP)
        correct[i] = abs(sr.locus1 - (origins[i] + L)) <= MIN_SEP
        pbar = float(perr[i].mean())
        dd = sr.all_dists
        if dd is None or len(dd) == 0:
            risk[i] = 1.0
            continue
        ll = dd * np.log(pbar / 3.0) + (L - dd) * np.log1p(-pbar)
        lo = sr.all_loci // MIN_SEP
        best = {}
        for b, v in zip(lo, ll):
            if b not in best or v > best[b]:
                best[b] = v
        vals = np.array(sorted(best.values(), reverse=True))
        w = np.exp(vals - vals[0])
        risk[i] = float(1.0 - w[0] / w.sum())
    return risk, correct, n_ind


def main():
    fa, outp = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 1200
    ref = load_ref(fa)
    q = pigeonhole_seed_length(L, D)
    index = SeedIndex(ref, q)
    rng = np.random.default_rng(31)
    out = {}
    print("PHRED-DERIVED RISK IS A PROBABILISTIC STATEMENT ABOUT ONE ERROR MODEL.")
    print("It is never a deterministic certificate.\n")
    for rate in (0.0, 0.002, 0.01):
        risk, correct, nind = run(ref, index, rng, n, rate)
        emp = float((~correct).mean())
        pred = float(risk.mean())
        ratio = emp / pred if pred > 0 else float("inf")
        print("indel rate %.3f/base  mean indels/read %.2f" % (rate, nind.mean()))
        print("   mean predicted mismapping risk : %.3e" % pred)
        print("   empirical mismapping rate      : %.3e" % emp)
        print("   empirical / predicted          : %s\n"
              % ("inf" if pred == 0 else "%.1f" % ratio))
        out["indel_rate_%g" % rate] = {
            "mean_indels_per_read": float(nind.mean()),
            "mean_predicted_risk": pred, "empirical_error_rate": emp,
            "empirical_over_predicted": None if pred == 0 else float(ratio),
            "n": int(n)}
    out["note"] = ("Phred scores describe substitution errors only. Under an error "
                   "process containing indels the Phred-derived risk is stated against "
                   "the wrong model. The deterministic certificate d2-d1>2k is "
                   "unaffected because it quantifies over all edit operations.")
    json.dump(out, open(outp, "w"), indent=2)
    print("wrote %s" % outp)


if __name__ == "__main__":
    main()
