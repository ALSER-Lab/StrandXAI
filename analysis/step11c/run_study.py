"""Steps 1-8 of the repeat-stratified read-mapping certification feasibility study.

DETERMINISTIC and PROBABILISTIC results are computed and reported separately and
are never combined into a single number. Phred-derived quantities are risks under
the declared error model, not guarantees against adversarial edits.

Usage: run_study.py <fasta.gz> <out.json> [n_reads]
"""
import gzip
import json
import sys
import time

import numpy as np

sys.path.insert(0, __file__.rsplit("/analysis/", 1)[0] + "/src")
from strandxai.step11c import (  # noqa: E402
    ReadSim, SeedIndex, encode, fitting_distance_batch, fitting_distance_matrix,
    phred_to_prob, pigeonhole_seed_length, poisson_binomial_tail, revcomp,
    search_read, unique_winner,
)

L, D, MIN_SEP = 150, 12, 75
KS = (1, 2, 3)
STRATA = ("exact-repeat", "segdup-like", "near-repeat", "unique")


def load_ref(path):
    with gzip.open(path, "rt") as fh:
        return encode("".join(l.strip() for l in fh if not l.startswith(">")))


def stratum_of(sep, censored):
    if censored:
        return "unique"
    if sep == 0:
        return "exact-repeat"
    if sep <= 3:
        return "segdup-like"
    if sep <= D:
        return "near-repeat"
    return "unique"


def dist_to_loci(read, ref, loci, pad=D):
    """Exact fitting distance of `read` to windows around each given locus."""
    if len(loci) == 0:
        return np.empty(0, np.int32)
    lo = np.asarray(loci) - L - pad
    cols = lo[:, None] + np.arange(L + 3 * pad)[None, :]
    ok = (cols >= 0) & (cols < len(ref))
    win = np.full(cols.shape, 255, np.uint8)
    win[ok] = ref[cols[ok]]
    return fitting_distance_matrix(read, win).min(axis=1)


PAD = D
WIN = L + 3 * PAD
LOCI_CAP = 200


def _windows_for(ref, loci):
    lo = np.asarray(loci) - L - PAD
    cols = lo[:, None] + np.arange(WIN)[None, :]
    ok = (cols >= 0) & (cols < len(ref))
    win = np.full(cols.shape, 255, np.uint8)
    win[ok] = ref[cols[ok]]
    return win


def sweep_flips(perturbations, ref, loci, base_locus, min_sep):
    """Does the winning locus ever move away from `base_locus` over these reads?

    Scores every (perturbed read, locus, orientation) triple with one batched DP
    per read-length group. Returns (n_flipped, n_scored).
    """
    loci = np.asarray(loci)
    if len(loci) == 0:
        return 0, 0
    if len(loci) > LOCI_CAP:
        loci = loci[:LOCI_CAP]
    win = _windows_for(ref, loci)                      # (Nl, WIN)
    nl = len(loci)
    flipped = 0
    scored = 0
    by_len = {}
    for r in perturbations:
        by_len.setdefault(len(r), []).append(r)
    for Lg, group in by_len.items():
        P = len(group)
        arr = np.stack(group)                          # (P, Lg)
        both = np.concatenate([arr, np.stack([revcomp(r) for r in group])])  # (2P, Lg)
        reads_b = np.repeat(both, nl, axis=0)          # (2P*Nl, Lg)
        win_b = np.tile(win, (2 * P, 1))               # (2P*Nl, WIN)
        dm = fitting_distance_batch(reads_b, win_b).min(axis=1)
        dm = dm.reshape(2 * P, nl)
        best = np.minimum(dm[:P], dm[P:])              # min over orientation
        for row in best:
            # A TIE between distinct loci means there is no unique best match.
            # argmin would silently break the tie by index, which scored maximally
            # ambiguous reads as "stable". Ties count as flips.
            w = unique_winner(row, loci, min_sep)
            if w is None or abs(w - base_locus) > min_sep:
                flipped += 1
        scored += P
    return flipped, scored


def enumerate_1edit(read, rng, cap=None):
    """All 1-edit neighbours of a read: substitutions, deletions, insertions."""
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
    if cap is not None and len(out) > cap:
        idx = rng.choice(len(out), cap, replace=False)
        out = [out[i] for i in idx]
    return out


def random_kedit(read, k, rng):
    r = read.copy()
    for _ in range(k):
        op = rng.integers(0, 3)
        i = int(rng.integers(0, len(r)))
        if op == 0:
            r[i] = (int(r[i]) + int(rng.integers(1, 4))) % 4
        elif op == 1 and len(r) > 1:
            r = np.delete(r, i)
        else:
            r = np.insert(r, i, int(rng.integers(0, 4)))
    return r


def main():
    fa, outp = sys.argv[1], sys.argv[2]
    N = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    rng = np.random.default_rng(11)
    ref = load_ref(fa)
    q = pigeonhole_seed_length(L, D)
    print("reference %s bp   read_len=%d  D=%d  seed_q=%d  N=%d"
          % (f"{len(ref):,}", L, D, q, N))
    t0 = time.time()
    index = SeedIndex(ref, q)
    print("index built in %.1fs" % (time.time() - t0))

    # Positions whose whole read window is ACGT. Human chromosomes carry long N
    # runs (acrocentric arms, centromeres) which must not be sampled.
    bad = (ref >= 4).astype(np.int64)
    cs = np.concatenate([[0], np.cumsum(bad)])
    win_bad = cs[L:] - cs[:-L]
    valid_pos = np.nonzero(win_bad == 0)[0]
    valid_pos = valid_pos[valid_pos <= len(ref) - L]
    print("ACGT-only read windows: %s of %s (%.3f)"
          % (f"{len(valid_pos):,}", f"{len(ref) - L:,}", len(valid_pos) / (len(ref) - L)))

    out = {"config": {"reference_bp": int(len(ref)), "read_len": L, "max_dist_D": D,
                      "seed_q": int(q), "n_reads": N, "min_separation": MIN_SEP,
                      "ks": list(KS),
                      "acgt_only_windows": int(len(valid_pos)),
                      "acgt_fraction": float(len(valid_pos) / (len(ref) - L))}}

    # ---------- calibration of the simulator (item 1) ----------
    sim = ReadSim(ref=ref, read_len=L, seed=5)
    cal = sim.calibration_check(30000)
    err = max(abs(o - e) / e for _, e, o, _ in cal if e > 1e-4)
    print("\nQUALITY CALIBRATION: %d Phred bins, max relative deviation %.3f"
          % (len(cal), err))
    out["quality_calibration"] = {"bins": [{"Q": a, "expected": b, "observed": c,
                                            "n": d} for a, b, c, d in cal],
                                  "max_relative_deviation": float(err)}

    # ---------- separation profile of the reference (items 2,3) ----------
    print("\ncomputing reference separation profile (error-free L-mers)...")
    t0 = time.time()
    origins = rng.choice(valid_pos, size=N, replace=False)
    sep = np.empty(N, np.int32)
    sep_cens = np.zeros(N, bool)
    for i, p in enumerate(origins):
        sr = search_read(ref[p:p + L], ref, index, D, MIN_SEP)
        sep[i] = sr.d2
        sep_cens[i] = sr.d2_censored
    t_sep = time.time() - t0
    strata = np.array([stratum_of(int(s), bool(c)) for s, c in zip(sep, sep_cens)])
    print("separation profile in %.1fs" % t_sep)
    print("\nREPEAT-CLASS DISTRIBUTION (uniform sample of genomic positions)")
    dist = {}
    for s in STRATA:
        m = strata == s
        dist[s] = {"n": int(m.sum()), "fraction": float(m.mean())}
        print("   %-14s n=%5d  %.4f" % (s, m.sum(), m.mean()))
    out["repeat_class_distribution"] = dist

    # ---------- simulate reads from those origins ----------
    print("\nsimulating reads with errors...")
    sim2 = ReadSim(ref=ref, read_len=L, seed=23)
    qual = sim2.quality_profile(N)
    perr = phred_to_prob(qual)
    strandv = rng.integers(0, 2, size=N)
    reads = np.empty((N, L), np.uint8)
    nsub = np.zeros(N, int)
    for i in range(N):
        seg = ref[origins[i]:origins[i] + L].copy()
        if strandv[i]:
            seg = revcomp(seg)
        hit = rng.random(L) < perr[i]
        if hit.any():
            seg[hit] = (seg[hit].astype(np.int16) + rng.integers(1, 4, int(hit.sum()))) % 4
            nsub[i] = int(hit.sum())
        reads[i] = seg
    print("   mean substitution errors per read: %.2f" % nsub.mean())

    # ---------- exhaustive search of each read (item 2) ----------
    print("\nexhaustive search of %d reads..." % N)
    t0 = time.time()
    d1 = np.empty(N, np.int32); d2 = np.empty(N, np.int32)
    cens = np.zeros(N, bool); loc1 = np.empty(N, np.int64)
    ncand = np.zeros(N, np.int32)
    keep_dists, keep_loci = [], []
    for i in range(N):
        sr = search_read(reads[i], ref, index, D, MIN_SEP)
        d1[i], d2[i], cens[i], loc1[i] = sr.d1, sr.d2, sr.d2_censored, sr.locus1
        ncand[i] = sr.n_candidates
        keep_dists.append(sr.all_dists); keep_loci.append(sr.all_loci)
    t_search = time.time() - t0
    print("   %.1fs total, %.2f ms/read, mean %.1f verified candidates"
          % (t_search, 1000 * t_search / N, ncand.mean()))
    out["cost"] = {"index_seconds": None, "separation_profile_seconds": float(t_sep),
                   "search_seconds_total": float(t_search),
                   "search_ms_per_read": float(1000 * t_search / N),
                   "mean_verified_candidates_per_read": float(ncand.mean())}

    # mapping correctness: is the reported locus the true origin?
    true_end = origins + L
    correct = np.abs(loc1 - true_end) <= MIN_SEP
    print("   reads mapped to their true origin: %.4f" % correct.mean())
    out["mapping_accuracy"] = {"fraction_correct": float(correct.mean())}

    # ---------- DETERMINISTIC certificate (items 4,5) ----------
    print("\n" + "=" * 74)
    print("DETERMINISTIC WORST-CASE CERTIFICATE   d2 - d1 > 2k")
    print("sufficient, NOT necessary; sound against ANY <=k edits")
    print("=" * 74)
    margin = d2.astype(int) - d1.astype(int)   # d2 is a LOWER bound when censored
    det = {}
    for k in KS:
        cert = margin > 2 * k
        row = {"overall_coverage": float(cert.mean()), "by_stratum": {}}
        print("\nk=%d  overall certified %.4f" % (k, cert.mean()))
        for s in STRATA:
            m = strata == s
            if m.sum() == 0:
                continue
            row["by_stratum"][s] = {"n": int(m.sum()), "certified": float(cert[m].mean()),
                                    "uncertified": float(1 - cert[m].mean())}
            print("     %-14s n=%5d  certified %.4f   uncertified %.4f"
                  % (s, m.sum(), cert[m].mean(), 1 - cert[m].mean()))
        det["k=%d" % k] = row
    out["deterministic_certificate"] = det

    # certified-but-wrong-origin (a stable wrong answer is still wrong)
    cw = {}
    for k in KS:
        cert = margin > 2 * k
        if cert.sum():
            cw["k=%d" % k] = {"certified": int(cert.sum()),
                              "certified_but_wrong_origin": int((cert & ~correct).sum()),
                              "rate": float((cert & ~correct).mean() / max(cert.mean(), 1e-12))}
    out["certified_but_wrong_origin"] = cw
    print("\ncertified-but-wrong-origin (mapping error, not certificate error):")
    for k, v in cw.items():
        print("   %s: %d of %d certified  rate %.5f"
              % (k, v["certified_but_wrong_origin"], v["certified"], v["rate"]))

    # ---------- soundness audit + necessity gap (items 5,7) ----------
    print("\n" + "=" * 74)
    print("SOUNDNESS AUDIT and NECESSITY GAP")
    print("=" * 74)
    k = 1
    cert1 = margin > 2 * k
    N_AUDIT, N_GAP = 120, 300

    # (a) soundness: certified reads must never flip, under EXHAUSTIVE 1-edit enumeration
    idx_cert = np.nonzero(cert1)[0]
    rng.shuffle(idx_cert)
    idx_cert = idx_cert[:N_AUDIT]
    unsound = 0
    audited = 0
    t0 = time.time()
    for i in idx_cert:
        rel = keep_loci[i][keep_dists[i] <= d1[i] + 2 * k]
        if len(rel) == 0:
            continue
        audited += 1
        f, _ = sweep_flips(enumerate_1edit(reads[i], rng), ref, rel, loc1[i], MIN_SEP)
        if f:
            unsound += 1
    print("certified reads audited with ALL 1-edit neighbours: %d  (%.0fs)"
          % (audited, time.time() - t0))
    print("   UNSOUND certifications found: %d   (theory says 0)" % unsound)
    out["soundness_audit"] = {"k": k, "reads_audited": int(audited),
                              "enumeration": "exhaustive single edits "
                                             "(substitutions, deletions, insertions)",
                              "unsound_found": int(unsound)}

    # (b) necessity gap: uncertified reads that are nevertheless stable under ALL 1 edits.
    # Exhaustive, so "stable" here is exact for k=1, not a sampling estimate.
    idx_unc = np.nonzero(~cert1)[0]
    rng.shuffle(idx_unc)
    idx_unc = idx_unc[:N_GAP]
    stable_but_uncertified = 0
    checked = 0
    per_stratum_gap = {s: [0, 0] for s in STRATA}
    t0 = time.time()
    for i in idx_unc:
        rel = keep_loci[i][keep_dists[i] <= d1[i] + 2 * k]
        if len(rel) == 0:
            continue
        checked += 1
        f, _ = sweep_flips(enumerate_1edit(reads[i], rng), ref, rel, loc1[i], MIN_SEP)
        st = strata[i]
        per_stratum_gap[st][1] += 1
        if f == 0:
            stable_but_uncertified += 1
            per_stratum_gap[st][0] += 1
    gap = stable_but_uncertified / max(checked, 1)
    print("\nuncertified reads checked for actual stability: %d  (%.0fs)"
          % (checked, time.time() - t0))
    print("   stable anyway (certificate was too conservative): %d  = %.4f"
          % (stable_but_uncertified, gap))
    for s in STRATA:
        a, b = per_stratum_gap[s]
        if b:
            print("     %-14s %d/%d = %.4f" % (s, a, b, a / b))
    out["necessity_gap"] = {
        "k": k, "uncertified_checked": int(checked),
        "stable_but_uncertified": int(stable_but_uncertified),
        "gap_fraction_of_uncertified": float(gap),
        "exhaustive": True,
        "by_stratum": {s: {"stable": per_stratum_gap[s][0], "checked": per_stratum_gap[s][1]}
                       for s in STRATA}}

    # ---------- PROBABILISTIC Phred-aware risk (item 6) ----------
    print("\n" + "=" * 74)
    print("PROBABILISTIC PHRED-AWARE RISK   (NOT a certificate)")
    print("valid only under the declared substitution-error model")
    print("=" * 74)
    # (a) posterior mismapping risk, uniform-quality approximation per read
    risk_post = np.empty(N)
    for i in range(N):
        pbar = float(perr[i].mean())
        dd = keep_dists[i]
        if dd is None or len(dd) == 0:
            risk_post[i] = 1.0
            continue
        ll = dd * np.log(pbar / 3.0) + (L - dd) * np.log1p(-pbar)
        # collapse to distinct loci: keep the best per locus bucket
        lo = keep_loci[i] // MIN_SEP
        bestll = {}
        for b, v in zip(lo, ll):
            if b not in bestll or v > bestll[b]:
                bestll[b] = v
        vals = np.array(sorted(bestll.values(), reverse=True))
        w = np.exp(vals - vals[0])
        risk_post[i] = float(1.0 - w[0] / w.sum())
    # (b) resequencing-flip risk: P(enough NEW errors to close the margin)
    risk_flip = np.array([
        poisson_binomial_tail(perr[i], int(np.ceil(max(margin[i], 0) / 2.0)))
        for i in range(N)])

    print("\ncalibration of the posterior mismapping risk against ground truth:")
    edges = [0, 1e-9, 1e-6, 1e-4, 1e-2, 1e-1, 1.01]
    calib = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (risk_post >= a) & (risk_post < b)
        if m.sum() < 5:
            continue
        emp = float((~correct[m]).mean())
        calib.append({"risk_lo": a, "risk_hi": b, "n": int(m.sum()),
                      "mean_predicted": float(risk_post[m].mean()),
                      "empirical_error_rate": emp})
        print("   risk in [%.0e,%.0e): n=%5d  predicted %.3e  empirical %.3e"
              % (a, b, m.sum(), risk_post[m].mean(), emp))
    out["probabilistic_risk"] = {
        "model": "independent per-base substitutions, p_i = 10^(-Q_i/10); "
                 "uniform-quality approximation within a read; indels excluded",
        "is_certificate": False,
        "posterior_calibration": calib,
        "mean_posterior_risk": float(risk_post.mean()),
        "mean_resequencing_flip_risk": float(risk_flip.mean())}

    for thr in (1e-2, 1e-3, 1e-4, 1e-6):
        acc = risk_post < thr
        if acc.sum() == 0:
            continue
        ef = float((~correct[acc]).mean())
        print("   accept if risk < %.0e : coverage %.4f  empirical error %.2e"
              % (thr, acc.mean(), ef))
        out["probabilistic_risk"].setdefault("operating_points", []).append(
            {"threshold": thr, "coverage": float(acc.mean()), "empirical_error": ef})

    # ---------- maximum plausible improvement (item 8) ----------
    print("\n" + "=" * 74)
    print("MAXIMUM PLAUSIBLE IMPROVEMENT")
    print("=" * 74)
    mpi = {}
    for k in KS:
        cert = margin > 2 * k
        unc = float((~cert).mean())
        head = unc * gap if k == 1 else None
        mpi["k=%d" % k] = {"uncertified_fraction": unc,
                           "headroom_if_gap_like_k1": head}
        print("k=%d: uncertified %.4f" % (k, unc)
              + ("   headroom (uncertified AND actually stable) %.4f" % head
                 if head is not None else ""))
    out["maximum_plausible_improvement"] = mpi

    json.dump(out, open(outp, "w"), indent=2, default=float)
    print("\nwrote %s" % outp)


if __name__ == "__main__":
    main()
