"""Items 6 and 7 - held-out prediction, bootstrap uncertainty, informative pairs,
dependence on measurement quality, and the Wu-2016 hotspot diagnostic.

Item 6: do low-rank approximations predict HELD-OUT amino-acid combinations better
than additive and full-rank ridge baselines?

Note on 'full-rank ridge': in a 2-way table a ridge-penalised interaction term is
driven to zero for any cell with no observation, so on held-out CELLS it coincides
with the additive model. That is the correct behaviour, not a bug, and it is exactly
why borrowing strength across rows/columns (low rank) is the only way to beat additive
here. We report it so the comparison is explicit.

Usage: olson_predict.py <npz> <out.json>
"""
import sys, json
import numpy as np

NA, NP = 20, 55
rng = np.random.default_rng(0)


def build(npz, pseudocount=1.0):
    d = np.load(npz)
    wt_ratio = float(d["wt_sel"]) / float(d["wt_inp"])
    pidx = {p: k for k, p in enumerate(range(2, 57))}
    INP = np.zeros((NP, NP, NA, NA)); SEL = np.zeros((NP, NP, NA, NA))
    OBS = np.zeros((NP, NP, NA, NA), bool)
    wt_res = np.full(NP, -1, np.int8)
    for p, w in zip(d["s_pos"], d["s_wtaa"]):
        wt_res[pidx[int(p)]] = w
    s_i = np.array([pidx[int(p)] for p in d["s_pos"]]); s_a = d["s_aa"].astype(int)
    i1 = np.array([pidx[int(p)] for p in d["d1p"]]); a1 = d["d1a"].astype(int)
    i2 = np.array([pidx[int(p)] for p in d["d2p"]]); a2 = d["d2a"].astype(int)
    sw = i1 > i2
    I1 = np.where(sw, i2, i1); I2 = np.where(sw, i1, i2)
    A1 = np.where(sw, a2, a1); A2 = np.where(sw, a1, a2)
    INP[I1, I2, A1, A2] = d["d_inp"]; SEL[I1, I2, A1, A2] = d["d_sel"]
    OBS[I1, I2, A1, A2] = True
    for k in range(NP):
        for m in range(k + 1, NP):
            wk, wm = wt_res[k], wt_res[m]
            sk = s_i == k; sm = s_i == m
            INP[k, m, s_a[sk], wm] = d["s_inp"][sk]; SEL[k, m, s_a[sk], wm] = d["s_sel"][sk]
            OBS[k, m, s_a[sk], wm] = True
            INP[k, m, wk, s_a[sm]] = d["s_inp"][sm]; SEL[k, m, wk, s_a[sm]] = d["s_sel"][sm]
            OBS[k, m, wk, s_a[sm]] = True
            INP[k, m, wk, wm] = float(d["wt_inp"]); SEL[k, m, wk, wm] = float(d["wt_sel"])
            OBS[k, m, wk, wm] = True
    with np.errstate(divide="ignore", invalid="ignore"):
        Y = np.log2(((SEL + pseudocount) / np.maximum(INP, 1e-12)) / wt_ratio)
    Y[~OBS] = np.nan
    return Y, INP, OBS, wt_res


def additive_fit(M, msk):
    g = M[msk].mean(); r = np.zeros(M.shape[0]); c = np.zeros(M.shape[1])
    for _ in range(60):
        E = np.where(msk, M - g - r[:, None] - c[None, :], 0.0)
        r = r + E.sum(1) / np.maximum(msk.sum(1), 1)
        E = np.where(msk, M - g - r[:, None] - c[None, :], 0.0)
        c = c + E.sum(0) / np.maximum(msk.sum(0), 1)
        E = np.where(msk, M - g - r[:, None] - c[None, :], 0.0)
        g = g + E.sum() / max(msk.sum(), 1)
    return g + r[:, None] + c[None, :]


def hard_impute(M, msk, rank, iters=30):
    """Low-rank matrix completion: additive fit + rank-r interaction, EM style."""
    A = additive_fit(M, msk)
    Z = A.copy()
    for _ in range(iters):
        X = np.where(msk, M, Z)
        A = additive_fit(X, np.ones_like(msk, bool))
        E = X - A
        U, s, Vt = np.linalg.svd(E, full_matrices=False)
        s2 = s.copy(); s2[rank:] = 0.0
        Z = A + (U * s2) @ Vt
    return Z


def rank_at(E, L=0.90):
    sv = np.linalg.svd(E, compute_uv=False); e = sv ** 2
    if e.sum() <= 0:
        return np.nan
    return int(np.searchsorted(np.cumsum(e) / e.sum(), L) + 1)


def main():
    npz, outp = sys.argv[1], sys.argv[2]
    Y, INP, OBS, wt_res = build(npz)
    out = {}

    # ---------- item 7: rank distribution, bootstrap, informative pairs ----------
    r90 = []; energy = []; medinp = []; pairs = []
    for k in range(NP):
        for m in range(k + 1, NP):
            M = Y[k, m]; msk = OBS[k, m] & np.isfinite(M)
            if msk.sum() < 200:
                continue
            A = additive_fit(M, msk)
            E = np.where(msk, M - A, 0.0)
            r90.append(rank_at(E)); energy.append(float((E ** 2).sum()))
            medinp.append(float(np.median(INP[k, m][msk])))
            pairs.append((k, m))
    r90 = np.array(r90, float); energy = np.array(energy); medinp = np.array(medinp)
    print("pairs: %d   rank@90%% median=%.1f  IQR=[%.0f,%.0f]"
          % (len(r90), np.median(r90), np.percentile(r90, 25), np.percentile(r90, 75)))

    bm = [np.median(rng.choice(r90, len(r90), replace=True)) for _ in range(2000)]
    lo, hi = np.percentile(bm, [2.5, 97.5])
    print("bootstrap 95%% CI for the MEDIAN rank@90%%: [%.2f, %.2f]" % (lo, hi))
    out["rank_distribution"] = {
        "n_pairs": int(len(r90)), "median": float(np.median(r90)),
        "q25": float(np.percentile(r90, 25)), "q75": float(np.percentile(r90, 75)),
        "min": float(r90.min()), "max": float(r90.max()),
        "bootstrap_median_ci95": [float(lo), float(hi)],
        "frac_le3": float((r90 <= 3).mean()),
        "histogram": {str(v): int((r90 == v).sum()) for v in np.unique(r90)}}

    # informative pairs: interaction energy above the Poisson-noise expectation
    d = np.load(npz)
    wt_ratio = float(d["wt_sel"]) / float(d["wt_inp"])
    noise_e = []
    for (k, m) in pairs:
        msk = OBS[k, m] & np.isfinite(Y[k, m])
        lam = np.maximum(INP[k, m][msk] * wt_ratio * np.power(2.0, Y[k, m][msk]), 1e-9)
        # delta-method variance of log2 fitness from Poisson counts
        v = (1.0 / np.maximum(lam, 1e-9)) / (np.log(2) ** 2)
        noise_e.append(float(v.sum()))
    noise_e = np.array(noise_e)
    informative = energy > 2.0 * noise_e
    print("informative pairs (interaction energy > 2x Poisson noise energy): %d/%d = %.3f"
          % (informative.sum(), len(pairs), informative.mean()))
    print("   rank@90%% median among informative pairs: %.1f" % np.median(r90[informative]))
    out["informative_pairs"] = {
        "criterion": "interaction energy > 2x expected Poisson noise energy",
        "n_informative": int(informative.sum()), "fraction": float(informative.mean()),
        "median_rank_informative": float(np.median(r90[informative]))}

    # dependence on measurement quality
    qs = np.quantile(medinp, [0, .25, .5, .75, 1.0])
    print("\nrank@90%% by median input-count quartile of the pair:")
    qd = {}
    for t in range(4):
        sel = (medinp >= qs[t]) & (medinp <= qs[t + 1])
        print("   quartile %d (median input %.0f-%.0f): rank median=%.1f  n=%d"
              % (t + 1, qs[t], qs[t + 1], np.median(r90[sel]), sel.sum()))
        qd["q%d" % (t + 1)] = {"input_range": [float(qs[t]), float(qs[t + 1])],
                               "median_rank": float(np.median(r90[sel])), "n": int(sel.sum())}
    out["rank_by_measurement_quality"] = qd

    # ---------- Wu-2016 hotspot diagnostic ----------
    pidx = {p: k for k, p in enumerate(range(2, 57))}
    wu = [39, 40, 41, 54]
    wu_pairs = [(pidx[a], pidx[b]) for ii, a in enumerate(wu) for b in wu[ii + 1:]]
    pm = {p: i for i, p in enumerate(pairs)}
    wu_r = [r90[pm[p]] for p in wu_pairs if p in pm]
    print("\nWU-2016 HOTSPOT DIAGNOSTIC - the 6 pairs among positions 39,40,41,54")
    print("   their rank@90%% values: %s   median=%.1f" % ([int(x) for x in wu_r], np.median(wu_r)))
    print("   percentile of each within all 1,485 pairs: %s"
          % [round(float((r90 < x).mean()), 3) for x in wu_r])
    print("   all-pairs median = %.1f" % np.median(r90))
    out["wu2016_hotspot_diagnostic"] = {
        "positions": wu, "ranks": [int(x) for x in wu_r],
        "median_rank": float(np.median(wu_r)),
        "percentiles_within_all_pairs": [float((r90 < x).mean()) for x in wu_r],
        "all_pairs_median": float(np.median(r90))}

    # ---------- item 6: held-out prediction ----------
    print("\nHELD-OUT PREDICTION (mask 20% of observed cells per pair, 5 repeats)")
    sub = [pairs[i] for i in rng.choice(len(pairs), 300, replace=False)]
    res = {r: [] for r in (1, 2, 3, 5, 8)}
    res["additive"] = []; res["grandmean"] = []; res["fullrank_ridge"] = []
    for (k, m) in sub:
        M = Y[k, m]; msk0 = OBS[k, m] & np.isfinite(M)
        idx = np.argwhere(msk0)
        for rep in range(5):
            perm = rng.permutation(len(idx))
            nho = max(1, int(0.2 * len(idx)))
            ho = idx[perm[:nho]]; tr = np.zeros_like(msk0); tr[tuple(idx[perm[nho:]].T)] = True
            yt = M[tuple(ho.T)]
            ss = float(((yt - yt.mean()) ** 2).sum())
            if ss <= 0:
                continue
            A = additive_fit(M, tr)
            pa = A[tuple(ho.T)]
            res["additive"].append(1 - float(((yt - pa) ** 2).sum()) / ss)
            res["fullrank_ridge"].append(1 - float(((yt - pa) ** 2).sum()) / ss)
            res["grandmean"].append(1 - float(((yt - M[tr].mean()) ** 2).sum()) / ss)
            for r in (1, 2, 3, 5, 8):
                Z = hard_impute(M, tr, r, iters=20)
                pz = Z[tuple(ho.T)]
                res[r].append(1 - float(((yt - pz) ** 2).sum()) / ss)
    print("   %-18s %-10s %s" % ("model", "mean R2", "median R2"))
    pr = {}
    for kk in ["grandmean", "additive", "fullrank_ridge", 1, 2, 3, 5, 8]:
        v = np.array(res[kk])
        nm = kk if isinstance(kk, str) else "rank-%d" % kk
        print("   %-18s %-10.4f %.4f" % (nm, v.mean(), np.median(v)))
        pr[nm] = {"mean_r2": float(v.mean()), "median_r2": float(np.median(v)), "n": int(len(v))}
    add = np.array(res["additive"])
    print("\n   paired gain over additive (mean dR2, 95%% bootstrap CI of the paired difference):")
    gains = {}
    for r in (1, 2, 3, 5, 8):
        v = np.array(res[r]); dv = v - add
        bs = [np.mean(rng.choice(dv, len(dv), replace=True)) for _ in range(2000)]
        lo2, hi2 = np.percentile(bs, [2.5, 97.5])
        print("      rank-%d: %+.4f  [%+.4f, %+.4f]%s"
              % (r, dv.mean(), lo2, hi2, "  *" if lo2 > 0 else ""))
        gains["rank-%d" % r] = {"mean_delta_r2": float(dv.mean()),
                                "ci95": [float(lo2), float(hi2)],
                                "beats_additive": bool(lo2 > 0)}
    out["heldout_prediction"] = {"models": pr, "paired_gain_over_additive": gains,
                                 "n_pairs_sampled": len(sub), "repeats": 5,
                                 "note": "fullrank_ridge coincides with additive on held-out cells by construction"}

    json.dump(out, open(outp, "w"), indent=2)
    print("\nwrote %s" % outp)


if __name__ == "__main__":
    main()
