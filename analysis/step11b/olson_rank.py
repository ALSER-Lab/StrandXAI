"""Items 2,3,4,7 - double-centered interaction matrices for all 1,485 GB1 position pairs.

ESTIMAND (item 2). Olson measures only singles and doubles, all on the wild-type
background. What we compute is therefore WT-BACKGROUND pairwise epistasis, not the
order-2 component of a full 55-site ANOVA decomposition. The latter would require
averaging each pair's effect over the other 53 sites, which these data cannot support.

A useful identity, verified numerically below: double-centering the 20x20 log-fitness
matrix gives the SAME residual as first subtracting single-mutant effects and then
double-centering, because a row-only and a column-only term are both annihilated by
double-centering. So the rank analysis does not depend on that choice.

Usage: olson_rank.py <npz> <out.json>
"""
import sys, json
import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
NA = 20
rng = np.random.default_rng(0)


def build(npz, pseudocount=1.0, min_input=0.0):
    d = np.load(npz)
    wt_ratio = float(d["wt_sel"]) / float(d["wt_inp"])
    pos_list = np.arange(2, 57)
    pidx = {int(p): k for k, p in enumerate(pos_list)}
    NP = len(pos_list)

    INP = np.zeros((NP, NP, NA, NA))
    SEL = np.zeros((NP, NP, NA, NA))
    OBS = np.zeros((NP, NP, NA, NA), bool)

    # wild-type residue per position
    wt_res = np.full(NP, -1, np.int8)
    for p, w in zip(d["s_pos"], d["s_wtaa"]):
        wt_res[pidx[int(p)]] = w

    # singles -> the WT row and WT column of every pair containing that position
    s_i = np.array([pidx[int(p)] for p in d["s_pos"]])
    s_a = d["s_aa"].astype(int)
    s_inp, s_sel = d["s_inp"], d["s_sel"]

    # doubles
    i1 = np.array([pidx[int(p)] for p in d["d1p"]])
    i2 = np.array([pidx[int(p)] for p in d["d2p"]])
    a1 = d["d1a"].astype(int)
    a2 = d["d2a"].astype(int)
    swap = i1 > i2
    i1s = np.where(swap, i2, i1); i2s = np.where(swap, i1, i2)
    a1s = np.where(swap, a2, a1); a2s = np.where(swap, a1, a2)
    INP[i1s, i2s, a1s, a2s] = d["d_inp"]
    SEL[i1s, i2s, a1s, a2s] = d["d_sel"]
    OBS[i1s, i2s, a1s, a2s] = True

    # fill WT row/col from singles, and the WT/WT cell from the wild type itself
    for k in range(NP):
        for m in range(k + 1, NP):
            wk, wm = wt_res[k], wt_res[m]
            sel_k = s_i == k
            INP[k, m, s_a[sel_k], wm] = s_inp[sel_k]
            SEL[k, m, s_a[sel_k], wm] = s_sel[sel_k]
            OBS[k, m, s_a[sel_k], wm] = True
            sel_m = s_i == m
            INP[k, m, wk, s_a[sel_m]] = s_inp[sel_m]
            SEL[k, m, wk, s_a[sel_m]] = s_sel[sel_m]
            OBS[k, m, wk, s_a[sel_m]] = True
            INP[k, m, wk, wm] = float(d["wt_inp"])
            SEL[k, m, wk, wm] = float(d["wt_sel"])
            OBS[k, m, wk, wm] = True

    ok = OBS & (INP >= max(min_input, 1e-12))
    with np.errstate(divide="ignore", invalid="ignore"):
        W = ((SEL + pseudocount) / INP) / wt_ratio
        Y = np.log2(W)
    Y[~ok] = np.nan
    return Y, INP, SEL, OBS, ok, wt_ratio, wt_res, pos_list


def double_center(M, mask):
    """Least-squares additive (grand+row+col) fit on observed cells; return residual.

    Missing cells are returned as 0 residual, which is their additive expectation.
    With Olson's 100% coverage this affects almost nothing; it is reported anyway.
    """
    X = np.where(mask, M, 0.0)
    r = np.zeros(M.shape[0]); c = np.zeros(M.shape[1]); g = 0.0
    n = mask.sum()
    if n == 0:
        return np.zeros_like(X), 0.0
    g = X.sum() / n
    for _ in range(50):
        R = np.where(mask, M - g - r[:, None] - c[None, :], 0.0)
        dr = R.sum(1) / np.maximum(mask.sum(1), 1)
        r = r + dr
        R = np.where(mask, M - g - r[:, None] - c[None, :], 0.0)
        dc = R.sum(0) / np.maximum(mask.sum(0), 1)
        c = c + dc
        R = np.where(mask, M - g - r[:, None] - c[None, :], 0.0)
        dg = R.sum() / n
        g = g + dg
        if abs(dg) < 1e-12 and np.abs(dr).max() < 1e-12 and np.abs(dc).max() < 1e-12:
            break
    E = np.where(mask, M - g - r[:, None] - c[None, :], 0.0)
    return E, float((E ** 2).sum())


def ranks_at(E, levels=(0.90, 0.95, 0.99)):
    sv = np.linalg.svd(E, compute_uv=False)
    e = sv ** 2
    tot = e.sum()
    if tot <= 0:
        return [np.nan] * len(levels), 0.0, np.nan
    cs = np.cumsum(e) / tot
    out = [int(np.searchsorted(cs, L) + 1) for L in levels]
    pr = float((e.sum() ** 2) / (e ** 2).sum())   # participation ratio = effective rank
    return out, float(tot), pr


def analyse(Y, ok, label, nshuffle=20, verbose=True):
    NP = Y.shape[0]
    rows = []
    for k in range(NP):
        for m in range(k + 1, NP):
            M = Y[k, m]; msk = ok[k, m] & np.isfinite(M)
            if msk.sum() < 200:
                continue
            E, energy = double_center(M, msk)
            (r90, r95, r99), tot, pr = ranks_at(E)
            # shuffled control: same entry distribution, structure destroyed
            sh90 = []
            vals = E[msk]
            for _ in range(nshuffle):
                Es = np.zeros_like(E)
                Es[msk] = rng.permutation(vals)
                Es2, _ = double_center(Es, msk)
                (s90, _, _), _, _ = ranks_at(Es2)
                sh90.append(s90)
            rows.append(dict(i=k, j=m, n_obs=int(msk.sum()), energy=energy,
                             r90=r90, r95=r95, r99=r99, eff_rank=pr,
                             shuf_r90=float(np.mean(sh90))))
    r90 = np.array([r["r90"] for r in rows], float)
    r95 = np.array([r["r95"] for r in rows], float)
    r99 = np.array([r["r99"] for r in rows], float)
    sh = np.array([r["shuf_r90"] for r in rows], float)
    eff = np.array([r["eff_rank"] for r in rows], float)
    if verbose:
        print("\n--- %s ---" % label)
        print("   pairs analysed: %d" % len(rows))
        print("   rank@90%%  median=%.1f  mean=%.2f  IQR=[%.0f,%.0f]  min=%d max=%d"
              % (np.median(r90), r90.mean(), np.percentile(r90, 25), np.percentile(r90, 75),
                 r90.min(), r90.max()))
        print("   rank@95%%  median=%.1f   rank@99%%  median=%.1f" % (np.median(r95), np.median(r99)))
        print("   effective rank (participation ratio) median=%.2f" % np.median(eff))
        print("   SHUFFLED control rank@90%% median=%.1f   (observed %.1f)"
              % (np.median(sh), np.median(r90)))
        print("   fraction of pairs with rank@90%% <= 3 : %.3f" % float((r90 <= 3).mean()))
    return rows, dict(
        n_pairs=len(rows),
        r90_median=float(np.median(r90)), r90_mean=float(r90.mean()),
        r90_q25=float(np.percentile(r90, 25)), r90_q75=float(np.percentile(r90, 75)),
        r90_min=int(r90.min()), r90_max=int(r90.max()),
        r95_median=float(np.median(r95)), r99_median=float(np.median(r99)),
        eff_rank_median=float(np.median(eff)),
        shuffled_r90_median=float(np.median(sh)),
        frac_r90_le3=float((r90 <= 3).mean()))


def main():
    npz, outp = sys.argv[1], sys.argv[2]
    results = {}

    print("=" * 78)
    print("PRIMARY: pseudocount=1 on selection count, all observed cells")
    Y, INP, SEL, OBS, ok, wt_ratio, wt_res, pos_list = build(npz, 1.0, 0.0)

    # identity check (item 2): subtracting single-mutant effects first changes nothing
    k, m = 0, 1
    M = Y[k, m]; msk = ok[k, m] & np.isfinite(M)
    E1, _ = double_center(M, msk)
    wk, wm = wt_res[k], wt_res[m]
    M2 = M - M[:, wm][:, None] - M[wk, :][None, :]
    E2, _ = double_center(M2, msk)
    ident = float(np.abs(E1 - E2)[msk].max())
    print("   identity check |double_center(Y) - double_center(Y - singles)| max = %.3e" % ident)
    results["identity_check_max_abs_diff"] = ident

    rows, summ = analyse(Y, ok, "PRIMARY (pseudocount=1, all cells)")
    results["primary"] = summ
    results["primary_rows"] = rows

    # ---- item 4 sensitivity analyses ----
    print("\n" + "=" * 78)
    print("SENSITIVITY")
    for pc in (0.5, 2.0):
        Yp, _, _, _, okp, *_ = build(npz, pc, 0.0)
        _, s = analyse(Yp, okp, "pseudocount=%g" % pc, nshuffle=5)
        results["pseudocount_%g" % pc] = s
    for mi in (10.0, 50.0, 100.0):
        Ym, _, _, _, okm, *_ = build(npz, 1.0, mi)
        _, s = analyse(Ym, okm, "min input count >= %g" % mi, nshuffle=5)
        results["min_input_%g" % mi] = s

    # drop-zero-selection variant: exclude cells whose selection count is 0
    Yz, INPz, SELz, OBSz, okz, *_ = build(npz, 1.0, 0.0)
    okz2 = okz & (SELz > 0)
    _, s = analyse(Yz, okz2, "cells with selection_count > 0 only", nshuffle=5)
    results["drop_zero_selection"] = s

    json.dump(results, open(outp, "w"), indent=2)
    print("\nwrote %s" % outp)


if __name__ == "__main__":
    main()
