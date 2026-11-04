"""Tie-breaker: on RAW fitness the gate would pass (median rank 3.0), on log2 it fails (7.0).

Rank is transform-dependent, so rank alone cannot settle the premise. Held-out
prediction can: if low-rank genuinely captures exploitable structure it should beat
additive on held-out amino-acid combinations in BOTH transforms. This runs the
held-out test on raw fitness, mirroring olson_predict.py which ran it on log2.

Usage: olson_predict_raw.py <npz> <out.json>
"""
import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/analysis/", 1)[0] + "/src")
from strandxai.step11b import additive_fit, hard_impute  # noqa: E402

NA, NP = 20, 55
rng = np.random.default_rng(0)


def tables(npz):
    d = np.load(npz)
    wt_ratio = float(d["wt_sel"]) / float(d["wt_inp"])
    pidx = {p: k for k, p in enumerate(range(2, 57))}
    INP = np.zeros((NP, NP, NA, NA))
    SEL = np.zeros((NP, NP, NA, NA))
    OBS = np.zeros((NP, NP, NA, NA), bool)
    wt_res = np.full(NP, -1, np.int8)
    for p, w in zip(d["s_pos"], d["s_wtaa"]):
        wt_res[pidx[int(p)]] = w
    s_i = np.array([pidx[int(p)] for p in d["s_pos"]])
    s_a = d["s_aa"].astype(int)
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
            INP[k, m, s_a[sk], wm] = d["s_inp"][sk]
            SEL[k, m, s_a[sk], wm] = d["s_sel"][sk]
            OBS[k, m, s_a[sk], wm] = True
            INP[k, m, wk, s_a[sm]] = d["s_inp"][sm]
            SEL[k, m, wk, s_a[sm]] = d["s_sel"][sm]
            OBS[k, m, wk, s_a[sm]] = True
            INP[k, m, wk, wm] = float(d["wt_inp"])
            SEL[k, m, wk, wm] = float(d["wt_sel"])
            OBS[k, m, wk, wm] = True
    raw = (SEL / np.maximum(INP, 1e-12)) / wt_ratio
    raw[~OBS] = np.nan
    return raw, OBS


def main():
    npz, outp = sys.argv[1], sys.argv[2]
    raw, OBS = tables(npz)
    pairs = [(k, m) for k in range(NP) for m in range(k + 1, NP)
             if (OBS[k, m] & np.isfinite(raw[k, m])).sum() >= 200]
    sub = [pairs[i] for i in rng.choice(len(pairs), 150, replace=False)]
    res = {"additive": []}
    for r in (1, 2, 3):
        res[r] = []
    for (k, m) in sub:
        M = raw[k, m]
        msk0 = OBS[k, m] & np.isfinite(M)
        idx = np.argwhere(msk0)
        for _ in range(3):
            perm = rng.permutation(len(idx))
            nho = max(1, int(0.2 * len(idx)))
            ho = idx[perm[:nho]]
            tr = np.zeros_like(msk0)
            tr[tuple(idx[perm[nho:]].T)] = True
            yt = M[tuple(ho.T)]
            ss = float(((yt - yt.mean()) ** 2).sum())
            if ss <= 0:
                continue
            pa = additive_fit(M, tr)[tuple(ho.T)]
            res["additive"].append(1 - float(((yt - pa) ** 2).sum()) / ss)
            for r in (1, 2, 3):
                pz = hard_impute(M, tr, r, iters=20)[tuple(ho.T)]
                res[r].append(1 - float(((yt - pz) ** 2).sum()) / ss)

    add = np.array(res["additive"])
    print("HELD-OUT PREDICTION ON RAW FITNESS (%d pairs x 3 repeats)" % len(sub))
    print("   additive   mean R2 = %.4f   median = %.4f" % (add.mean(), np.median(add)))
    out = {"additive": {"mean_r2": float(add.mean()), "median_r2": float(np.median(add))},
           "paired_gain_over_additive": {}}
    for r in (1, 2, 3):
        v = np.array(res[r]); dv = v - add
        bs = [np.mean(rng.choice(dv, len(dv), replace=True)) for _ in range(2000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        flag = "  * beats additive" if lo > 0 else ""
        print("   rank-%d     mean R2 = %.4f   dR2 = %+.4f  [%+.4f, %+.4f]%s"
              % (r, v.mean(), dv.mean(), lo, hi, flag))
        out["paired_gain_over_additive"]["rank-%d" % r] = {
            "mean_r2": float(v.mean()), "mean_delta_r2": float(dv.mean()),
            "ci95": [float(lo), float(hi)], "beats_additive": bool(lo > 0)}
    json.dump(out, open(outp, "w"), indent=2)
    print("wrote %s" % outp)


if __name__ == "__main__":
    main()
