"""Cross-check: recompute the headline rank statistic using the SHARED module
(src/strandxai/step11b) rather than the copies embedded in olson_rank.py.

If the two disagree, one of them is wrong. Run after olson_rank.py.

Usage: olson_verify_module.py <npz> <expected_median_rank90>
"""
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/analysis/", 1)[0] + "/src")
from strandxai.step11b import double_center, ranks_at  # noqa: E402

NA, NP = 20, 55


def main():
    npz = sys.argv[1]
    expected = float(sys.argv[2])
    d = np.load(npz)
    wt_ratio = float(d["wt_sel"]) / float(d["wt_inp"])
    pidx = {p: k for k, p in enumerate(range(2, 57))}
    PC = 1.0

    INP = np.zeros((NP, NP, NA, NA))
    SEL = np.zeros((NP, NP, NA, NA))
    OBS = np.zeros((NP, NP, NA, NA), bool)
    wt_res = np.full(NP, -1, np.int8)
    for p, w in zip(d["s_pos"], d["s_wtaa"]):
        wt_res[pidx[int(p)]] = w
    s_i = np.array([pidx[int(p)] for p in d["s_pos"]])
    s_a = d["s_aa"].astype(int)
    i1 = np.array([pidx[int(p)] for p in d["d1p"]])
    a1 = d["d1a"].astype(int)
    i2 = np.array([pidx[int(p)] for p in d["d2p"]])
    a2 = d["d2a"].astype(int)
    sw = i1 > i2
    I1 = np.where(sw, i2, i1); I2 = np.where(sw, i1, i2)
    A1 = np.where(sw, a2, a1); A2 = np.where(sw, a1, a2)
    INP[I1, I2, A1, A2] = d["d_inp"]
    SEL[I1, I2, A1, A2] = d["d_sel"]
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
    with np.errstate(divide="ignore", invalid="ignore"):
        Y = np.log2(((SEL + PC) / np.maximum(INP, 1e-12)) / wt_ratio)
    Y[~OBS] = np.nan

    r90 = []
    for k in range(NP):
        for m in range(k + 1, NP):
            msk = OBS[k, m] & np.isfinite(Y[k, m])
            if msk.sum() < 200:
                continue
            E, _ = double_center(Y[k, m], msk)
            r90.append(ranks_at(E)[0][0])
    med = float(np.median(r90))
    print("module-based median rank@90%% over %d pairs = %.2f" % (len(r90), med))
    print("expected (from olson_rank.py)              = %.2f" % expected)
    if abs(med - expected) > 1e-9:
        print("MISMATCH")
        raise SystemExit(1)
    print("MATCH - the shared module reproduces the headline statistic")


if __name__ == "__main__":
    main()
