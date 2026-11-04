"""Why did Step 11 (Wu 2016) report rank 1-3 while Step 11b (Olson) reports 7?

The hotspot hypothesis was refuted: the Wu positions rank as typical pairs within Olson.
The remaining candidate is a transform difference I introduced myself --
Step 11 analysed Wu's landscape on RAW fitness, Step 11b uses LOG2 fitness.
A landscape that is mostly dead is nearly binary on a linear scale, and a near-binary
matrix is close to rank 1.

This recomputes the Olson ranks on raw fitness and on log2 fitness, same pairs, same
pipeline, so the transform is the only thing that differs.

Usage: olson_transform_diagnostic.py <npz> <out.json>
"""
import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/analysis/", 1)[0] + "/src")
from strandxai.step11b import double_center, ranks_at  # noqa: E402

NA, NP = 20, 55


def tables(npz, pseudocount=1.0):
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
    raw = (SEL / np.maximum(INP, 1e-12)) / wt_ratio
    with np.errstate(divide="ignore", invalid="ignore"):
        log2 = np.log2(((SEL + pseudocount) / np.maximum(INP, 1e-12)) / wt_ratio)
    raw[~OBS] = np.nan
    log2[~OBS] = np.nan
    return raw, log2, OBS


def ranks_over_pairs(T, OBS):
    out = []
    for k in range(NP):
        for m in range(k + 1, NP):
            msk = OBS[k, m] & np.isfinite(T[k, m])
            if msk.sum() < 200:
                continue
            E, _ = double_center(T[k, m], msk)
            (r90, r95, r99), tot, pr = ranks_at(E)
            out.append((r90, r95, r99, pr))
    a = np.array(out, float)
    return a


def main():
    npz, outp = sys.argv[1], sys.argv[2]
    raw, log2, OBS = tables(npz)

    # how dead is the Olson landscape on a linear scale?
    vals = raw[OBS]
    dead = float((vals < 0.01).mean())
    print("Olson doubles+singles: fraction with raw fitness < 0.01 = %.3f" % dead)

    res = {}
    for name, T in (("raw fitness (Step 11 transform)", raw),
                    ("log2 fitness (Step 11b transform)", log2)):
        a = ranks_over_pairs(T, OBS)
        print("\n%s  -- %d pairs" % (name, len(a)))
        print("   rank@90%% median=%.1f  IQR=[%.0f,%.0f]  frac<=3=%.3f"
              % (np.median(a[:, 0]), np.percentile(a[:, 0], 25),
                 np.percentile(a[:, 0], 75), (a[:, 0] <= 3).mean()))
        print("   rank@95%% median=%.1f   rank@99%% median=%.1f   eff rank median=%.2f"
              % (np.median(a[:, 1]), np.median(a[:, 2]), np.median(a[:, 3])))
        res[name] = {
            "n_pairs": int(len(a)),
            "r90_median": float(np.median(a[:, 0])),
            "r90_q25": float(np.percentile(a[:, 0], 25)),
            "r90_q75": float(np.percentile(a[:, 0], 75)),
            "r90_frac_le3": float((a[:, 0] <= 3).mean()),
            "r95_median": float(np.median(a[:, 1])),
            "r99_median": float(np.median(a[:, 2])),
            "eff_rank_median": float(np.median(a[:, 3])),
        }
    res["fraction_raw_fitness_below_0.01"] = dead
    json.dump(res, open(outp, "w"), indent=2)
    print("\nwrote %s" % outp)


if __name__ == "__main__":
    main()
