"""Proper additive baseline in log space, for comparison with the joint global-epistasis fit.

The joint fit reports variance explained by g(phi). The additive baseline is the
least-squares fit of log-fitness on the same one-hot substitution design WITHOUT g.
(The 'additive' number printed by olson_global_epistasis.py was computed from the
uncalibrated latent trait and is not a valid baseline; this replaces it.)
"""
import sys, json
import numpy as np

NA, NP = 20, 55
d = np.load(sys.argv[1])
wt_ratio = float(d["wt_sel"]) / float(d["wt_inp"])
pidx = {p: k for k, p in enumerate(range(2, 57))}
PC = 1.0

wt_res = np.full(NP, -1, np.int8)
for p, w in zip(d["s_pos"], d["s_wtaa"]):
    wt_res[pidx[int(p)]] = w
col = -np.ones((NP, NA), int); c = 0
for p in range(NP):
    for a in range(NA):
        if a != wt_res[p]:
            col[p, a] = c; c += 1
NPAR = c

s_i = np.array([pidx[int(p)] for p in d["s_pos"]]); s_a = d["s_aa"].astype(int)
y_s = np.log2(((d["s_sel"] + PC) / d["s_inp"]) / wt_ratio)
i1 = np.array([pidx[int(p)] for p in d["d1p"]]); a1 = d["d1a"].astype(int)
i2 = np.array([pidx[int(p)] for p in d["d2p"]]); a2 = d["d2a"].astype(int)
sw = i1 > i2
I1 = np.where(sw, i2, i1); I2 = np.where(sw, i1, i2)
A1 = np.where(sw, a2, a1); A2 = np.where(sw, a1, a2)
y_d = np.log2(((d["d_sel"] + PC) / d["d_inp"]) / wt_ratio)

cs = col[s_i, s_a]; cd1 = col[I1, A1]; cd2 = col[I2, A2]
y = np.concatenate([y_s, y_d])
ns = len(y_s)

# normal equations for an intercept + additive substitution effects
A = np.zeros((NPAR + 1, NPAR + 1)); b = np.zeros(NPAR + 1)
A[0, 0] = len(y); b[0] = y.sum()
np.add.at(A, (0, cs + 1), 1.0); np.add.at(A, (cs + 1, 0), 1.0)
np.add.at(A, (0, cd1 + 1), 1.0); np.add.at(A, (cd1 + 1, 0), 1.0)
np.add.at(A, (0, cd2 + 1), 1.0); np.add.at(A, (cd2 + 1, 0), 1.0)
np.add.at(A, (cs + 1, cs + 1), 1.0)
np.add.at(A, (cd1 + 1, cd1 + 1), 1.0)
np.add.at(A, (cd2 + 1, cd2 + 1), 1.0)
np.add.at(A, (cd1 + 1, cd2 + 1), 1.0)
np.add.at(A, (cd2 + 1, cd1 + 1), 1.0)
np.add.at(b, cs + 1, y_s)
np.add.at(b, cd1 + 1, y_d); np.add.at(b, cd2 + 1, y_d)
A[np.diag_indices_from(A)] += 1e-8
w = np.linalg.solve(A, b)
pred = np.concatenate([w[0] + w[cs + 1], w[0] + w[cd1 + 1] + w[cd2 + 1]])
sse = float(((y - pred) ** 2).sum()); sst = float(((y - y.mean()) ** 2).sum())
ve = 1 - sse / sst
print("ADDITIVE baseline (least squares, log2 fitness, %d params): variance explained = %.4f"
      % (NPAR, ve))
print("   n_obs = %s   SSE = %.1f   SST = %.1f" % (f"{len(y):,}", sse, sst))
json.dump({"additive_variance_explained": ve, "n_parameters": int(NPAR),
           "n_obs": int(len(y)), "sse": sse, "sst": sst},
          open(sys.argv[2], "w"), indent=2)
print("wrote %s" % sys.argv[2])
