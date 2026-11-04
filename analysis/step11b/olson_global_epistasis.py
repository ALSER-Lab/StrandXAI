"""Item 5 - does the low-rank structure survive a JOINTLY fitted global-epistasis model?

Model:  y_v = g(phi_v) + noise,   phi_v = sum over mutations in v of beta[p,a]
  - g is monotone, fitted nonparametrically (quantile-binned means + PAVA, linear interp)
  - beta and g are fitted JOINTLY by alternating isotonic fit / Gauss-Newton updates

This is strictly stronger than the Step-11 GB1 check, which took the additive ANOVA
component as the latent trait and then ran isotonic regression once.

Afterwards the per-pair residual matrices are double-centered and their ranks
re-measured. If ranks blow up toward 19, low-rank structure WAS global epistasis.

Usage: olson_global_epistasis.py <npz> <out.json>
"""
import sys, json
import numpy as np

NA, NP = 20, 55


def pava(y, w):
    """Pool-adjacent-violators: weighted isotonic (non-decreasing) fit."""
    y = y.astype(float).copy(); w = w.astype(float).copy()
    vals, wts, idx = [], [], []
    for i in range(len(y)):
        v, ww = y[i], w[i]; n = 1
        while vals and vals[-1] > v:
            pv, pw, pn = vals.pop(), wts.pop(), idx.pop()
            v = (v * ww + pv * pw) / (ww + pw); ww = ww + pw; n = n + pn
        vals.append(v); wts.append(ww); idx.append(n)
    out = np.empty(len(y)); p = 0
    for v, n in zip(vals, idx):
        out[p:p + n] = v; p += n
    return out


class MonotoneG:
    """Monotone, piecewise-linear g fitted on quantile bins of phi."""

    def __init__(self, nbins=200):
        self.nbins = nbins

    def fit(self, phi, y):
        qs = np.linspace(0, 1, self.nbins + 1)
        edges = np.unique(np.quantile(phi, qs))
        if len(edges) < 3:
            edges = np.linspace(phi.min(), phi.max() + 1e-9, 3)
        b = np.clip(np.searchsorted(edges, phi, side="right") - 1, 0, len(edges) - 2)
        nb = len(edges) - 1
        cnt = np.bincount(b, minlength=nb).astype(float)
        sy = np.bincount(b, weights=y, minlength=nb)
        sx = np.bincount(b, weights=phi, minlength=nb)
        keep = cnt > 0
        mx = sx[keep] / cnt[keep]
        my = sy[keep] / cnt[keep]
        self.x = mx
        self.y = pava(my, cnt[keep])
        return self

    def __call__(self, phi):
        return np.interp(phi, self.x, self.y)

    def slope(self, phi):
        k = np.clip(np.searchsorted(self.x, phi) - 1, 0, len(self.x) - 2)
        dx = self.x[k + 1] - self.x[k]
        dy = self.y[k + 1] - self.y[k]
        s = np.where(dx > 0, dy / np.maximum(dx, 1e-12), 0.0)
        return s


def main():
    npz, outp = sys.argv[1], sys.argv[2]
    d = np.load(npz)
    wt_ratio = float(d["wt_sel"]) / float(d["wt_inp"])
    pidx = {p: k for k, p in enumerate(range(2, 57))}
    PC = 1.0

    s_i = np.array([pidx[int(p)] for p in d["s_pos"]]); s_a = d["s_aa"].astype(int)
    y_s = np.log2(((d["s_sel"] + PC) / d["s_inp"]) / wt_ratio)
    i1 = np.array([pidx[int(p)] for p in d["d1p"]]); a1 = d["d1a"].astype(int)
    i2 = np.array([pidx[int(p)] for p in d["d2p"]]); a2 = d["d2a"].astype(int)
    sw = i1 > i2
    I1 = np.where(sw, i2, i1); I2 = np.where(sw, i1, i2)
    A1 = np.where(sw, a2, a1); A2 = np.where(sw, a1, a2)
    y_d = np.log2(((d["d_sel"] + PC) / d["d_inp"]) / wt_ratio)

    # parameter index: (position, amino acid) -> column, only for non-WT residues
    wt_res = np.full(NP, -1, np.int8)
    for p, w in zip(d["s_pos"], d["s_wtaa"]):
        wt_res[pidx[int(p)]] = w
    col = -np.ones((NP, NA), int)
    c = 0
    for p in range(NP):
        for a in range(NA):
            if a != wt_res[p]:
                col[p, a] = c; c += 1
    NPAR = c
    print("additive parameters: %d  (55 positions x 19 substitutions)" % NPAR)

    cs = col[s_i, s_a]
    cd1 = col[I1, A1]; cd2 = col[I2, A2]
    y = np.concatenate([y_s, y_d])
    print("observations: %s singles + %s doubles = %s"
          % (f"{len(y_s):,}", f"{len(y_d):,}", f"{len(y):,}"))

    beta = np.zeros(NPAR)
    beta[cs] = y_s                      # initialise from single-mutant log fitness

    def phi_of(beta):
        return np.concatenate([beta[cs], beta[cd1] + beta[cd2]])

    g = MonotoneG()
    prev = np.inf
    for it in range(25):
        phi = phi_of(beta)
        g.fit(phi, y)
        pred = g(phi)
        resid = y - pred
        sse = float((resid ** 2).sum())
        if it % 5 == 0 or it == 24:
            print("   iter %2d  SSE=%.4f  var explained=%.4f"
                  % (it, sse, 1 - sse / float(((y - y.mean()) ** 2).sum())))
        if abs(prev - sse) / max(prev, 1e-12) < 1e-7:
            break
        prev = sse
        s = g.slope(phi)
        # Gauss-Newton normal equations for the additive parameters
        A = np.zeros((NPAR, NPAR)); b = np.zeros(NPAR)
        ss = s ** 2
        ns = len(y_s)
        np.add.at(A, (cs, cs), ss[:ns])
        np.add.at(b, cs, s[:ns] * resid[:ns])
        sd = ss[ns:]; rd = s[ns:] * resid[ns:]
        np.add.at(A, (cd1, cd1), sd); np.add.at(A, (cd2, cd2), sd)
        np.add.at(A, (cd1, cd2), sd); np.add.at(A, (cd2, cd1), sd)
        np.add.at(b, cd1, rd); np.add.at(b, cd2, rd)
        A[np.diag_indices_from(A)] += 1e-6
        beta = beta + 0.8 * np.linalg.solve(A, b)

    phi = phi_of(beta); g.fit(phi, y); pred = g(phi); resid = y - pred
    ve = 1 - float((resid ** 2).sum()) / float(((y - y.mean()) ** 2).sum())
    ve_add = 1 - float(((y - (phi - phi.mean() + y.mean())) ** 2).sum()) / float(((y - y.mean()) ** 2).sum())
    print("\nJOINT GLOBAL EPISTASIS: variance explained = %.4f" % ve)
    print("   (purely additive latent trait, no g:        %.4f)" % ve_add)

    # ---- rebuild per-pair residual matrices and re-measure rank ----
    R = np.full((NP, NP, NA, NA), np.nan)
    rs, rd_ = resid[:len(y_s)], resid[len(y_s):]
    R[I1, I2, A1, A2] = rd_
    for k in range(NP):
        for m in range(k + 1, NP):
            sel_k = s_i == k; sel_m = s_i == m
            R[k, m, s_a[sel_k], wt_res[m]] = rs[sel_k]
            R[k, m, wt_res[k], s_a[sel_m]] = rs[sel_m]
            R[k, m, wt_res[k], wt_res[m]] = 0.0

    def dcenter(M, msk):
        g0 = M[msk].mean()
        r = np.zeros(M.shape[0]); cc = np.zeros(M.shape[1])
        for _ in range(50):
            E = np.where(msk, M - g0 - r[:, None] - cc[None, :], 0.0)
            r = r + E.sum(1) / np.maximum(msk.sum(1), 1)
            E = np.where(msk, M - g0 - r[:, None] - cc[None, :], 0.0)
            cc = cc + E.sum(0) / np.maximum(msk.sum(0), 1)
            E = np.where(msk, M - g0 - r[:, None] - cc[None, :], 0.0)
            g0 = g0 + E.sum() / msk.sum()
        return np.where(msk, M - g0 - r[:, None] - cc[None, :], 0.0)

    def rank_at(E, L):
        sv = np.linalg.svd(E, compute_uv=False); e = sv ** 2
        if e.sum() <= 0:
            return np.nan
        return int(np.searchsorted(np.cumsum(e) / e.sum(), L) + 1)

    r90, r95, r99 = [], [], []
    for k in range(NP):
        for m in range(k + 1, NP):
            M = R[k, m]; msk = np.isfinite(M)
            if msk.sum() < 200:
                continue
            E = dcenter(M, msk)
            r90.append(rank_at(E, 0.90)); r95.append(rank_at(E, 0.95)); r99.append(rank_at(E, 0.99))
    r90 = np.array(r90, float); r95 = np.array(r95, float); r99 = np.array(r99, float)
    print("\nRESIDUAL AFTER JOINT GLOBAL EPISTASIS, %d pairs" % len(r90))
    print("   rank@90%% median=%.1f  IQR=[%.0f,%.0f]  frac<=3 = %.3f"
          % (np.median(r90), np.percentile(r90, 25), np.percentile(r90, 75), (r90 <= 3).mean()))
    print("   rank@95%% median=%.1f   rank@99%% median=%.1f" % (np.median(r95), np.median(r99)))

    json.dump({"n_parameters": int(NPAR), "n_obs": int(len(y)),
               "joint_global_epistasis_variance_explained": ve,
               "additive_only_variance_explained": ve_add,
               "residual_n_pairs": int(len(r90)),
               "residual_r90_median": float(np.median(r90)),
               "residual_r90_q25": float(np.percentile(r90, 25)),
               "residual_r90_q75": float(np.percentile(r90, 75)),
               "residual_r95_median": float(np.median(r95)),
               "residual_r99_median": float(np.median(r99)),
               "residual_frac_r90_le3": float((r90 <= 3).mean())},
              open(outp, "w"), indent=2)
    print("\nwrote %s" % outp)


if __name__ == "__main__":
    main()
