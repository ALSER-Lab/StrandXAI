"""Step 11D.4 - individual motif effect reliability.

Reuses the corrected Step 11D.3 infrastructure unchanged (equal-depth disjoint
barcode sets, matched shared controls, cluster bootstrap over motif pairs).

Everything is a function of the four configuration activities
Y = (Y11, Y10, Y01, Y00), so the collector stores Y per replicate and every
endpoint is derived from it. That keeps the algebraic dependencies explicit and
lets the bootstrap recompute any endpoint cheaply.
"""
import sys, os, math, collections
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from strandxai.step11d3 import reassess as X
from strandxai.step11d2.common import ASSAY

CODE_ORDER = X.CODE_ORDER                      # ('11','10','01','00')

# linear contrasts over (Y11, Y10, Y01, Y00)
CONTRASTS = {
    'A_given_B_absent':  np.array([0.0,  1.0,  0.0, -1.0]),   # Y10 - Y00
    'A_given_B_present': np.array([1.0,  0.0, -1.0,  0.0]),   # Y11 - Y01
    'B_given_A_absent':  np.array([0.0,  0.0,  1.0, -1.0]),   # Y01 - Y00
    'B_given_A_present': np.array([1.0, -1.0,  0.0,  0.0]),   # Y11 - Y10
    'A_marginal':        np.array([0.5,  0.5, -0.5, -0.5]),
    'B_marginal':        np.array([0.5, -0.5,  0.5, -0.5]),
    'T_total':           np.array([1.0,  0.0,  0.0, -1.0]),   # A+B
    'S_signed_diff':     np.array([0.0,  1.0, -1.0,  0.0]),   # A-B
    'D_interaction':     np.array([1.0, -1.0, -1.0,  1.0]),
}
CONTINUOUS = ['A_marginal', 'B_marginal', 'S_signed_diff', 'abs_diff', 'T_total',
              'A_given_B_absent', 'A_given_B_present', 'B_given_A_absent',
              'B_given_A_present', 'D_interaction']
BINARY = ['winner_larger_abs', 'direction_A', 'direction_B']


def endpoint(Y, name):
    """Derive an endpoint from Y of shape (n, 4). Returns (n,) float or bool."""
    if name in CONTRASTS:
        return Y @ CONTRASTS[name]
    A = Y @ CONTRASTS['A_marginal']
    B = Y @ CONTRASTS['B_marginal']
    if name == 'abs_diff':
        return np.abs(A) - np.abs(B)
    if name == 'winner_larger_abs':
        return (np.abs(A) - np.abs(B)) > 0           # True = A wins
    if name == 'direction_A':
        return A > 0
    if name == 'direction_B':
        return B > 0
    raise ValueError(name)


# ------------------------------------------------------------------ collect
def collect(d, arm, n_splits, seed, min_bc=4, conds=('SS', 'DD', 'DS', 'SD')):
    """Store Y per replicate for every split/cell/replicate-pair/condition."""
    insts = [k for k in d.eligible if all(len(d.groups[k][c]) >= min_bc for c in CODE_ORDER)]
    use = [c for c in conds if c in ('SS', 'DD') or arm.separable_input]
    cols = list(range(len(d.samples)))
    groups = np.array([hash(k[0]) for k in insts])
    out = {}
    for s in range(n_splits):
        rng = np.random.default_rng(seed + s)
        pick = {k: {c: X.equal_halves(d.groups[k][c], rng) for c in CODE_ORDER} for k in insts}
        R, I = X._tabulate(d, arm, insts, pick, cols)
        for cell, cnames in ASSAY.items():
            ci = [d.si[c] for c in cnames]
            for a in range(3):
                for b in range(a + 1, 3):
                    Yi = arm.combine(R[:, :, 0, ci[a]], I[:, :, 0]).astype(np.float32)
                    for cond in use:
                        rh, ih = X.CONDMAP[cond]
                        Yj = arm.combine(R[:, :, rh, ci[b]], I[:, :, ih]).astype(np.float32)
                        out[(s, cell, a, b, cond)] = (Yi, Yj)
    return out, insts, groups


# ------------------------------------------------------------------ agreement
def kappa_stats(wi, wj):
    """Chance-corrected agreement for two binary labellings, with the
    companions the plan makes mandatory."""
    wi = np.asarray(wi, bool); wj = np.asarray(wj, bool)
    n = len(wi)
    if n == 0:
        return {k: float('nan') for k in
                ('raw_agreement', 'kappa', 'chance_agreement', 'majority_baseline',
                 'prevalence_A_i', 'prevalence_A_j', 'n')}
    p_o = float((wi == wj).mean())
    pi, pj = float(wi.mean()), float(wj.mean())
    p_e = pi * pj + (1 - pi) * (1 - pj)
    k = (p_o - p_e) / (1 - p_e) if (1 - p_e) > 1e-12 else float('nan')
    return {'raw_agreement': p_o, 'kappa': k, 'chance_agreement': p_e,
            'majority_baseline': max(pi, 1 - pi),
            'prevalence_A_i': pi, 'prevalence_A_j': pj, 'n': n}


def summarise(pairs, names, conds, tie_band=0.0):
    """Point estimates per endpoint and condition, equal weight across cell types."""
    res = {}
    for name in names:
        binary = name in BINARY
        for cond in conds:
            per_cell = collections.defaultdict(list)
            for (s, cell, a, b, c), (Yi, Yj) in pairs.items():
                if c != cond:
                    continue
                vi, vj = endpoint(Yi, name), endpoint(Yj, name)
                if binary:
                    if tie_band > 0:
                        A = Yi @ CONTRASTS['A_marginal']; B = Yi @ CONTRASTS['B_marginal']
                        keep = np.abs(np.abs(A) - np.abs(B)) >= tie_band
                        vi, vj = vi[keep], vj[keep]
                    per_cell[cell].append(kappa_stats(vi, vj))
                else:
                    per_cell[cell].append(X.pearson(vi, vj))
            if not per_cell:
                continue
            if binary:
                cm = {c: {k: float(np.mean([d[k] for d in v])) for k in v[0]}
                      for c, v in per_cell.items()}
                res[(name, cond)] = {
                    'per_cell': cm,
                    **{k: float(np.mean([cm[c][k] for c in cm])) for k in next(iter(cm.values()))}}
            else:
                cm = {c: float(np.mean(v)) for c, v in per_cell.items()}
                res[(name, cond)] = {'per_cell': cm,
                                     'equal_weight_mean': float(np.mean(list(cm.values())))}
    return res


# ------------------------------------------------------------------ bootstrap
def bootstrap(pairs, groups, names, cond, n_boot, seed, tie_band=0.0):
    """Cluster bootstrap over motif-pair groups; splits averaged within resample."""
    uniq = np.unique(groups)
    idx_by_g = {g: np.flatnonzero(groups == g) for g in uniq}
    keys = sorted([k for k in pairs if k[4] == cond])
    cells = np.array([k[1] for k in keys])
    # pre-derive every endpoint once
    derived = {}
    for name in names:
        vi = np.array([endpoint(pairs[k][0], name) for k in keys])
        vj = np.array([endpoint(pairs[k][1], name) for k in keys])
        derived[name] = (vi, vj)
    tie_ref = np.array([np.abs(pairs[k][0] @ CONTRASTS['A_marginal'])
                        - np.abs(pairs[k][0] @ CONTRASTS['B_marginal']) for k in keys])
    rng = np.random.default_rng(seed)
    draws = collections.defaultdict(list)
    ucells = np.unique(cells)
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        sel = np.concatenate([idx_by_g[g] for g in pick])
        for name in names:
            vi, vj = derived[name][0][:, sel], derived[name][1][:, sel]
            if name in BINARY:
                # vectorised across rows; a tie band becomes a per-row weight mask
                if tie_band > 0:
                    w = (np.abs(tie_ref[:, sel]) >= tie_band).astype(float)
                else:
                    w = np.ones_like(vi, dtype=float)
                nw = np.maximum(w.sum(axis=1), 1.0)
                agree = ((vi == vj) * w).sum(axis=1) / nw
                pi = (vi * w).sum(axis=1) / nw
                pj = (vj * w).sum(axis=1) / nw
                p_e = pi * pj + (1 - pi) * (1 - pj)
                with np.errstate(divide='ignore', invalid='ignore'):
                    kap = np.where(np.abs(1 - p_e) > 1e-12, (agree - p_e) / (1 - p_e), np.nan)
                draws[name + '|kappa'].append(
                    float(np.nanmean([np.nanmean(kap[cells == c]) for c in ucells])))
                draws[name + '|raw'].append(
                    float(np.nanmean([np.nanmean(agree[cells == c]) for c in ucells])))
            else:
                r = X._rowwise_r(vi, vj)
                draws[name].append(float(np.nanmean([np.nanmean(r[cells == c]) for c in ucells])))
    return {k: {'mean': float(np.nanmean(v)), 'ci_lo': float(np.nanpercentile(v, 2.5)),
                'ci_hi': float(np.nanpercentile(v, 97.5)), 'n_boot': len(v),
                'n_clusters': int(len(uniq))} for k, v in draws.items()}


def verdict(value, lo=None):
    """Pre-registered bands; the conservative side is taken when a CI spans one."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return 'UNDEFINED'
    v = value if lo is None else min(value, lo)
    return 'GO' if v >= 0.50 else ('CONDITIONAL GO' if v >= 0.25 else 'NO-GO')
