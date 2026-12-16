"""Step 11D.3 - corrected reassessment of the Donohue MPRA interaction endpoint.

Fixes the five defects confirmed by independent review (configs/step11d3.json):
  D  exactly equal disjoint barcode sets (11D.2 used a[:n//2], a[n//2:])
  C  a 2x2 sharing factorial separating the shared denominator from
     barcode-specific RNA effects
  A  a measured barcode-depth curve with a TESTED measurement-error model,
     instead of reporting a half-depth number as a full-depth one
  E  cluster bootstrap over motif-pair groups, splits averaged within resample
  B  every reported quantity labelled EMPIRICAL or MODEL-DEPENDENT

Adds the published (reconstructed) normalization arm.
"""
import sys, os, math, csv, json, collections
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from strandxai.step11d2.common import ASSAY, INPUT_COL, parse_id, load_matrix
from strandxai.step11d2.reliability import pearson, lin_ccc, agreement

CODE_ORDER = ('11', '10', '01', '00')
SIGNS = np.array([+1.0, -1.0, -1.0, +1.0])


def equal_halves(idx, rng):
    """Two DISJOINT sets of EXACTLY equal size (fixes defect D)."""
    a = list(idx)
    rng.shuffle(a)
    h = len(a) // 2
    return a[:h], a[h:2 * h]


def subsets(idx, m, rng):
    """Two disjoint subsets of exactly m barcodes each, or None if too few."""
    a = list(idx)
    if len(a) < 2 * m:
        return None
    rng.shuffle(a)
    return a[:m], a[m:2 * m]


# --------------------------------------------------------------- arms
class ArmOriginal:
    """11D.2 processing: log2(cpm_RNA + a) - log2(cpm_input + a), counts summed.

    ALTERNATIVE processing introduced by our study, not the published one.
    The denominator is an explicit aggregate, so the RNA barcode set and the
    denominator barcode set can be varied independently - this is the arm the
    2x2 factorial needs.
    """
    name = 'O_original_11d2'
    separable_input = True

    def __init__(self, data, alpha=1.0):
        self.cpm, self.in_col, self.alpha = data.cpm, data.in_col, alpha

    def rna(self, idx, cols):
        return self.cpm[np.asarray(idx), :][:, cols].sum(axis=0)

    def inp(self, idx):
        return float(self.cpm[np.asarray(idx), self.in_col].sum())

    def combine(self, r, i):
        return np.log2(r + self.alpha) - np.log2(i + self.alpha)


class ArmPublished:
    """Reconstructed published processing (Donohue et al. STAR Methods).

    'MPRA counts were multiplied by the plasmid fractions, converted to
    fractions, then multiplied by the total count across the MPRA library for
    the sample. These processed counts were then run through the regularized
    log transformation (rlog) from DESeq2.'

    PUBLISHED procedure, RECONSTRUCTED implementation. `op` carries the two
    readings of the ambiguous first step. Normalization is PER BARCODE, so the
    denominator is tied to its own barcode and cannot be varied independently;
    this arm therefore supports SS/DD only, not the full 2x2.
    """
    separable_input = False

    def __init__(self, data, op='divide', transform='log2', alpha=1.0):
        self.op, self.transform = op, transform
        self.name = f'P_published_{op}_{transform}'
        counts = data.counts
        plasmid = counts[:, data.in_col].astype(float)
        pf = plasmid / plasmid.sum()
        with np.errstate(divide='ignore', invalid='ignore'):
            if op == 'divide':
                x = counts / np.where(pf > 0, pf, np.nan)[:, None]
            elif op == 'multiply':
                x = counts * pf[:, None]
            else:
                raise ValueError(op)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        colsum = x.sum(axis=0)
        proc = x / np.where(colsum > 0, colsum, 1.0)[None, :] * counts.sum(axis=0)[None, :]
        if transform == 'log2':
            self.v = np.log2(proc + alpha)
        elif transform == 'shrunk':
            # variance-stabilising surrogate for rlog: damps low-count noise
            self.v = np.arcsinh(np.sqrt(np.maximum(proc, 0.0) / alpha)) / math.log(2)
        else:
            raise ValueError(transform)

    def rna(self, idx, cols):
        return self.v[np.asarray(idx), :][:, cols].mean(axis=0)

    def inp(self, idx):
        return 0.0

    def combine(self, r, i):
        return r


# --------------------------------------------------------------- data
class D3Data:
    def __init__(self, count_path, min_input=10):
        samples, rows = load_matrix(count_path)
        self.samples = samples
        self.si = {s: i for i, s in enumerate(samples)}
        self.in_col = self.si[INPUT_COL]
        M = np.zeros((len(rows), len(samples)))
        for r, (_, vals) in enumerate(rows):
            for c, v in enumerate(vals):
                M[r, c] = 0.0 if v is None else v
        self.counts = M
        self.cpm = M / M.sum(axis=0)[None, :] * 1e6
        self.groups = collections.defaultdict(dict)
        for r, (rid, _) in enumerate(rows):
            p = parse_id(rid)
            if p is None or M[r, self.in_col] < min_input:
                continue
            self.groups[(p['tf_pair'], p['source_cell'], p['instance'])] \
                .setdefault(p['code'], []).append(r)
        self.eligible = sorted(k for k, g in self.groups.items()
                               if all(c in g and g[c] for c in CODE_ORDER))


def _tabulate(d, arm, insts, pick, cols):
    """R[n,4,2,ncol] RNA aggregates and I[n,4,2] denominator aggregates."""
    n = len(insts)
    R = np.zeros((n, 4, 2, len(cols)))
    I = np.zeros((n, 4, 2))
    for a, k in enumerate(insts):
        for b, c in enumerate(CODE_ORDER):
            for h in (0, 1):
                s = pick[k][c][h]
                R[a, b, h] = arm.rna(s, cols)
                I[a, b, h] = arm.inp(s)
    return R, I


def _D(arm, R, I, rna_h, in_h, col):
    """Interaction contrast with chosen RNA half and denominator half."""
    y = arm.combine(R[:, :, rna_h, col], I[:, :, in_h])
    return y @ SIGNS


# --------------------------------------------------------------- factorial
CONDS_FULL = ('SS', 'DS', 'SD', 'DD')
CONDS_MIN = ('SS', 'DD')
# (rna half for rep j, denominator half for rep j); rep i is always (0, 0)
CONDMAP = {'SS': (0, 0), 'DS': (1, 0), 'SD': (0, 1), 'DD': (1, 1)}


def sharing_factorial(d, arm, n_splits, seed, min_bc=4, also_activity=False):
    """SS / DS / SD / DD at identical barcode depth (review item C).

      SS  rep j uses S1 RNA, S1 denominator   (fully shared - usual computation)
      DS  rep j uses S2 RNA, S1 denominator   (barcodes differ only)
      SD  rep j uses S1 RNA, S2 denominator   (denominator differs only)
      DD  rep j uses S2 RNA, S2 denominator   (the 11D.2 contrast)
    """
    insts = [k for k in d.eligible if all(len(d.groups[k][c]) >= min_bc for c in CODE_ORDER)]
    conds = CONDS_FULL if arm.separable_input else CONDS_MIN
    cols = list(range(len(d.samples)))
    groups = np.array([hash(k[0]) for k in insts])          # motif-pair clusters
    pairs = {}
    for s in range(n_splits):
        rng = np.random.default_rng(seed + s)
        pick = {k: {c: equal_halves(d.groups[k][c], rng) for c in CODE_ORDER} for k in insts}
        R, I = _tabulate(d, arm, insts, pick, cols)
        for cell, cnames in ASSAY.items():
            ci = [d.si[c] for c in cnames]
            for a in range(3):
                for b in range(a + 1, 3):
                    xi = _D(arm, R, I, 0, 0, ci[a])
                    for cond in conds:
                        rh, ih = CONDMAP[cond]
                        pairs[(s, cell, a, b, cond)] = (xi, _D(arm, R, I, rh, ih, ci[b]))
                    if also_activity:
                        yi = arm.combine(R[:, :, 0, ci[a]], I[:, :, 0]).mean(axis=1)
                        for cond in conds:
                            rh, ih = CONDMAP[cond]
                            yj = arm.combine(R[:, :, rh, ci[b]], I[:, :, ih]).mean(axis=1)
                            pairs[(s, cell, a, b, 'Y_' + cond)] = (yi, yj)
    return pairs, insts, groups, conds


def summarize(pairs, conds, prefix=''):
    """Point estimates: mean over splits and replicate pairs, cells equal-weight."""
    out = {}
    for cond in conds:
        per_cell = collections.defaultdict(list)
        for (s, cell, a, b, c), (x, y) in pairs.items():
            if c == prefix + cond:
                per_cell[cell].append(pearson(x, y))
        if not per_cell:
            continue
        cm = {c: float(np.mean(v)) for c, v in per_cell.items()}
        out[cond] = {'per_cell': cm, 'equal_weight_mean': float(np.mean(list(cm.values())))}
    return out


def _rowwise_r(X, Y):
    """Row-wise Pearson r for stacked arrays (K, n)."""
    xm = X - X.mean(axis=1, keepdims=True)
    ym = Y - Y.mean(axis=1, keepdims=True)
    num = (xm * ym).sum(axis=1)
    den = np.sqrt((xm ** 2).sum(axis=1) * (ym ** 2).sum(axis=1))
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(den > 0, num / den, np.nan)


def cluster_bootstrap(pairs, groups, conds, n_boot, seed, prefix='', agg=None):
    """Resample MOTIF-PAIR groups; splits averaged WITHIN each resample.

    Fixes defect E: 11D.2 took percentiles across 360 dependent rows, which is
    a descriptive spread of a repeated measurement, not a sampling interval
    for a population of motif combinations.

    `agg` optionally maps instance-level vectors to another unit (e.g. the
    motif-combination level) before correlating.
    """
    uniq = np.unique(groups)
    idx_by_g = {g: np.flatnonzero(groups == g) for g in uniq}
    stack, cells = {}, {}
    for cond in conds:
        ks = sorted([k for k in pairs if k[4] == prefix + cond])
        if not ks:
            continue
        stack[cond] = (np.array([pairs[k][0] for k in ks]),
                       np.array([pairs[k][1] for k in ks]))
        cells[cond] = np.array([k[1] for k in ks])
    rng = np.random.default_rng(seed)
    draws = collections.defaultdict(list)
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        sel = np.concatenate([idx_by_g[g] for g in pick])
        gsel = np.concatenate([np.full(len(idx_by_g[g]), i) for i, g in enumerate(pick)])
        cur = {}
        for cond in stack:
            X, Y = stack[cond][0][:, sel], stack[cond][1][:, sel]
            if agg is not None:
                X, Y = agg(X, gsel), agg(Y, gsel)
            r = _rowwise_r(X, Y)
            per_cell = [np.nanmean(r[cells[cond] == c]) for c in np.unique(cells[cond])]
            cur[cond] = float(np.nanmean(per_cell))
            draws[cond].append(cur[cond])
        if 'SS' in cur and 'DD' in cur:
            draws['reduction_SS_minus_DD'].append(cur['SS'] - cur['DD'])
        if 'SD' in cur and 'DS' in cur:
            draws['denominator_contribution_SS_minus_SD'].append(cur['SS'] - cur['SD'])
            draws['barcode_contribution_SS_minus_DS'].append(cur['SS'] - cur['DS'])
    return {k: {'mean': float(np.nanmean(v)),
                'ci_lo': float(np.nanpercentile(v, 2.5)),
                'ci_hi': float(np.nanpercentile(v, 97.5)),
                'n_boot': len(v), 'n_clusters': int(len(uniq))}
            for k, v in draws.items()}


def aggregate_by_group(V, gsel):
    """Mean within each motif-pair group: (K, n) -> (K, n_groups), vectorised."""
    ng = int(gsel.max()) + 1
    cnt = np.maximum(np.bincount(gsel, minlength=ng).astype(float), 1.0)
    W = np.zeros((V.shape[1], ng))
    W[np.arange(V.shape[1]), gsel] = 1.0
    return (V @ W) / cnt[None, :]


# --------------------------------------------------------------- depth
def depth_curve(d, arm, sizes, n_splits, seed, max_inst=None):
    """DD and SS correlation vs barcodes per configuration (review item A).

    All depths use the SAME instance set - those with at least 2*max(sizes)
    barcodes in every configuration - so m is not confounded with which
    instances qualify. (A per-m eligibility rule would change the cohort as
    well as the depth, and the resulting curve would not be a depth curve.)
    """
    need = 2 * max(sizes)
    insts = [k for k in d.eligible if all(len(d.groups[k][c]) >= need for c in CODE_ORDER)]
    if len(insts) < 50:
        return [], insts
    if max_inst and len(insts) > max_inst:
        insts = insts[:max_inst]
    cols = list(range(len(d.samples)))
    rows = []
    for m in sizes:
        for s in range(n_splits):
            rng = np.random.default_rng(seed + 1000 * m + s)
            pick = {k: {c: subsets(d.groups[k][c], m, rng) for c in CODE_ORDER} for k in insts}
            R, I = _tabulate(d, arm, insts, pick, cols)
            for cell, cnames in ASSAY.items():
                ci = [d.si[c] for c in cnames]
                for a in range(3):
                    for b in range(a + 1, 3):
                        xi = _D(arm, R, I, 0, 0, ci[a])
                        rows.append({'m_barcodes': m, 'split': s, 'cell_type': cell,
                                     'rep_i': cnames[a], 'rep_j': cnames[b],
                                     'n_instances': len(insts),
                                     'r_DD': pearson(xi, _D(arm, R, I, 1, 1, ci[b])),
                                     'r_SS': pearson(xi, _D(arm, R, I, 0, 0, ci[b]))})
    return rows, insts


def fit_depth_model(ms, rs):
    """r(m) = vT/(vT + s2/m)  <=>  1/r = 1 + (s2/vT)/m, LINEAR in 1/m.

    Returns diagnostics so linearity is JUDGED before any extrapolation is used.
    MODEL-DEPENDENT.
    """
    ms = np.asarray(ms, float); rs = np.asarray(rs, float)
    ok = np.isfinite(ms) & np.isfinite(rs) & (rs > 1e-9)
    if ok.sum() < 3:
        return {'status': 'INSUFFICIENT_POINTS', 'n_points': int(ok.sum())}
    x, y = 1.0 / ms[ok], 1.0 / rs[ok]
    A = np.vstack([np.ones_like(x), x]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    ss_res = float(((y - pred) ** 2).sum()); ss_tot = float(((y - y.mean()) ** 2).sum())
    if ss_tot <= 1e-15:
        return {'status': 'DEGENERATE_CONSTANT', 'degenerate_constant': True,
                'n_points': int(ok.sum()),
                'note': 'r does not vary with depth; the 1/m model is untestable here'}
    return {'status': 'FITTED', 'intercept': float(coef[0]),
            'slope_s2_over_vT': float(coef[1]),
            'r2_of_linearisation': 1 - ss_res / ss_tot if ss_tot > 0 else float('nan'),
            'n_points': int(ok.sum()),
            'max_abs_residual': float(np.abs(y - pred).max()),
            'm_used': ms[ok].tolist(), 'r_used': rs[ok].tolist()}


def predict_depth(fit, m):
    if fit.get('status') != 'FITTED':
        return float('nan')
    inv = fit['intercept'] + fit['slope_s2_over_vT'] / m
    return float(1.0 / inv) if inv > 0 else float('nan')
