"""Step 11D.2 part 2 - reliability of the interaction endpoint D.

Implements configs/step11d2.json exactly. D = Y11 - Y10 - Y01 + Y00.
No model, no attribution, no spacing, no strand analysis.
"""
import sys, os, json, csv, collections, math
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from strandxai.step11d2.common import (CFGS, CFG2CODE, ASSAY, INPUT_COL,
                                       parse_id, load_matrix)

CODE_ORDER = ('11', '10', '01', '00')
SIGN = {'11': +1.0, '10': -1.0, '01': -1.0, '00': +1.0}


# ---------------------------------------------------------------- primitives
def contrast(y):
    """D from a mapping code->Y. Sign pattern +1,-1,-1,+1."""
    return sum(SIGN[c] * y[c] for c in CODE_ORDER)


def activity(rna_cpm_sum, in_cpm_sum, alpha, scale='log2'):
    if scale == 'log2':
        return math.log2(rna_cpm_sum + alpha) - math.log2(in_cpm_sum + alpha)
    if scale == 'linear':
        return (rna_cpm_sum + alpha) / (in_cpm_sum + alpha)
    raise ValueError(scale)


def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return float('nan')
    x, y = x[m], y[m]
    sx, sy = x.std(), y.std()
    if sx == 0 or sy == 0:
        return float('nan')
    return float(((x - x.mean()) * (y - y.mean())).mean() / (sx * sy))


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return float('nan')
    return pearson(_rank(x[m]), _rank(y[m]))


def _rank(a):
    order = np.argsort(a, kind='mergesort')
    r = np.empty(len(a), float)
    r[order] = np.arange(len(a), dtype=float)
    # average ties
    _, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    sums = np.zeros(len(cnt)); np.add.at(sums, inv, r)
    return (sums / cnt)[inv]


def lin_ccc(x, y):
    """Lin's concordance correlation coefficient: absolute agreement."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return float('nan')
    x, y = x[m], y[m]
    vx, vy = x.var(), y.var()
    cov = ((x - x.mean()) * (y - y.mean())).mean()
    den = vx + vy + (x.mean() - y.mean()) ** 2
    return float(2 * cov / den) if den > 0 else float('nan')


def agreement(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    d = x - y
    return {
        'n': int(m.sum()),
        'pearson': pearson(x, y), 'spearman': spearman(x, y), 'lin_ccc': lin_ccc(x, y),
        'mean_abs_diff': float(np.abs(d).mean()) if len(d) else float('nan'),
        'rmse': float(np.sqrt((d ** 2).mean())) if len(d) else float('nan'),
        'ba_bias': float(d.mean()) if len(d) else float('nan'),
        'ba_loa_lo': float(d.mean() - 1.96 * d.std()) if len(d) else float('nan'),
        'ba_loa_hi': float(d.mean() + 1.96 * d.std()) if len(d) else float('nan'),
        'sd_x': float(x.std()) if len(x) else float('nan'),
        'sd_y': float(y.std()) if len(y) else float('nan'),
    }


def spearman_brown(r, k=3):
    """Reliability of the mean of k replicates from single-replicate reliability."""
    if not np.isfinite(r) or r <= -1 / (k - 1):
        return float('nan')
    return float(k * r / (1 + (k - 1) * r))


# ---------------------------------------------------------------- data build
class Data:
    """Barcode-level counts grouped by (instance, config)."""

    def __init__(self, count_path, min_input):
        samples, rows = load_matrix(count_path)
        self.samples = samples
        si = {s: i for i, s in enumerate(samples)}
        self.si = si
        n = len(rows)
        M = np.zeros((n, len(samples)))
        for r, (_, vals) in enumerate(rows):
            for c, v in enumerate(vals):
                M[r, c] = 0.0 if v is None else v
        depth = M.sum(axis=0)                      # true sequencing depth, all rows
        self.cpm = M / depth[None, :] * 1e6
        self.depth = depth

        self.groups = collections.defaultdict(dict)   # inst -> code -> [row idx]
        self.inst_pair = {}
        kept = dropped = 0
        for r, (rid, _) in enumerate(rows):
            p = parse_id(rid)
            if p is None:
                continue
            if M[r, si[INPUT_COL]] < min_input:       # input coverage filter
                dropped += 1
                continue
            kept += 1
            key = (p['tf_pair'], p['source_cell'], p['instance'])
            self.groups[key].setdefault(p['code'], []).append(r)
            self.inst_pair[key] = p['tf_pair']
        self.n_barcodes_kept = kept
        self.n_barcodes_dropped = dropped
        # eligible = all four configurations retain >=1 input-covered barcode
        self.eligible = sorted(k for k, g in self.groups.items()
                               if all(c in g and g[c] for c in CODE_ORDER))

    def Y(self, inst, code, col, alpha=1.0, scale='log2', bc=None):
        idx = self.groups[inst][code] if bc is None else bc
        if not idx:
            return float('nan')
        return activity(self.cpm[idx, col].sum(),
                        self.cpm[idx, self.si[INPUT_COL]].sum(), alpha, scale)

    def D(self, inst, col, alpha=1.0, scale='log2'):
        return contrast({c: self.Y(inst, c, col, alpha, scale) for c in CODE_ORDER})

    def matrices(self, alpha=1.0, scale='log2'):
        """Y[inst, code, sample] and D[inst, sample] over eligible instances."""
        E = self.eligible
        Y = np.full((len(E), 4, len(self.samples)), np.nan)
        for i, inst in enumerate(E):
            for j, c in enumerate(CODE_ORDER):
                idx = self.groups[inst][c]
                ins = self.cpm[idx, self.si[INPUT_COL]].sum()
                for col in range(len(self.samples)):
                    Y[i, j, col] = activity(self.cpm[idx, col].sum(), ins, alpha, scale)
        D = (Y[:, 0, :] - Y[:, 1, :] - Y[:, 2, :] + Y[:, 3, :])
        return Y, D


# ---------------------------------------------------------------- analyses
def replicate_agreement(d, Y, D, scale_name):
    """Agreement of raw activity Y and of interaction D, per cell type, per pair.

    Y and D are reported SEPARATELY and never pooled.
    """
    out = []
    for cell, cols in ASSAY.items():
        ci = [d.si[c] for c in cols]
        for a in range(3):
            for b in range(a + 1, 3):
                ya = Y[:, :, ci[a]].ravel(); yb = Y[:, :, ci[b]].ravel()
                da = D[:, ci[a]]; db = D[:, ci[b]]
                for endpoint, xa, xb in (('activity_Y', ya, yb), ('interaction_D', da, db)):
                    r = agreement(xa, xb)
                    r.update({'cell_type': cell, 'scale': scale_name,
                              'rep_i': cols[a], 'rep_j': cols[b], 'endpoint': endpoint})
                    out.append(r)
    return out


def reliability_summary(agr):
    """Equal weight per cell type; r3 by Spearman-Brown; conditional ceiling."""
    out = {}
    for endpoint in ('activity_Y', 'interaction_D'):
        per_cell = {}
        for cell in ASSAY:
            rs = [a['pearson'] for a in agr
                  if a['cell_type'] == cell and a['endpoint'] == endpoint and np.isfinite(a['pearson'])]
            cc = [a['lin_ccc'] for a in agr
                  if a['cell_type'] == cell and a['endpoint'] == endpoint and np.isfinite(a['lin_ccc'])]
            md = [a['mean_abs_diff'] for a in agr
                  if a['cell_type'] == cell and a['endpoint'] == endpoint]
            if not rs:
                continue
            r1 = float(np.mean(rs))
            per_cell[cell] = {
                'n_pairs': len(rs), 'r1_single_replicate': r1,
                'r3_three_replicate_mean': spearman_brown(r1, 3),
                'ceiling_sqrt_r3': math.sqrt(max(spearman_brown(r1, 3), 0.0)),
                'lin_ccc_mean': float(np.mean(cc)) if cc else float('nan'),
                'mean_abs_diff': float(np.mean(md)) if md else float('nan'),
            }
        vals = [v['r3_three_replicate_mean'] for v in per_cell.values() if np.isfinite(v['r3_three_replicate_mean'])]
        out[endpoint] = {
            'per_cell_type': per_cell,
            'n_cell_types_contributing': len(per_cell),
            'equal_weight_mean_r1': float(np.mean([v['r1_single_replicate'] for v in per_cell.values()])),
            'equal_weight_mean_r3': float(np.mean(vals)) if vals else float('nan'),
            'equal_weight_mean_ceiling': float(np.mean(
                [v['ceiling_sqrt_r3'] for v in per_cell.values()])) if per_cell else float('nan'),
            'r3_min_cell': float(np.min(vals)) if vals else float('nan'),
            'r3_max_cell': float(np.max(vals)) if vals else float('nan'),
            'n_cells_r3_ge_0.5': int(sum(1 for v in vals if v >= 0.5)),
            'n_cells_r3_ge_0.25': int(sum(1 for v in vals if v >= 0.25)),
        }
    return out


def variance_components(r_shared, r_disjoint, k=3):
    """Identify signal vs shared vs replicate-specific variance from the two
    correlations the disjoint-barcode design provides.

    Model (all terms independent, total variance scaled to 1):
        D_obs(rep) = T + B + R_rep
      T  true instance-level interaction
      B  barcode/plasmid-specific error - IDENTICAL in all three replicates
      R  replicate-specific error

    Then, matched for barcode count:
      r_shared   (same barcodes, different replicate) = (varT + varB)
      r_disjoint (different barcodes, different replicate) = varT

    The consequence that matters: averaging replicates shrinks only varR. varB
    is common to all three and never averages away, so the usual Spearman-Brown
    r3 does not apply to this design and overstates reliability.
    """
    varT = r_disjoint
    varB = r_shared - r_disjoint
    varR = 1.0 - r_shared
    out = {
        'assumptions': ('D = T + B + R, mutually independent; B tied to the barcode set and '
                        'shared by all replicates; R independent across replicates; variances '
                        'matched for barcode count by construction.'),
        'var_true_signal': varT, 'var_shared_barcode_input': varB,
        'var_replicate_specific': varR,
        'naive_spearman_brown_r3': spearman_brown(r_shared, k),
        'reliability_of_k_replicate_mean': (varT / (varT + varB + varR / k)
                                            if (varT + varB + varR / k) > 0 else float('nan')),
        'ceiling_with_infinite_replicates': (varT / (varT + varB) if (varT + varB) > 0 else float('nan')),
        'k': k,
        'note': ('The ceiling is what no amount of extra biological replication can exceed, '
                 'because the shared barcode/plasmid error is identical in every replicate.'),
    }
    out['attainable_model_correlation_ceiling'] = math.sqrt(max(out['ceiling_with_infinite_replicates'], 0.0))
    return out


def _halves(idx, rng):
    """Split barcode row-indices into two disjoint halves."""
    a = list(idx); rng.shuffle(a); h = len(a) // 2
    return a[:h], a[h:]


def disjoint_barcode_check(d, n_splits, seed_base, min_bc, alpha=1.0):
    """Does the SHARED plasmid denominator inflate replicate agreement?

    disjoint : replicate i uses barcode half 1 (own input), replicate j uses half 2.
    shared   : both replicates use half 1 - matched for barcode count, so the only
               difference is whether the denominator and barcodes are shared.
    """
    rows, losses = [], []
    usable = [k for k in d.eligible
              if all(len(d.groups[k][c]) >= min_bc for c in CODE_ORDER)]
    for s in range(n_splits):
        rng = np.random.default_rng(seed_base + s)
        halves = {k: {c: _halves(d.groups[k][c], rng) for c in CODE_ORDER} for k in usable}
        for cell, cols in ASSAY.items():
            ci = [d.si[c] for c in cols]
            for a in range(3):
                for b in range(a + 1, 3):
                    dj_a, dj_b, sh_a, sh_b = [], [], [], []
                    for k in usable:
                        h = halves[k]
                        dj_a.append(contrast({c: d.Y(k, c, ci[a], alpha, bc=h[c][0]) for c in CODE_ORDER}))
                        dj_b.append(contrast({c: d.Y(k, c, ci[b], alpha, bc=h[c][1]) for c in CODE_ORDER}))
                        sh_a.append(dj_a[-1])
                        sh_b.append(contrast({c: d.Y(k, c, ci[b], alpha, bc=h[c][0]) for c in CODE_ORDER}))
                    # the same test applied to raw activity Y, over instance x config units
                    yd_a, yd_b, ys_a, ys_b = [], [], [], []
                    for k in usable:
                        h = halves[k]
                        for c in CODE_ORDER:
                            yd_a.append(d.Y(k, c, ci[a], alpha, bc=h[c][0]))
                            yd_b.append(d.Y(k, c, ci[b], alpha, bc=h[c][1]))
                            ys_a.append(yd_a[-1])
                            ys_b.append(d.Y(k, c, ci[b], alpha, bc=h[c][0]))
                    rows.append({'split': s, 'cell_type': cell, 'rep_i': cols[a], 'rep_j': cols[b],
                                 'n_instances': len(usable),
                                 'r_disjoint': pearson(dj_a, dj_b),
                                 'r_shared_matched': pearson(sh_a, sh_b),
                                 'ccc_disjoint': lin_ccc(dj_a, dj_b),
                                 'ccc_shared_matched': lin_ccc(sh_a, sh_b),
                                 'rY_disjoint': pearson(yd_a, yd_b),
                                 'rY_shared_matched': pearson(ys_a, ys_b)})
    losses = {'eligible_instances': len(d.eligible), 'usable_for_split': len(usable),
              'lost_to_barcode_minimum': len(d.eligible) - len(usable),
              'min_barcodes_required_per_config': min_bc}
    return rows, losses


def group_bootstrap(d, D, n_boot, seed):
    """Resample whole motif-pair groups, all instances and cell types together."""
    E = d.eligible
    by_pair = collections.defaultdict(list)
    for i, k in enumerate(E):
        by_pair[k[0]].append(i)
    pairs = sorted(by_pair)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        sel = rng.integers(0, len(pairs), len(pairs))
        idx = np.concatenate([by_pair[pairs[s]] for s in sel])
        per_cell = []
        for cell, cols in ASSAY.items():
            ci = [d.si[c] for c in cols]
            rs = [pearson(D[idx, ci[a]], D[idx, ci[b]])
                  for a in range(3) for b in range(a + 1, 3)]
            rs = [r for r in rs if np.isfinite(r)]
            if rs:
                per_cell.append(spearman_brown(float(np.mean(rs)), 3))
        if per_cell:
            draws.append(float(np.mean(per_cell)))
    a = np.array(draws)
    return {'n_boot': len(a), 'n_groups_resampled': len(pairs),
            'mean': float(a.mean()), 'median': float(np.median(a)),
            'ci95_lo': float(np.percentile(a, 2.5)), 'ci95_hi': float(np.percentile(a, 97.5))}, a


def per_instance_precision(d, D):
    """Precision of the 3-replicate mean D, per instance x cell type."""
    E = d.eligible
    rows = []
    for cell, cols in ASSAY.items():
        ci = [d.si[c] for c in cols]
        sub = D[:, ci]
        mean = np.nanmean(sub, axis=1)
        sd = np.nanstd(sub, axis=1, ddof=1)
        se = sd / math.sqrt(3)
        for i, k in enumerate(E):
            rows.append({'tf_pair': k[0], 'source_cell': k[1], 'instance': k[2],
                         'cell_type': cell, 'mean_D': mean[i], 'sd_D': sd[i], 'se_D': se[i],
                         'abs_t': abs(mean[i]) / se[i] if se[i] > 0 else float('nan')})
    return rows


def permutation_calibration(d, n_perm, seed, alpha=1.0):
    """Numeric null that permutes configuration labels within an instance.

    IMPORTANT: this preserves the barcode and shared-input structure, but the
    null it tests is EXCHANGEABILITY of the four configurations, which main
    effects alone violate. It is therefore a calibration reference, NOT a valid
    test of D = 0, and is labelled as such everywhere it is reported.
    """
    E = d.eligible
    rng = np.random.default_rng(seed)
    out = []
    for cell, cols in ASSAY.items():
        ci = [d.si[c] for c in cols]
        for i, k in enumerate(E):
            obs = float(np.nanmean([d.D(k, c, alpha) for c in ci]))
            ys = {c: np.nanmean([d.Y(k, c, col, alpha) for col in ci]) for c in CODE_ORDER}
            vals = [ys[c] for c in CODE_ORDER]
            null = []
            for _ in range(n_perm):
                p = rng.permutation(4)
                null.append(contrast({c: vals[p[j]] for j, c in enumerate(CODE_ORDER)}))
            null = np.array(null)
            out.append({'tf_pair': k[0], 'source_cell': k[1], 'instance': k[2],
                        'cell_type': cell, 'obs_D': obs,
                        'perm_p': float((np.abs(null) >= abs(obs)).mean())})
    return out


def bh(pvals):
    p = np.asarray(pvals, float)
    n = len(p); o = np.argsort(p); q = np.empty(n)
    prev = 1.0
    for rank in range(n - 1, -1, -1):
        i = o[rank]
        prev = min(prev, p[i] * n / (rank + 1))
        q[i] = prev
    return q


def t2_pvalue(t):
    """Two-sided p from Student t with 2 df (closed form)."""
    if not np.isfinite(t):
        return float('nan')
    x = abs(t)
    return float(1.0 - x / math.sqrt(2.0 + x * x))


def main(count_path, weak_csv, out_dir, cfg_path):
    os.makedirs(out_dir, exist_ok=True)
    cfg = json.load(open(cfg_path))
    alpha = cfg['activity_scale']['pseudocount_alpha']
    rep = {'config_note': 'analysis follows configs/step11d2.json as committed'}
    # Timing/smoke overrides. Defaults are the committed config values; a smoke
    # run only reduces replicate counts, never changes any analysis choice.
    scale_f = float(os.environ.get('S11D2_SCALE', '1'))
    if scale_f != 1.0:
        cfg['uncertainty']['n_boot'] = max(20, int(cfg['uncertainty']['n_boot'] * scale_f))
        cfg['shared_input_analysis']['n_splits'] = max(2, int(cfg['shared_input_analysis']['n_splits'] * scale_f))
    n_perm = max(20, int(200 * scale_f))
    rep['run_mode'] = 'SMOKE' if scale_f != 1.0 else 'FULL'
    rep['n_boot_used'] = cfg['uncertainty']['n_boot']
    rep['n_splits_used'] = cfg['shared_input_analysis']['n_splits']
    rep['n_perm_used'] = n_perm

    d = Data(count_path, 10)
    Y, D = d.matrices(alpha=alpha, scale='log2')
    rep['population'] = {
        'eligible_instances': len(d.eligible),
        'barcodes_kept': d.n_barcodes_kept, 'barcodes_dropped_input_qc': d.n_barcodes_dropped,
        'motif_pair_groups': len(set(k[0] for k in d.eligible)),
        'assayed_cell_types': len(ASSAY), 'replicates_per_cell_type': 3,
        'instance_x_celltype_units': len(d.eligible) * len(ASSAY),
        'note': ('Eligibility depends only on plasmid input coverage, which is shared '
                 'across cell types, so the primary population is identical in all six.'),
    }

    # --- agreement, primary scale ---
    agr = replicate_agreement(d, Y, D, 'log2')
    with open(os.path.join(out_dir, 'replicate_agreement.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(agr[0].keys())); w.writeheader(); w.writerows(agr)
    rep['reliability_primary_log2'] = reliability_summary(agr)

    # --- group bootstrap on the interaction endpoint ---
    bs, draws = group_bootstrap(d, D, cfg['uncertainty']['n_boot'], cfg['uncertainty']['seed'])
    rep['group_bootstrap_r3_interaction'] = bs
    np.save(os.path.join(out_dir, 'bootstrap_r3_draws.npy'), draws)

    # --- replicate-level (only 3) uncertainty, kept separate ---
    r3s = {c: v['r3_three_replicate_mean']
           for c, v in rep['reliability_primary_log2']['interaction_D']['per_cell_type'].items()}
    pair_rs = [a['pearson'] for a in agr if a['endpoint'] == 'interaction_D']
    rep['three_replicate_variation'] = {
        'n_pairs_total': len(pair_rs),
        'pairwise_r_min': float(np.nanmin(pair_rs)), 'pairwise_r_max': float(np.nanmax(pair_rs)),
        'note': ('Spread across only 3 biological replicates. Reported separately from the '
                 'group bootstrap and never merged: 3 is too few to characterize a distribution.'),
    }

    # --- shared input library ---
    sc = cfg['shared_input_analysis']
    dj, losses = disjoint_barcode_check(d, sc['n_splits'], sc['split_seeds_base'],
                                        sc['minimum_barcodes_per_config_for_split'], alpha)
    with open(os.path.join(out_dir, 'disjoint_barcode.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(dj[0].keys())); w.writeheader(); w.writerows(dj)
    rd = np.array([x['r_disjoint'] for x in dj], float)
    rs_ = np.array([x['r_shared_matched'] for x in dj], float)
    rep['shared_input_check'] = {
        'losses': losses, 'n_split_x_pair_rows': len(dj),
        'r_disjoint_mean': float(np.nanmean(rd)), 'r_shared_matched_mean': float(np.nanmean(rs_)),
        'inflation_mean': float(np.nanmean(rs_ - rd)),
        'inflation_ci95': [float(np.nanpercentile(rs_ - rd, 2.5)), float(np.nanpercentile(rs_ - rd, 97.5))],
        'r3_disjoint': spearman_brown(float(np.nanmean(rd)), 3),
        'r3_shared_matched': spearman_brown(float(np.nanmean(rs_)), 3),
        'activity_Y_r_disjoint_mean': float(np.nanmean([x['rY_disjoint'] for x in dj])),
        'activity_Y_r_shared_matched_mean': float(np.nanmean([x['rY_shared_matched'] for x in dj])),
        'activity_Y_r3_disjoint': spearman_brown(float(np.nanmean([x['rY_disjoint'] for x in dj])), 3),
        'variance_components': variance_components(float(np.nanmean(rs_)), float(np.nanmean(rd)), 3),
        'variance_components_per_cell': {
            c: variance_components(
                float(np.nanmean([x['r_shared_matched'] for x in dj if x['cell_type'] == c])),
                float(np.nanmean([x['r_disjoint'] for x in dj if x['cell_type'] == c])), 3)
            for c in ASSAY},
        'variance_components_activity_Y': variance_components(
            float(np.nanmean([x['rY_shared_matched'] for x in dj])),
            float(np.nanmean([x['rY_disjoint'] for x in dj])), 3),
        'interpretation': ('shared minus disjoint estimates how much of the apparent replicate '
                           'agreement is carried by the common plasmid denominator and barcodes. '
                           'Splits are sensitivity analyses, never new biological replicates.'),
    }

    # --- how much of D is the replicate-invariant input contrast? ---
    # D = D_rna - D_input, and D_input is IDENTICAL in every replicate, so any
    # variance it carries appears as perfect between-replicate agreement.
    E = d.eligible
    d_in = np.array([contrast({c: math.log2(d.cpm[d.groups[k][c], d.si[INPUT_COL]].sum() + alpha)
                               for c in CODE_ORDER}) for k in E])
    cell_stats = {}
    for cell, cols in ASSAY.items():
        ci = [d.si[c] for c in cols]
        dm = np.nanmean(D[:, ci], axis=1)
        cell_stats[cell] = {
            'var_D': float(np.nanvar(dm)),
            'var_shared_input_contrast': float(np.nanvar(d_in)),
            'share_of_var_from_input': float(np.nanvar(d_in) / np.nanvar(dm)),
            'corr_D_with_minus_input_contrast': pearson(dm, -d_in),
        }
    rep['input_contrast_decomposition'] = {
        'per_cell_type': cell_stats,
        'var_shared_input_contrast': float(np.nanvar(d_in)),
        'mean_share_of_var_from_input': float(np.mean([v['share_of_var_from_input'] for v in cell_stats.values()])),
        'mean_corr_D_with_minus_input': float(np.mean([v['corr_D_with_minus_input_contrast'] for v in cell_stats.values()])),
        'note': ('D_input is a per-instance constant shared by all three replicates. '
                 'Whatever variance it contributes is reproduced perfectly between '
                 'replicates without any biological signal being involved.'),
    }

    # --- per-instance precision and (weakly identified) detection ---
    prec = per_instance_precision(d, D)
    with open(os.path.join(out_dir, 'per_instance_precision.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(prec[0].keys())); w.writeheader(); w.writerows(prec)
    se = np.array([p['se_D'] for p in prec], float)
    md = np.array([p['mean_D'] for p in prec], float)
    tp = [t2_pvalue(p['abs_t']) for p in prec]
    q = bh(np.nan_to_num(tp, nan=1.0))
    rep['per_instance'] = {
        'units': len(prec),
        'se_D_median': float(np.nanmedian(se)), 'se_D_iqr': [float(np.nanpercentile(se, 25)),
                                                             float(np.nanpercentile(se, 75))],
        'sd_of_mean_D_across_instances': float(np.nanstd(md)),
        'noise_to_signal_median_se_over_sd': float(np.nanmedian(se) / np.nanstd(md)),
        'n_BH_q_lt_0.05_t2df': int((q < 0.05).sum()),
        'identifiability': ('WEAKLY IDENTIFIED. With 3 replicates the per-instance standard error '
                            'rests on 2 degrees of freedom, so these counts are reported as '
                            'approximate and the precision summary above is primary. A '
                            'non-significant unit is NOT evidence of no interaction.'),
        'forbidden': 'No later evaluation set may be defined by selecting significant units here.',
    }
    perm = permutation_calibration(d, n_perm, 11022, alpha)
    pp = np.array([x['perm_p'] for x in perm], float)
    rep['permutation_calibration'] = {
        'n_units': len(perm), 'n_perm': n_perm,
        'frac_p_lt_0.05': float((pp < 0.05).mean()),
        'null_tested': ('exchangeability of the four configurations, which main effects alone '
                        'violate. This is a calibration reference, NOT a valid test of D = 0.'),
    }

    # --- sensitivity analyses ---
    sens = {}
    Yl, Dl = d.matrices(alpha=alpha, scale='linear')
    sens['linear_scale_additivity_null'] = reliability_summary(
        replicate_agreement(d, Yl, Dl, 'linear'))['interaction_D']['equal_weight_mean_r3']
    for a in (0.5, 5.0):
        Ya, Da = d.matrices(alpha=a, scale='log2')
        sens[f'alpha_{a}'] = reliability_summary(
            replicate_agreement(d, Ya, Da, 'log2'))['interaction_D']['equal_weight_mean_r3']
    d30 = Data(count_path, 30)
    Y30, D30 = d30.matrices(alpha=alpha, scale='log2')
    sens['input_threshold_30'] = {
        'r3': reliability_summary(replicate_agreement(d30, Y30, D30, 'log2'))['interaction_D']['equal_weight_mean_r3'],
        'eligible_instances': len(d30.eligible)}
    # exclude the 54 weakly-changed instances from 11D.1 (reported, never used to select)
    weak = set()
    if os.path.exists(weak_csv):
        for r in csv.DictReader(open(weak_csv)):
            if int(r['A_n_changed']) < 6 or int(r['B_n_changed']) < 6:
                weak.add((r['tf_pair'], r['source_cell'], r['instance']))
    keep = [i for i, k in enumerate(d.eligible) if k not in weak]
    agr_nw = []
    for cell, cols in ASSAY.items():
        ci = [d.si[c] for c in cols]
        for a_ in range(3):
            for b_ in range(a_ + 1, 3):
                r = agreement(D[keep, ci[a_]], D[keep, ci[b_]])
                r.update({'cell_type': cell, 'scale': 'log2', 'rep_i': cols[a_],
                          'rep_j': cols[b_], 'endpoint': 'interaction_D'})
                agr_nw.append(r)
    sens['exclude_54_weak_instances'] = {
        'n_weak_found_in_population': len(d.eligible) - len(keep),
        'r3': reliability_summary(agr_nw)['interaction_D']['equal_weight_mean_r3'],
        'note': 'reported only; never used to select the primary cohort'}
    # leave-one-TF-out for recurrent TFs
    tf_count = collections.Counter()
    for k in d.eligible:
        for t in k[0].split('::'):
            tf_count[t] += 1
    loo = {}
    for tf, _ in tf_count.most_common(5):
        idx = [i for i, k in enumerate(d.eligible) if tf not in k[0].split('::')]
        a2 = []
        for cell, cols in ASSAY.items():
            ci = [d.si[c] for c in cols]
            for a_ in range(3):
                for b_ in range(a_ + 1, 3):
                    r = agreement(D[idx, ci[a_]], D[idx, ci[b_]])
                    r.update({'cell_type': cell, 'endpoint': 'interaction_D'}); a2.append(r)
        loo[tf] = reliability_summary(a2)['interaction_D']['equal_weight_mean_r3']
    sens['leave_one_TF_out_r3'] = loo
    rep['sensitivity'] = sens

    with open(os.path.join(out_dir, 'reliability_summary.json'), 'w') as fh:
        json.dump(rep, fh, indent=2, sort_keys=True, default=float)
    print(json.dumps(rep, indent=2, sort_keys=True, default=float))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
