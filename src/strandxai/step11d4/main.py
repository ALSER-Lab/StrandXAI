"""Step 11D.4 driver: individual motif effect reliability."""
import sys, os, json, csv, math, time, collections
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from strandxai.step11d3 import reassess as X
from strandxai.step11d4 import effects as F
from strandxai.step11d2.common import ASSAY

SCALE = float(os.environ.get('S11D4_SCALE', '1'))
TIE_BANDS = [0.10, 0.25, 0.50]


def full_depth_effects(d, arm):
    """Per instance and cell type, using ALL barcodes and averaging replicates."""
    cols = list(range(len(d.samples)))
    insts = [k for k in d.eligible if all(len(d.groups[k][c]) >= 4 for c in F.CODE_ORDER)]
    pick = {k: {c: (d.groups[k][c], d.groups[k][c]) for c in F.CODE_ORDER} for k in insts}
    R, I = X._tabulate(d, arm, insts, pick, cols)
    rows = []
    for cell, cnames in ASSAY.items():
        ci = [d.si[c] for c in cnames]
        Ys = [arm.combine(R[:, :, 0, c], I[:, :, 0]) for c in ci]
        Y = np.mean(Ys, axis=0)
        A, B = F.endpoint(Y, 'A_marginal'), F.endpoint(Y, 'B_marginal')
        for i, k in enumerate(insts):
            rows.append({'tf_pair': k[0], 'source_cell': k[1], 'instance': k[2],
                         'assay_cell_type': cell,
                         'A_marginal': round(float(A[i]), 5), 'B_marginal': round(float(B[i]), 5),
                         'S_signed_diff': round(float(A[i] - B[i]), 5),
                         'T_total': round(float(A[i] + B[i]), 5),
                         'abs_diff': round(float(abs(A[i]) - abs(B[i])), 5),
                         'D_interaction': round(float(F.endpoint(Y, 'D_interaction')[i]), 5),
                         'winner': 'A' if abs(A[i]) > abs(B[i]) else 'B'})
    return rows, insts


def main(count_path, motif_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    log = lambda m: print(f'[{time.time()-t0:7.1f}s] {m}', flush=True)
    n_splits = max(2, int(12 * SCALE))
    n_boot = max(50, int(1000 * SCALE))

    d = X.D3Data(count_path, min_input=10)
    arm_o = X.ArmOriginal(d)
    log(f'loaded: {len(d.eligible)} eligible instances')

    # ---------------------------------------------------- full-depth effects
    eff_rows, insts_fd = full_depth_effects(d, arm_o)
    log(f'full-depth effects: {len(eff_rows)} instance x cell-type rows')
    with open(os.path.join(out_dir, 'individual_effects_per_cell.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(eff_rows[0].keys())); w.writeheader(); w.writerows(eff_rows)
    # compact per-instance version (mean over cell types) for the repo
    byi = collections.defaultdict(list)
    for r in eff_rows:
        byi[(r['tf_pair'], r['source_cell'], r['instance'])].append(r)
    compact = []
    for k, v in byi.items():
        A = float(np.mean([r['A_marginal'] for r in v])); B = float(np.mean([r['B_marginal'] for r in v]))
        nA = sum(1 for r in v if r['winner'] == 'A')
        compact.append({'tf_pair': k[0], 'source_cell': k[1], 'instance': k[2],
                        'A_marginal_mean': round(A, 5), 'B_marginal_mean': round(B, 5),
                        'S_signed_diff_mean': round(A - B, 5), 'T_total_mean': round(A + B, 5),
                        'abs_diff_mean': round(abs(A) - abs(B), 5),
                        'winner_mean': 'A' if abs(A) > abs(B) else 'B',
                        'n_cell_types_favouring_A': nA, 'n_cell_types': len(v)})
    compact.sort(key=lambda r: (r['tf_pair'], r['source_cell'], r['instance']))

    # ---------------------------------------------------- reliability
    log(f'collecting {n_splits} splits, arm O ...')
    pairs, insts, groups = F.collect(d, arm_o, n_splits, seed=11040,
                                     conds=('SS', 'DD', 'DS', 'SD'))
    log(f'  {len(insts)} instances, {len(np.unique(groups))} motif pairs')
    names = F.CONTINUOUS + F.BINARY
    pt = F.summarise(pairs, names, ('SS', 'DD', 'DS', 'SD'))
    log('  point estimates done')
    log(f'cluster bootstrap DD, {n_boot} draws ...')
    bs_dd = F.bootstrap(pairs, groups, names, 'DD', n_boot, seed=11041)
    log(f'cluster bootstrap SS, {n_boot} draws ...')
    bs_ss = F.bootstrap(pairs, groups, names, 'SS', n_boot, seed=11042)
    log('  ' + ', '.join(f"{n}={bs_dd[n]['mean']:.3f}" for n in
                         ['A_marginal', 'B_marginal', 'S_signed_diff', 'abs_diff', 'T_total']))
    log('  ' + ', '.join(f"{n}|kappa={bs_dd[n+'|kappa']['mean']:.3f}" for n in F.BINARY))

    rel = []
    for n in F.CONTINUOUS:
        b = bs_dd[n]
        rel.append({'endpoint': n, 'type': 'continuous', 'statistic': 'DD replicate correlation',
                    'r_DD': round(pt[(n, 'DD')]['equal_weight_mean'], 5),
                    'ci_lo': round(b['ci_lo'], 5), 'ci_hi': round(b['ci_hi'], 5),
                    'r_SS_shared_control': round(pt[(n, 'SS')]['equal_weight_mean'], 5),
                    'r_DS': round(pt[(n, 'DS')]['equal_weight_mean'], 5),
                    'r_SD': round(pt[(n, 'SD')]['equal_weight_mean'], 5),
                    'n_units': len(insts), 'n_clusters': b['n_clusters'],
                    'verdict': F.verdict(b['mean'], b['ci_lo'])})
    for n in F.BINARY:
        b = bs_dd[n + '|kappa']; br = bs_dd[n + '|raw']; s = pt[(n, 'DD')]
        rel.append({'endpoint': n, 'type': 'binary', 'statistic': "Cohen's kappa",
                    'r_DD': round(b['mean'], 5), 'ci_lo': round(b['ci_lo'], 5),
                    'ci_hi': round(b['ci_hi'], 5),
                    'r_SS_shared_control': round(pt[(n, 'SS')]['kappa'], 5),
                    'r_DS': round(pt[(n, 'DS')]['kappa'], 5),
                    'r_SD': round(pt[(n, 'SD')]['kappa'], 5),
                    'n_units': len(insts), 'n_clusters': b['n_clusters'],
                    'verdict': F.verdict(b['mean'], b['ci_lo'])})

    # ---------------------------------------------------- ranking agreement
    rank = []
    for n in F.BINARY:
        s = pt[(n, 'DD')]
        rank.append({'endpoint': n, 'condition': 'DD_disjoint', 'tie_band': 0.0,
                     'raw_agreement': round(s['raw_agreement'], 5),
                     'kappa': round(s['kappa'], 5),
                     'chance_agreement': round(s['chance_agreement'], 5),
                     'majority_baseline': round(s['majority_baseline'], 5),
                     'excess_over_majority': round(s['raw_agreement'] - s['majority_baseline'], 5),
                     'prevalence_A': round(s['prevalence_A_i'], 5),
                     'n_instances': round(s['n'], 1),
                     'kappa_ci_lo': round(bs_dd[n + '|kappa']['ci_lo'], 5),
                     'kappa_ci_hi': round(bs_dd[n + '|kappa']['ci_hi'], 5),
                     'verdict': F.verdict(bs_dd[n + '|kappa']['mean'], bs_dd[n + '|kappa']['ci_lo'])})
        s2 = pt[(n, 'SS')]
        rank.append({'endpoint': n, 'condition': 'SS_shared_control', 'tie_band': 0.0,
                     'raw_agreement': round(s2['raw_agreement'], 5), 'kappa': round(s2['kappa'], 5),
                     'chance_agreement': round(s2['chance_agreement'], 5),
                     'majority_baseline': round(s2['majority_baseline'], 5),
                     'excess_over_majority': round(s2['raw_agreement'] - s2['majority_baseline'], 5),
                     'prevalence_A': round(s2['prevalence_A_i'], 5), 'n_instances': round(s2['n'], 1),
                     'kappa_ci_lo': '', 'kappa_ci_hi': '', 'verdict': 'shared control, not a verdict'})
    for tb in TIE_BANDS:
        pb = F.summarise(pairs, F.BINARY, ('DD',), tie_band=tb)
        for n in F.BINARY:
            s = pb[(n, 'DD')]
            rank.append({'endpoint': n, 'condition': 'DD_disjoint', 'tie_band': tb,
                         'raw_agreement': round(s['raw_agreement'], 5), 'kappa': round(s['kappa'], 5),
                         'chance_agreement': round(s['chance_agreement'], 5),
                         'majority_baseline': round(s['majority_baseline'], 5),
                         'excess_over_majority': round(s['raw_agreement'] - s['majority_baseline'], 5),
                         'prevalence_A': round(s['prevalence_A_i'], 5),
                         'n_instances': round(s['n'], 1), 'kappa_ci_lo': '', 'kappa_ci_hi': '',
                         'verdict': 'SENSITIVITY (banded, not primary)'})

    # ---------------------------------------------------- sensitivity
    sens = []
    # (a) normalization arms
    for op in ('divide', 'multiply'):
        arm_p = X.ArmPublished(d, op=op, transform='log2')
        pp, ip, gp = F.collect(d, arm_p, max(2, int(6 * SCALE)), seed=11050, conds=('SS', 'DD'))
        sp = F.summarise(pp, ['S_signed_diff', 'abs_diff', 'A_marginal', 'winner_larger_abs'],
                         ('SS', 'DD'))
        sens.append({'analysis': f'normalization_published_{op}', 'kind': 'normalization',
                     'S_signed_diff_DD': round(sp[('S_signed_diff', 'DD')]['equal_weight_mean'], 5),
                     'abs_diff_DD': round(sp[('abs_diff', 'DD')]['equal_weight_mean'], 5),
                     'A_marginal_DD': round(sp[('A_marginal', 'DD')]['equal_weight_mean'], 5),
                     'winner_kappa_DD': round(sp[('winner_larger_abs', 'DD')]['kappa'], 5),
                     'note': 'PUBLISHED procedure, RECONSTRUCTED implementation'})
        log(f'  published-{op}: S={sens[-1]["S_signed_diff_DD"]:.3f} '
            f'kappa={sens[-1]["winner_kappa_DD"]:.3f}')
    sens.append({'analysis': 'normalization_ours', 'kind': 'normalization',
                 'S_signed_diff_DD': round(pt[('S_signed_diff', 'DD')]['equal_weight_mean'], 5),
                 'abs_diff_DD': round(pt[('abs_diff', 'DD')]['equal_weight_mean'], 5),
                 'A_marginal_DD': round(pt[('A_marginal', 'DD')]['equal_weight_mean'], 5),
                 'winner_kappa_DD': round(pt[('winner_larger_abs', 'DD')]['kappa'], 5),
                 'note': 'ALTERNATIVE processing introduced by our study'})
    # (b) per cell type
    for cell in sorted(pt[('S_signed_diff', 'DD')]['per_cell']):
        sens.append({'analysis': f'cell_type_{cell}', 'kind': 'cell_type',
                     'S_signed_diff_DD': round(pt[('S_signed_diff', 'DD')]['per_cell'][cell], 5),
                     'abs_diff_DD': round(pt[('abs_diff', 'DD')]['per_cell'][cell], 5),
                     'A_marginal_DD': round(pt[('A_marginal', 'DD')]['per_cell'][cell], 5),
                     'winner_kappa_DD': round(pt[('winner_larger_abs', 'DD')]['per_cell'][cell]['kappa'], 5),
                     'note': 'equal-weight component'})
    # (c) confounders from the 11D.1 annotation
    mot = {}
    for r in csv.DictReader(open(motif_path)):
        mot[(r['tf_pair'], r['source_cell'], r['instance'])] = r
    spanA, spanB, chA, chB, winA = [], [], [], [], []
    for r in compact:
        m = mot.get((r['tf_pair'], r['source_cell'], r['instance']))
        if not m:
            continue
        spanA.append(float(m['A_span'])); spanB.append(float(m['B_span']))
        chA.append(float(m['A_n_changed'])); chB.append(float(m['B_n_changed']))
        winA.append(1.0 if r['winner_mean'] == 'A' else 0.0)
    spanA, spanB = np.array(spanA), np.array(spanB)
    chA, chB, winA = np.array(chA), np.array(chB), np.array(winA)
    sens.append({'analysis': 'confounder_annotation_length', 'kind': 'confounder',
                 'S_signed_diff_DD': round(float(X.pearson(spanA - spanB, winA)), 5),
                 'abs_diff_DD': '', 'A_marginal_DD': '', 'winner_kappa_DD': '',
                 'note': f'correlation of (A_span - B_span) with A winning; mean span A {spanA.mean():.2f} '
                         f'vs B {spanB.mean():.2f}, n={len(winA)}'})
    sens.append({'analysis': 'confounder_scramble_strength', 'kind': 'confounder',
                 'S_signed_diff_DD': round(float(X.pearson(chA - chB, winA)), 5),
                 'abs_diff_DD': '', 'A_marginal_DD': '', 'winner_kappa_DD': '',
                 'note': f'correlation of (A_n_changed - B_n_changed) with A winning; mean changed A '
                         f'{chA.mean():.2f} vs B {chB.mean():.2f}, n={len(winA)}'})
    sens.append({'analysis': 'feature_order_bias', 'kind': 'confounder',
                 'S_signed_diff_DD': round(float(winA.mean()), 5),
                 'abs_diff_DD': '', 'A_marginal_DD': '', 'winner_kappa_DD': '',
                 'note': 'prevalence of the FIRST-named motif winning at full depth'})
    # (d) leave-one-TF-out on the most frequent TFs
    tfcount = collections.Counter()
    for k in insts:
        for t in k[0].split('::'):
            tfcount[t] += 1
    for tf, _ in tfcount.most_common(5):
        keep = np.array([tf not in k[0].split('::') for k in insts])
        sub = {kk: (v[0][keep], v[1][keep]) for kk, v in pairs.items() if kk[4] == 'DD'}
        ss = F.summarise(sub, ['S_signed_diff', 'abs_diff', 'winner_larger_abs'], ('DD',))
        sens.append({'analysis': f'leave_out_{tf}', 'kind': 'influence',
                     'S_signed_diff_DD': round(ss[('S_signed_diff', 'DD')]['equal_weight_mean'], 5),
                     'abs_diff_DD': round(ss[('abs_diff', 'DD')]['equal_weight_mean'], 5),
                     'A_marginal_DD': '', 'winner_kappa_DD': round(ss[('winner_larger_abs', 'DD')]['kappa'], 5),
                     'note': f'{int(keep.sum())} of {len(insts)} instances retained ({len(insts)-int(keep.sum())} dropped for {tf})'})
    # (e) depth
    # primary endpoints at each barcode depth, on one common instance set
    cols = list(range(len(d.samples)))
    need = 10
    common = [k for k in d.eligible if all(len(d.groups[k][c]) >= need for c in F.CODE_ORDER)]
    for m in (2, 3, 4, 5):
        vals_S, vals_k = [], []
        for sp in range(max(2, int(4 * SCALE))):
            rng = np.random.default_rng(11070 + 100 * m + sp)
            pick = {k: {c: X.subsets(d.groups[k][c], m, rng) for c in F.CODE_ORDER} for k in common}
            R, I = X._tabulate(d, arm_o, common, pick, cols)
            for cell, cnames in ASSAY.items():
                ci = [d.si[c] for c in cnames]
                for a in range(3):
                    for bb in range(a + 1, 3):
                        Yi = arm_o.combine(R[:, :, 0, ci[a]], I[:, :, 0])
                        Yj = arm_o.combine(R[:, :, 1, ci[bb]], I[:, :, 1])
                        vals_S.append(X.pearson(F.endpoint(Yi, 'S_signed_diff'),
                                                F.endpoint(Yj, 'S_signed_diff')))
                        vals_k.append(F.kappa_stats(F.endpoint(Yi, 'winner_larger_abs'),
                                                    F.endpoint(Yj, 'winner_larger_abs'))['kappa'])
        sens.append({'analysis': f'depth_m{m}', 'kind': 'depth',
                     'S_signed_diff_DD': round(float(np.nanmean(vals_S)), 5), 'abs_diff_DD': '',
                     'A_marginal_DD': '', 'winner_kappa_DD': round(float(np.nanmean(vals_k)), 5),
                     'note': f'{len(common)} common instances with >= {need} barcodes/config'})
    log('  sensitivity done')

    # ---------------------------------------------------- write
    def wcsv(name, rows):
        with open(os.path.join(out_dir, name), 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    wcsv('individual_effects.csv', compact)
    wcsv('reliability_summary.csv', rel)
    wcsv('ranking_agreement.csv', rank)
    wcsv('sensitivity_analysis.csv', sens)

    summary = {
        'run_mode': 'FULL' if SCALE == 1 else f'SMOKE(scale={SCALE})',
        'n_instances': len(insts), 'n_motif_pairs': int(len(np.unique(groups))),
        'n_full_depth_rows': len(eff_rows),
        'EMPIRICAL_DD': {n: pt[(n, 'DD')].get('equal_weight_mean', pt[(n, 'DD')].get('kappa'))
                         for n in names},
        'EMPIRICAL_SS': {n: pt[(n, 'SS')].get('equal_weight_mean', pt[(n, 'SS')].get('kappa'))
                         for n in names},
        'bootstrap_DD': bs_dd, 'bootstrap_SS': bs_ss,
        'ranking': {n: pt[(n, 'DD')] for n in F.BINARY},
        'n_splits': n_splits, 'n_boot': n_boot, 'seconds': round(time.time() - t0, 1)}
    with open(os.path.join(out_dir, 'summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=2, sort_keys=True, default=float)
    log('wrote ' + out_dir)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3])
