"""Step 11D.3 driver: corrected reassessment, all prespecified analyses."""
import sys, os, json, csv, math, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from strandxai.step11d3 import reassess as X
from strandxai.step11d2.common import ASSAY

SCALE = float(os.environ.get('S11D3_SCALE', '1'))


def components(r_ss, r_dd):
    """Variance split AT THE MEASURED DEPTH. MODEL-DEPENDENT.

    r_DD = vT / (vT + vB + vR);  r_SS = (vT + vB) / (vT + vB + vR)
    => with total scaled to 1: vT = r_DD, vB = r_SS - r_DD, vR = 1 - r_SS.
    """
    vT, vB, vR = r_dd, r_ss - r_dd, 1.0 - r_ss
    return {'true_signal': vT, 'shared_barcode_and_denominator': vB,
            'replicate_specific': vR}


def full_depth_reliability(r_ss, r_dd, m_meas, m_full, k=3):
    """Reliability of the k-replicate mean at FULL depth. MODEL-DEPENDENT.

    Assumes error variance averages as 1/m (tested separately by the depth
    curve). vT is depth-independent; vB and vR scale by m_meas/m_full.
    """
    c = components(r_ss, r_dd)
    f = m_meas / m_full
    vT, vB, vR = c['true_signal'], c['shared_barcode_and_denominator'] * f, c['replicate_specific'] * f
    denom = vT + vB + vR / k
    return {'reliability_k_replicate_mean_full_depth': vT / denom if denom > 0 else float('nan'),
            'single_replicate_full_depth': vT / (vT + vB + vR) if (vT + vB + vR) > 0 else float('nan'),
            'limit_many_replicates_full_depth': vT / (vT + vB) if (vT + vB) > 0 else float('nan'),
            'm_measured': m_meas, 'm_full': m_full, 'k': k,
            'components_at_measured_depth': c}


def main(count_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    n_splits = max(2, int(12 * SCALE))
    n_boot = max(50, int(1000 * SCALE))
    n_boot_dmc = max(50, int(500 * SCALE))
    log = lambda m: print(f'[{time.time()-t0:7.1f}s] {m}', flush=True)

    d = X.D3Data(count_path, min_input=10)
    log(f'loaded: {len(d.eligible)} eligible instances')

    # mean barcodes per configuration among analysed instances = FULL depth
    arm_o = X.ArmOriginal(d)
    insts_pre = [k for k in d.eligible if all(len(d.groups[k][c]) >= 4 for c in X.CODE_ORDER)]
    bc = [len(d.groups[k][c]) for k in insts_pre for c in X.CODE_ORDER]
    m_full = float(np.mean(bc))
    m_meas = float(np.mean([n // 2 for n in bc]))
    log(f'full depth {m_full:.3f} barcodes/config; split depth {m_meas:.3f}')

    # ---------------------------------------------------------- factorial
    log(f'sharing factorial, arm O, {n_splits} splits ...')
    pairs, insts, groups, conds = X.sharing_factorial(d, arm_o, n_splits, seed=11030,
                                                      min_bc=4, also_activity=True)
    log(f'  {len(insts)} instances, conditions {conds}')
    pt_D = X.summarize(pairs, conds)
    pt_Y = X.summarize(pairs, conds, prefix='Y_')
    log('  point estimates: ' + ', '.join(f'{c}={pt_D[c]["equal_weight_mean"]:.4f}' for c in conds))

    log(f'cluster bootstrap (instance level), {n_boot} draws over {len(np.unique(groups))} motif pairs ...')
    bs_D = X.cluster_bootstrap(pairs, groups, conds, n_boot, seed=11031)
    log(f'  DD = {bs_D["DD"]["mean"]:.4f} [{bs_D["DD"]["ci_lo"]:.4f}, {bs_D["DD"]["ci_hi"]:.4f}]')
    log(f'cluster bootstrap (activity), {n_boot} draws ...')
    bs_Y = X.cluster_bootstrap(pairs, groups, conds, n_boot, seed=11032, prefix='Y_')
    log(f'cluster bootstrap (motif-combination level), {n_boot_dmc} draws ...')
    bs_dmc = X.cluster_bootstrap(pairs, groups, conds, n_boot_dmc, seed=11033,
                                 agg=X.aggregate_by_group)
    log(f'  DMC DD = {bs_dmc["DD"]["mean"]:.4f} [{bs_dmc["DD"]["ci_lo"]:.4f}, {bs_dmc["DD"]["ci_hi"]:.4f}]')

    # ---------------------------------------------------------- depth curve
    log('depth curve ...')
    dc, dc_insts = X.depth_curve(d, arm_o, [2, 3, 4, 5], max(2, int(8 * SCALE)), seed=11040)
    by_m, by_m_ss = {}, {}
    for r in dc:
        by_m.setdefault(r['m_barcodes'], []).append(r['r_DD'])
        by_m_ss.setdefault(r['m_barcodes'], []).append(r['r_SS'])
    ms = sorted(by_m)
    rs = [float(np.mean(by_m[m])) for m in ms]
    rs_ss = [float(np.mean(by_m_ss[m])) for m in ms]
    fit = X.fit_depth_model(ms, rs)
    log(f'  depth curve on a COMMON set of {len(dc_insts)} instances')
    log('  r_DD by m: ' + ', '.join(f'm={m}:{r:.4f}' for m, r in zip(ms, rs)))
    log('  r_SS by m: ' + ', '.join(f'm={m}:{r:.4f}' for m, r in zip(ms, rs_ss)))
    log(f"  linearisation R2={fit.get('r2_of_linearisation')}, intercept="
        f"{fit.get('intercept')} (the 1/m model predicts exactly 1.0)")
    model_ok = (fit.get('status') == 'FITTED'
                and fit.get('r2_of_linearisation', 0) >= 0.90
                and 0.5 <= fit.get('intercept', -9) <= 1.6)
    log(f'  MODEL CHECK: {"PASSES" if model_ok else "FAILS"} -> full-depth extrapolation is '
        f'{"usable (model-dependent)" if model_ok else "NOT IDENTIFIED"}')

    # ---------------------------------------------------------- normalization arms
    norm_rows = []
    arms = [('O_original_11d2', arm_o)]
    for op in ('divide', 'multiply'):
        for tr in ('log2', 'shrunk'):
            arms.append((f'P_published_{op}_{tr}', X.ArmPublished(d, op=op, transform=tr)))
    for nm, arm in arms:
        log(f'normalization arm {nm} ...')
        if nm == 'O_original_11d2':
            p2, i2, g2, c2 = pairs, insts, groups, conds
            s2D, s2Y = pt_D, pt_Y
            b2 = bs_D
        else:
            p2, i2, g2, c2 = X.sharing_factorial(d, arm, max(2, int(6 * SCALE)),
                                                 seed=11050, min_bc=4, also_activity=True)
            s2D = X.summarize(p2, c2); s2Y = X.summarize(p2, c2, prefix='Y_')
            b2 = X.cluster_bootstrap(p2, g2, c2, max(50, int(400 * SCALE)), seed=11051)
        row = {'arm': nm, 'processing_status':
               'ALTERNATIVE (introduced by our study)' if nm.startswith('O')
               else 'PUBLISHED procedure, RECONSTRUCTED implementation',
               'n_instances': len(i2), 'm_split_depth': round(m_meas, 3)}
        for c in ('SS', 'DS', 'SD', 'DD'):
            row[f'r_{c}_interaction'] = round(s2D[c]['equal_weight_mean'], 5) if c in s2D else ''
            row[f'r_{c}_activity'] = round(s2Y[c]['equal_weight_mean'], 5) if c in s2Y else ''
        row['DD_ci_lo'] = round(b2['DD']['ci_lo'], 5)
        row['DD_ci_hi'] = round(b2['DD']['ci_hi'], 5)
        row['SS_minus_DD'] = round(s2D['SS']['equal_weight_mean'] - s2D['DD']['equal_weight_mean'], 5)
        fd = full_depth_reliability(s2D['SS']['equal_weight_mean'],
                                    s2D['DD']['equal_weight_mean'], m_meas, m_full)
        row['reliability_3rep_full_depth_MODEL'] = round(fd['reliability_k_replicate_mean_full_depth'], 5)
        norm_rows.append(row)
        log(f"  {nm}: SS={row['r_SS_interaction']} DD={row['r_DD_interaction']} "
            f"full-depth 3-rep reliability={row['reliability_3rep_full_depth_MODEL']}")

    # ---------------------------------------------------------- reliability table
    rel_rows = []

    def add_level(level, question, bs, pt, m_meas_, m_full_, n_units):
        ss, dd = pt['SS']['equal_weight_mean'], pt['DD']['equal_weight_mean']
        fd = full_depth_reliability(ss, dd, m_meas_, m_full_)
        v = fd['reliability_k_replicate_mean_full_depth']
        verdict = 'GO' if v >= 0.5 else ('CONDITIONAL GO' if v >= 0.25 else 'NO-GO')
        rel_rows.append({
            'level': level, 'scientific_question': question, 'n_evaluation_units': n_units,
            'r_SS_EMPIRICAL': round(ss, 5), 'r_DD_EMPIRICAL': round(dd, 5),
            'r_DD_ci_lo': round(bs['DD']['ci_lo'], 5), 'r_DD_ci_hi': round(bs['DD']['ci_hi'], 5),
            'split_depth_m': round(m_meas_, 3), 'full_depth_m': round(m_full_, 3),
            'reliability_3rep_full_depth_MODEL': round(v, 5),
            'single_rep_full_depth_MODEL': round(fd['single_replicate_full_depth'], 5),
            'verdict_vs_prereg_thresholds': verdict})
        return v

    n_dmc = len(np.unique(groups))
    add_level('A_instance_interaction', 'Does THIS genomic instance show a motif-motif interaction?',
              bs_D, pt_D, m_meas, m_full, len(insts))
    add_level('B_motif_combination_interaction', 'Does THIS motif PAIR interact on average across its instances?',
              bs_dmc, X.summarize(pairs, conds), m_meas, m_full, n_dmc)
    add_level('C_overall_activity', 'How active is this reporter construct overall?',
              bs_Y, pt_Y, m_meas, m_full, len(insts))
    # the DMC row needs DMC-level point estimates, recomputed from the bootstrap means
    for r in rel_rows:
        if r['level'] == 'B_motif_combination_interaction':
            ss, dd = bs_dmc['SS']['mean'], bs_dmc['DD']['mean']
            fd = full_depth_reliability(ss, dd, m_meas, m_full)
            v = fd['reliability_k_replicate_mean_full_depth']
            r.update({'r_SS_EMPIRICAL': round(ss, 5), 'r_DD_EMPIRICAL': round(dd, 5),
                      'reliability_3rep_full_depth_MODEL': round(v, 5),
                      'single_rep_full_depth_MODEL': round(fd['single_replicate_full_depth'], 5),
                      'verdict_vs_prereg_thresholds':
                          'GO' if v >= 0.5 else ('CONDITIONAL GO' if v >= 0.25 else 'NO-GO')})

    # ---------------------------------------------------------- write
    def wcsv(name, rows):
        if not rows:
            return
        with open(os.path.join(out_dir, name), 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)

    wcsv('normalization_comparison.csv', norm_rows)
    wcsv('reliability_comparison.csv', rel_rows)
    wcsv('depth_curve.csv', [{'m_barcodes': m, 'r_DD_mean': round(r, 6),
                              'r_SS_mean': round(rss, 6), 'n_obs': len(by_m[m]),
                              'n_instances_common': len(dc_insts)}
                             for m, r, rss in zip(ms, rs, rs_ss)])
    per_cell = []
    for c in conds:
        for cell, v in pt_D[c]['per_cell'].items():
            per_cell.append({'condition': c, 'cell_type': cell,
                             'r_interaction': round(v, 5),
                             'r_activity': round(pt_Y[c]['per_cell'][cell], 5)})
    wcsv('per_cell_type.csv', per_cell)

    summary = {
        'run_mode': 'FULL' if SCALE == 1 else f'SMOKE(scale={SCALE})',
        'n_instances': len(insts), 'n_motif_pairs': int(n_dmc),
        'depth': {'full_m': m_full, 'split_m': m_meas},
        'EMPIRICAL': {'interaction': {c: pt_D[c]['equal_weight_mean'] for c in conds},
                      'activity': {c: pt_Y[c]['equal_weight_mean'] for c in conds},
                      'bootstrap_instance': bs_D, 'bootstrap_activity': bs_Y,
                      'bootstrap_dmc': bs_dmc},
        'MODEL_DEPENDENT': {
            'depth_fit': fit, 'depth_model_check_passes': bool(model_ok),
            'depth_curve_r_SS': dict(zip(map(str, ms), rs_ss)),
            'depth_curve_n_instances_common': len(dc_insts),
            'instance_full_depth': full_depth_reliability(
                pt_D['SS']['equal_weight_mean'], pt_D['DD']['equal_weight_mean'], m_meas, m_full),
            'activity_full_depth': full_depth_reliability(
                pt_Y['SS']['equal_weight_mean'], pt_Y['DD']['equal_weight_mean'], m_meas, m_full),
            'dmc_full_depth': full_depth_reliability(
                bs_dmc['SS']['mean'], bs_dmc['DD']['mean'], m_meas, m_full)},
        'n_splits': n_splits, 'n_boot': n_boot, 'seconds': round(time.time() - t0, 1)}
    with open(os.path.join(out_dir, 'summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=2, sort_keys=True, default=float)
    log('wrote ' + out_dir)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
