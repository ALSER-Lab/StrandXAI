"""Step 11D.3 figures + final tables."""
import sys, os, json, csv, math
import numpy as np
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.size': 7.5,
                            'axes.linewidth': 0.7, 'xtick.major.width': 0.7,
                            'ytick.major.width': 0.7})
import matplotlib.pyplot as plt

MM = 1 / 25.4
C_EMP, C_MOD, C_BAD, C_OK = '#2166ac', '#b2182b', '#999999', '#1a9850'


def needed_depth(vT, vB, vR, m_meas, target, k=3):
    """Barcodes/config needed to reach `target` reliability under the 1/m law."""
    den = target * (vB + vR / k)
    if den <= 0:
        return float('nan')
    f = (vT - target * vT) / den
    return m_meas / f if f > 0 else float('nan')


def main(out_dir, fig_dir, res_dir):
    os.makedirs(fig_dir, exist_ok=True); os.makedirs(res_dir, exist_ok=True)
    s = json.load(open(os.path.join(out_dir, 'summary.json')))
    E, M = s['EMPIRICAL'], s['MODEL_DEPENDENT']
    b, by, bd = E['bootstrap_instance'], E['bootstrap_activity'], E['bootstrap_dmc']
    dc = list(csv.DictReader(open(os.path.join(out_dir, 'depth_curve.csv'))))
    nc = list(csv.DictReader(open(os.path.join(out_dir, 'normalization_comparison.csv'))))
    pc = list(csv.DictReader(open(os.path.join(out_dir, 'per_cell_type.csv'))))

    fig, ax = plt.subplots(2, 2, figsize=(180 * MM, 140 * MM))

    # ---- A: the 2x2 sharing factorial
    a = ax[0, 0]
    conds = ['SS', 'SD', 'DS', 'DD']
    lab = ['SS\nboth\nshared', 'SD\ndenominator\ndisjoint', 'DS\nbarcodes\ndisjoint', 'DD\nboth\ndisjoint']
    xs = np.arange(4)
    dv = [E['interaction'][c] for c in conds]
    yv = [E['activity'][c] for c in conds]
    a.bar(xs - 0.2, yv, 0.38, color='#9ecae1', edgecolor='k', lw=0.5, label='activity Y')
    a.bar(xs + 0.2, dv, 0.38, color=C_EMP, edgecolor='k', lw=0.5, label='interaction D')
    a.errorbar(3 + 0.2, b['DD']['mean'], yerr=[[b['DD']['mean'] - b['DD']['ci_lo']],
               [b['DD']['ci_hi'] - b['DD']['mean']]], fmt='none', ecolor='k', lw=0.9, capsize=2)
    for x, v in zip(xs + 0.2, dv):
        a.text(x, v + 0.03, f'{v:.2f}', ha='center', fontsize=6.5)
    dd_den = b['denominator_contribution_SS_minus_SD']['mean']
    dd_bar = b['barcode_contribution_SS_minus_DS']['mean']
    a.set_xticks(xs); a.set_xticklabels(lab, fontsize=6)
    a.set_ylabel('replicate correlation'); a.set_ylim(0, 1.46)
    a.set_title('A  Sharing factorial: barcode effects exceed\nthe shared denominator', fontsize=7.5)
    a.legend(loc='upper center', fontsize=6.5, frameon=False, ncol=2)
    a.text(1.5, 1.09, f'interaction D:  removing the shared denominator costs '
                      f'{dd_den:.2f},\nremoving the shared barcodes costs {dd_bar:.2f}',
           fontsize=6, ha='center', color='#333333')

    # ---- B: depth curve + failed model
    a = ax[0, 1]
    ms = np.array([float(r['m_barcodes']) for r in dc])
    rd = np.array([float(r['r_DD_mean']) for r in dc])
    a.plot(ms, rd, 'o-', color=C_EMP, lw=1.2, ms=4, label='measured $r_{DD}$')
    f = M['depth_fit']
    if f.get('status') == 'FITTED':
        mm = np.linspace(1.8, 9.2, 60)
        inv = f['intercept'] + f['slope_s2_over_vT'] / mm
        pr = np.where(inv > 0, 1.0 / inv, np.nan)
        a.plot(mm, pr, '--', color=C_BAD, lw=1.0, label='1/m model (rejected)')
    a.axvline(8.976, color='k', ls=':', lw=0.8)
    a.text(8.80, 0.30, 'full depth\n8.98', fontsize=6, ha='right')
    a.axhline(0.25, color=C_MOD, ls='--', lw=0.9)
    a.text(2.0, 0.265, 'pre-registered NO-GO threshold 0.25', fontsize=6, color=C_MOD)
    a.set_xlabel('barcodes per configuration (m)'); a.set_ylabel('$r_{DD}$, interaction')
    a.set_ylim(0, 0.42); a.set_xlim(1.7, 9.4)
    a.set_title('B  Depth does not rescue it; the 1/m model\nfails its own check (intercept −10.9, not 1)',
                fontsize=7.5)
    a.legend(loc='upper left', fontsize=6.5, frameon=False)

    # ---- C: per cell type
    a = ax[1, 0]
    cells = sorted({r['cell_type'] for r in pc})
    dcell = [float(next(r for r in pc if r['cell_type'] == c and r['condition'] == 'DD')['r_interaction']) for c in cells]
    ycell = [float(next(r for r in pc if r['cell_type'] == c and r['condition'] == 'DD')['r_activity']) for c in cells]
    xs = np.arange(len(cells))
    a.bar(xs - 0.2, ycell, 0.38, color='#9ecae1', edgecolor='k', lw=0.5, label='activity Y')
    a.bar(xs + 0.2, dcell, 0.38, color=C_EMP, edgecolor='k', lw=0.5, label='interaction D')
    a.axhline(0.25, color=C_MOD, ls='--', lw=0.9)
    a.text(len(cells) - 0.5, 0.28, 'NO-GO threshold', fontsize=6, color=C_MOD, ha='right')
    a.set_xticks(xs); a.set_xticklabels(cells, rotation=35, ha='right', fontsize=6)
    a.set_ylabel('$r_{DD}$ (disjoint barcodes)'); a.set_ylim(0, 1.26)
    a.set_title('C  Every cell type agrees: no cherry-pick\ncould change the verdict', fontsize=7.5)
    a.legend(loc='upper center', fontsize=6.5, frameon=False, ncol=2)

    # ---- D: normalization arms
    a = ax[1, 1]
    names = [r['arm'] for r in nc]
    short = ['ours\n(alternative)', 'published\ndivide, log', 'published\ndivide, shrunk',
             'published\nmultiply, log', 'published\nmultiply, shrunk'][:len(names)]
    short = [t.replace('published', 'pub.') for t in short]
    ss = [float(r['r_SS_interaction']) for r in nc]
    dd = [float(r['r_DD_interaction']) for r in nc]
    xs = np.arange(len(names))
    a.bar(xs - 0.2, ss, 0.38, color='#cccccc', edgecolor='k', lw=0.5, label='SS (shared)')
    a.bar(xs + 0.2, dd, 0.38, color=C_EMP, edgecolor='k', lw=0.5, label='DD (disjoint)')
    for x, v in zip(xs + 0.2, dd):
        a.text(x, v + 0.03, f'{v:.3f}', ha='center', fontsize=6)
    a.axhline(0.25, color=C_MOD, ls='--', lw=0.9)
    a.set_xticks(xs); a.set_xticklabels(short, fontsize=6, rotation=22, ha='right')
    a.set_ylabel('replicate correlation, interaction'); a.set_ylim(0, 1.32)
    a.set_title('D  The published normalization gives the\nsame answer as ours', fontsize=7.5)
    a.legend(loc='upper center', fontsize=6.5, frameon=False, ncol=2)

    fig.tight_layout(pad=0.9)
    fig.savefig(os.path.join(fig_dir, 'fig1_reassessment.pdf'))
    fig.savefig(os.path.join(fig_dir, 'fig1_reassessment.png'), dpi=600)
    plt.close(fig)

    # ---------------------------------------------------- sensitivity + decision
    c = M['instance_full_depth']['components_at_measured_depth']
    m_meas, m_full = M['instance_full_depth']['m_measured'], M['instance_full_depth']['m_full']
    need25 = needed_depth(c['true_signal'], c['shared_barcode_and_denominator'],
                          c['replicate_specific'], m_meas, 0.25)
    need50 = needed_depth(c['true_signal'], c['shared_barcode_and_denominator'],
                          c['replicate_specific'], m_meas, 0.50)
    rows = [
        {'requirement': 'Interaction reproducible per genomic instance',
         'evidence': f"r_DD = {b['DD']['mean']:.4f} [{b['DD']['ci_lo']:.4f}, {b['DD']['ci_hi']:.4f}] "
                     f"at m={m_meas:.2f}; <=0.055 at every m in 2..5",
         'status': 'EMPIRICAL', 'threshold': '0.25', 'verdict': 'FAIL'},
        {'requirement': 'Interaction reproducible per motif combination',
         'evidence': f"r_DD = {bd['DD']['mean']:.4f} [{bd['DD']['ci_lo']:.4f}, {bd['DD']['ci_hi']:.4f}]",
         'status': 'EMPIRICAL', 'threshold': '0.25', 'verdict': 'FAIL'},
        {'requirement': 'Overall reporter activity reproducible',
         'evidence': f"r_DD = {by['DD']['mean']:.4f} [{by['DD']['ci_lo']:.4f}, {by['DD']['ci_hi']:.4f}]",
         'status': 'EMPIRICAL', 'threshold': '0.50', 'verdict': 'PASS'},
        {'requirement': 'Reduction attributable to the shared denominator alone',
         'evidence': f"denominator {b['denominator_contribution_SS_minus_SD']['mean']:.4f} vs "
                     f"barcodes {b['barcode_contribution_SS_minus_DS']['mean']:.4f} - barcodes dominate",
         'status': 'EMPIRICAL', 'threshold': 'n/a', 'verdict': 'FAIL (11D.2 claim refuted)'},
        {'requirement': 'Full-depth extrapolation identified',
         'evidence': f"1/m model intercept {M['depth_fit'].get('intercept', float('nan')):.2f}, "
                     f"must be 1.0; R2 {M['depth_fit'].get('r2_of_linearisation', float('nan')):.3f}",
         'status': 'MODEL CHECK', 'threshold': 'intercept~1', 'verdict': 'FAIL -> UNIDENTIFIED'},
        {'requirement': 'Published normalization changes the conclusion',
         'evidence': 'reconstructed published (divide,log) r_DD = '
                     f"{float(nc[1]['r_DD_interaction']):.4f} vs ours {float(nc[0]['r_DD_interaction']):.4f}",
         'status': 'RECONSTRUCTED', 'threshold': 'n/a', 'verdict': 'NO - same conclusion'},
        {'requirement': 'Depth that would reach the 0.25 floor (1/m law, unvalidated)',
         'evidence': f"{need25:.1f} barcodes/config needed vs {m_full:.2f} available "
                     f"({need50:.1f} for 0.50)",
         'status': 'MODEL-DEPENDENT', 'threshold': f'{m_full:.2f} available', 'verdict': 'FAIL'},
    ]
    with open(os.path.join(res_dir, 'decision_matrix.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(json.dumps({'needed_m_for_0.25': need25, 'needed_m_for_0.50': need50,
                      'm_full_available': m_full}, indent=2))
    print('figures + decision matrix written')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3])
