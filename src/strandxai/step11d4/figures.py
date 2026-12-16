"""Step 11D.4 figures and decision matrix."""
import sys, os, json, csv, math
import numpy as np
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.size': 7.5,
                            'axes.linewidth': 0.7})
import matplotlib.pyplot as plt

MM = 1 / 25.4
BLUE, GREY, RED, GREEN = '#2166ac', '#bdbdbd', '#b2182b', '#1a9850'
LAB = {'A_marginal': 'A main effect', 'B_marginal': 'B main effect',
       'S_signed_diff': 'signed diff\nA−B  (=Y10−Y01)', 'abs_diff': '|A|−|B|\nPRIMARY',
       'T_total': 'total A+B\n(=Y11−Y00)', 'D_interaction': 'interaction D\n(11D.3)',
       'A_given_B_absent': 'A | B absent', 'A_given_B_present': 'A | B present',
       'B_given_A_absent': 'B | A absent', 'B_given_A_present': 'B | A present',
       'winner_larger_abs': 'which feature is\nlarger  PRIMARY',
       'direction_A': 'sign of A', 'direction_B': 'sign of B'}


def main(out_dir, fig_dir, res_dir):
    os.makedirs(fig_dir, exist_ok=True); os.makedirs(res_dir, exist_ok=True)
    rel = {r['endpoint']: r for r in csv.DictReader(open(os.path.join(out_dir, 'reliability_summary.csv')))}
    rank = list(csv.DictReader(open(os.path.join(out_dir, 'ranking_agreement.csv'))))
    sens = list(csv.DictReader(open(os.path.join(out_dir, 'sensitivity_analysis.csv'))))
    S = json.load(open(os.path.join(out_dir, 'summary.json')))

    fig, ax = plt.subplots(2, 2, figsize=(180 * MM, 142 * MM))

    # ---- A continuous endpoints
    a = ax[0, 0]
    order = ['A_marginal', 'B_marginal', 'T_total', 'S_signed_diff', 'abs_diff', 'D_interaction']
    xs = np.arange(len(order))
    dd = [float(rel[k]['r_DD']) for k in order]
    lo = [float(rel[k]['r_DD']) - float(rel[k]['ci_lo']) for k in order]
    hi = [float(rel[k]['ci_hi']) - float(rel[k]['r_DD']) for k in order]
    ss = [float(rel[k]['r_SS_shared_control']) for k in order]
    a.bar(xs - 0.2, ss, 0.38, color=GREY, edgecolor='k', lw=0.5, label='SS shared (inflated)')
    cols = [RED if k in ('abs_diff', 'D_interaction') else BLUE for k in order]
    a.bar(xs + 0.2, dd, 0.38, color=cols, edgecolor='k', lw=0.5, label='DD disjoint (valid)')
    a.errorbar(xs + 0.2, dd, yerr=[lo, hi], fmt='none', ecolor='k', lw=0.9, capsize=2)
    a.axhline(0.50, color=GREEN, ls='--', lw=0.9); a.axhline(0.25, color=RED, ls='--', lw=0.9)
    a.text(-0.48, 0.525, 'GO 0.50', fontsize=5.8, color=GREEN, ha='left')
    a.text(-0.48, 0.195, 'NO-GO 0.25', fontsize=5.8, color=RED, ha='left')
    for x, v, h in zip(xs + 0.2, dd, hi):
        a.text(x, v + h + 0.045, f'{v:.2f}', ha='center', fontsize=6.3)
    short = {'A_marginal': 'A main', 'B_marginal': 'B main', 'T_total': 'total A+B',
             'S_signed_diff': 'signed A−B', 'abs_diff': '|A|−|B|\nPRIMARY',
             'D_interaction': 'interaction D'}
    a.set_xticks(xs); a.set_xticklabels([short[k] for k in order], fontsize=6,
                                        rotation=24, ha='right')
    a.set_ylabel('replicate correlation'); a.set_ylim(0, 1.30)
    a.set_title('A  Main effects reach the conditional band;\nthe primary |A|−|B| does not', fontsize=7.5)
    a.legend(loc='upper center', fontsize=6.3, frameon=False, ncol=2)

    # ---- B binary endpoints vs baselines
    a = ax[0, 1]
    bn = ['winner_larger_abs', 'direction_A', 'direction_B']
    base = {r['endpoint']: r for r in rank if r['condition'] == 'DD_disjoint' and float(r['tie_band']) == 0}
    xs = np.arange(len(bn))
    raw = [float(base[k]['raw_agreement']) for k in bn]
    maj = [float(base[k]['majority_baseline']) for k in bn]
    kap = [float(base[k]['kappa']) for k in bn]
    a.bar(xs - 0.22, raw, 0.4, color=BLUE, edgecolor='k', lw=0.5, label='observed agreement')
    a.bar(xs + 0.22, maj, 0.4, color=GREY, edgecolor='k', lw=0.5, label='majority baseline')
    for x, r_, m_, k_ in zip(xs, raw, maj, kap):
        a.text(x, max(r_, m_) + 0.035, f'excess {r_-m_:+.3f}\nκ = {k_:.3f}',
               ha='center', fontsize=6, color=RED)
    a.axhline(0.5, color='k', ls=':', lw=0.7)
    a.set_xticks(xs); a.set_xticklabels([LAB[k] for k in bn], fontsize=6)
    a.set_ylabel('agreement between replicates'); a.set_ylim(0, 1.0)
    a.set_title('B  Agreement barely exceeds simply\npredicting the more common feature', fontsize=7.5)
    a.legend(loc='upper center', fontsize=6.3, frameon=False, ncol=2)

    # ---- C tie-band sweep
    a = ax[1, 0]
    tb = [r for r in rank if r['endpoint'] == 'winner_larger_abs' and r['condition'] == 'DD_disjoint']
    tb = sorted(tb, key=lambda r: float(r['tie_band']))
    x = [float(r['tie_band']) for r in tb]
    k = [float(r['kappa']) for r in tb]
    n = [float(r['n_instances']) for r in tb]
    a.plot(x, k, 'o-', color=BLUE, lw=1.2, ms=4.5, label='κ (chance-corrected)')
    a.axhline(0.25, color=RED, ls='--', lw=0.9)
    a.text(0.02, 0.262, 'NO-GO threshold 0.25', fontsize=6, color=RED)
    a.set_xlabel('tie band: minimum |A|−|B| retained (log$_2$)')
    a.set_ylabel("Cohen's κ, which feature is larger")
    a.set_ylim(0, 0.33); a.set_xlim(-0.03, 0.55)
    a2 = a.twinx()
    a2.plot(x, n, 's--', color=GREY, lw=1.0, ms=3.5, label='instances retained')
    a2.set_ylabel('instances retained', color='#777777'); a2.set_ylim(0, 2400)
    a2.tick_params(axis='y', colors='#777777')
    for xi, ki, ni in zip(x, k, n):
        a.text(xi, ki + 0.018, f'{ki:.3f}\nn={ni:.0f}', ha='center', fontsize=5.8)
    a.set_title('C  Discarding near-ties helps, but never\nreaches the threshold (sensitivity only)', fontsize=7.5)
    a.legend(loc='upper left', fontsize=6.3, frameon=False)

    # ---- D per cell type
    a = ax[1, 1]
    cells = [r for r in sens if r['kind'] == 'cell_type']
    cells.sort(key=lambda r: r['analysis'])
    names = [r['analysis'].replace('cell_type_', '') for r in cells]
    sv = [float(r['S_signed_diff_DD']) for r in cells]
    av = [float(r['abs_diff_DD']) for r in cells]
    kv = [float(r['winner_kappa_DD']) for r in cells]
    xs = np.arange(len(names))
    a.bar(xs - 0.27, sv, 0.26, color='#92c5de', edgecolor='k', lw=0.5, label='signed diff A−B')
    a.bar(xs, av, 0.26, color=BLUE, edgecolor='k', lw=0.5, label='|A|−|B| (primary)')
    a.bar(xs + 0.27, kv, 0.26, color=RED, edgecolor='k', lw=0.5, label='κ winner (primary)')
    a.axhline(0.25, color=RED, ls='--', lw=0.9)
    a.set_xticks(xs); a.set_xticklabels(names, rotation=32, ha='right', fontsize=6)
    a.set_ylabel('reliability statistic'); a.set_ylim(0, 0.72)
    a.set_title('D  No cell type reaches the threshold on\neither primary endpoint', fontsize=7.5)
    a.legend(loc='upper center', fontsize=6.3, frameon=False, ncol=2)

    fig.tight_layout(pad=0.9)
    fig.savefig(os.path.join(fig_dir, 'fig1_individual_effects.pdf'))
    fig.savefig(os.path.join(fig_dir, 'fig1_individual_effects.png'), dpi=600)
    plt.close(fig)

    # ---------------------------------------------------- decision matrix
    conf = {r['analysis']: r for r in sens if r['kind'] == 'confounder'}
    inf = [r for r in sens if r['kind'] == 'influence']
    norm = {r['analysis']: r for r in sens if r['kind'] == 'normalization'}
    w = base['winner_larger_abs']
    rows = [
        {'requirement': 'PRIMARY: relative absolute-effect importance reproducible (continuous)',
         'evidence': f"|A|-|B| r_DD = {rel['abs_diff']['r_DD']} "
                     f"[{rel['abs_diff']['ci_lo']}, {rel['abs_diff']['ci_hi']}]",
         'status': 'EMPIRICAL', 'threshold': '0.25', 'verdict': rel['abs_diff']['verdict']},
        {'requirement': 'PRIMARY: which feature is larger reproducible (binary)',
         'evidence': f"kappa = {w['kappa']} [{w['kappa_ci_lo']}, {w['kappa_ci_hi']}]; raw "
                     f"{w['raw_agreement']} vs majority baseline {w['majority_baseline']} "
                     f"(excess {w['excess_over_majority']})",
         'status': 'EMPIRICAL', 'threshold': "kappa 0.25", 'verdict': w['verdict']},
        {'requirement': 'Individual main effect A reproducible',
         'evidence': f"r_DD = {rel['A_marginal']['r_DD']} [{rel['A_marginal']['ci_lo']}, {rel['A_marginal']['ci_hi']}]",
         'status': 'EMPIRICAL', 'threshold': '0.25', 'verdict': rel['A_marginal']['verdict']},
        {'requirement': 'Individual main effect B reproducible',
         'evidence': f"r_DD = {rel['B_marginal']['r_DD']} [{rel['B_marginal']['ci_lo']}, {rel['B_marginal']['ci_hi']}]",
         'status': 'EMPIRICAL', 'threshold': '0.25', 'verdict': rel['B_marginal']['verdict']},
        {'requirement': 'Signed difference A-B reproducible',
         'evidence': f"r_DD = {rel['S_signed_diff']['r_DD']} [{rel['S_signed_diff']['ci_lo']}, {rel['S_signed_diff']['ci_hi']}]",
         'status': 'EMPIRICAL', 'threshold': '0.25', 'verdict': rel['S_signed_diff']['verdict']},
        {'requirement': 'Effect directions reproducible',
         'evidence': f"sign(A) kappa = {base['direction_A']['kappa']}, sign(B) kappa = {base['direction_B']['kappa']}",
         'status': 'EMPIRICAL', 'threshold': 'kappa 0.25', 'verdict': rel['direction_A']['verdict']},
        {'requirement': 'Conditional effects reproducible (all four)',
         'evidence': 'r_DD ' + ', '.join(rel[k]['r_DD'] for k in
                     ['A_given_B_absent', 'A_given_B_present', 'B_given_A_absent', 'B_given_A_present']),
         'status': 'EMPIRICAL', 'threshold': '0.25', 'verdict': 'NO-GO (all four)'},
        {'requirement': 'CONFOUNDER: feature-order bias excluded',
         'evidence': f"first-named motif wins in {float(conf['feature_order_bias']['S_signed_diff_DD']):.3f} "
                     f"of instances; prevalence in the split analysis {float(w['prevalence_A']):.3f}",
         'status': 'EMPIRICAL', 'threshold': '~0.5', 'verdict': 'EXCLUDED (no bias)'},
        {'requirement': 'CONFOUNDER: motif annotation length excluded',
         'evidence': conf['confounder_annotation_length']['note'] +
                     f"; r = {float(conf['confounder_annotation_length']['S_signed_diff_DD']):.4f}",
         'status': 'EMPIRICAL', 'threshold': '|r| < 0.1', 'verdict': 'EXCLUDED'},
        {'requirement': 'CONFOUNDER: unequal scramble strength excluded',
         'evidence': conf['confounder_scramble_strength']['note'] +
                     f"; r = {float(conf['confounder_scramble_strength']['S_signed_diff_DD']):.4f}",
         'status': 'EMPIRICAL', 'threshold': '|r| < 0.1', 'verdict': 'EXCLUDED'},
        {'requirement': 'CONFOUNDER: influential motif groups excluded',
         'evidence': 'leave-one-TF-out (148-223 instances dropped): |A|-|B| r_DD '
                     + '-'.join([f"{min(float(r['abs_diff_DD']) for r in inf):.3f}",
                                 f"{max(float(r['abs_diff_DD']) for r in inf):.3f}"]),
         'status': 'EMPIRICAL', 'threshold': 'stable', 'verdict': 'EXCLUDED'},
        {'requirement': 'CONFOUNDER: shared technical noise excluded from the valid arm',
         'evidence': f"SS shared control is inflated to {rel['abs_diff']['r_SS_shared_control']} "
                     f"for |A|-|B| and {rel['winner_larger_abs']['r_SS_shared_control']} for the winner kappa",
         'status': 'EMPIRICAL', 'threshold': 'n/a', 'verdict': 'HANDLED by the DD design'},
        {'requirement': 'CONFOUNDER: normalization choice excluded',
         'evidence': f"published(divide) |A|-|B| {norm['normalization_published_divide']['abs_diff_DD']}, "
                     f"kappa {norm['normalization_published_divide']['winner_kappa_DD']}; "
                     f"ours {norm['normalization_ours']['abs_diff_DD']}, "
                     f"kappa {norm['normalization_ours']['winner_kappa_DD']}",
         'status': 'RECONSTRUCTED + ALTERNATIVE', 'threshold': 'n/a', 'verdict': 'EXCLUDED (same answer)'},
        {'requirement': 'CONFOUNDER: original dataset selection (DMCs chosen for co-enrichment)',
         'evidence': '11D.1 established DMCs were selected for prior co-enrichment; nothing in these '
                     'measurements can undo that selection',
         'status': 'NOT TESTABLE', 'threshold': 'n/a', 'verdict': 'NOT EXCLUDABLE'},
        {'requirement': 'Measurement depth excluded as the limiting factor',
         'evidence': 'kappa by barcodes/config m=2..5: ' + ', '.join(
             f"{r['analysis'][-2:]}={float(r['winner_kappa_DD']):.3f}" for r in sens if r['kind'] == 'depth'),
         'status': 'EMPIRICAL', 'threshold': 'n/a', 'verdict': 'PARTIAL - rises with depth, still below threshold'},
    ]
    with open(os.path.join(res_dir, 'decision_matrix.csv'), 'w', newline='') as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wtr.writeheader(); wtr.writerows(rows)
    print('figures + decision matrix written')
    for r in rows:
        print(f"  [{r['status'][:12]:12s}] {r['requirement'][:58]:58s} -> {r['verdict']}")


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3])
