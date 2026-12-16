"""Step 11D.2 figure: activity agreement vs interaction agreement vs the
disjoint-barcode check. One figure, four panels, vector PDF + 600 dpi PNG."""
import sys, os, csv, json, collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from strandxai.step11d2.common import ASSAY
from strandxai.step11d2 import reliability as R

matplotlib.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42,
                            'font.size': 7, 'axes.linewidth': 0.6,
                            'xtick.major.width': 0.6, 'ytick.major.width': 0.6})
CY = '#0072B2'    # activity Y
CD = '#E69F00'    # interaction D
CS = '#D55E00'    # shared
CJ = '#009E73'    # disjoint
MM = 1 / 25.4


def main(count_path, out_dir, fig_dir, cfg_path):
    os.makedirs(fig_dir, exist_ok=True)
    cfg = json.load(open(cfg_path))
    alpha = cfg['activity_scale']['pseudocount_alpha']
    summ = json.load(open(os.path.join(out_dir, 'reliability_summary.json')))
    agr = list(csv.DictReader(open(os.path.join(out_dir, 'replicate_agreement.csv'))))
    dj = list(csv.DictReader(open(os.path.join(out_dir, 'disjoint_barcode.csv'))))
    draws = np.load(os.path.join(out_dir, 'bootstrap_r3_draws.npy'))

    d = R.Data(count_path, 10)
    Y, D = d.matrices(alpha=alpha, scale='log2')
    cells = list(ASSAY)

    fig, axes = plt.subplots(2, 2, figsize=(180 * MM, 140 * MM))
    fig.suptitle('Step 11D.2 — MPRA reliability: overall activity reproduces, the interaction does not',
                 fontsize=9, y=0.985)

    # ---- A: per-cell-type single-replicate reliability, Y vs D ----
    ax = axes[0, 0]
    ry = [float(np.mean([float(a['pearson']) for a in agr
                         if a['cell_type'] == c and a['endpoint'] == 'activity_Y'])) for c in cells]
    rd = [float(np.mean([float(a['pearson']) for a in agr
                         if a['cell_type'] == c and a['endpoint'] == 'interaction_D'])) for c in cells]
    x = np.arange(len(cells)); w = 0.38
    ax.bar(x - w / 2, ry, w, color=CY, label='activity $Y$')
    ax.bar(x + w / 2, rd, w, color=CD, label='interaction $D$')
    ax.axhline(0, color='k', lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels(cells, rotation=30, ha='right')
    ax.set_ylabel('single-replicate Pearson $r_1$')
    ax.set_title('A  Agreement between biological replicates\n(shared barcodes, as normally computed)',
                 fontsize=7.5, loc='left')
    ax.legend(frameon=False, fontsize=6.5, loc='upper center', ncol=2)
    ax.set_ylim(min(0, min(rd) - 0.08), 1.34)

    # ---- B: paired scatter of D, replicate 1 vs 2, all six cell types ----
    ax = axes[0, 1]
    for c in cells:
        ci = [d.si[s] for s in ASSAY[c]]
        ax.scatter(D[:, ci[0]], D[:, ci[1]], s=1.0, alpha=0.18, linewidths=0, label=c)
    lim = np.nanpercentile(np.abs(D), 99.5)
    ax.plot([-lim, lim], [-lim, lim], color='k', lw=0.6, ls='--')
    ax.axhline(0, color='#999999', lw=0.5); ax.axvline(0, color='#999999', lw=0.5)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel('$D$, biological replicate 1 (log$_2$)')
    ax.set_ylabel('$D$, biological replicate 2 (log$_2$)')
    ax.set_title(f'B  Interaction $D$, replicate 1 vs 2, all 6 cell types\n(n={D.shape[0]} instances each, shared barcodes)',
                 fontsize=7.5, loc='left')
    ax.legend(frameon=False, fontsize=5.5, markerscale=5, ncol=2, loc='upper left')

    # ---- C: disjoint vs shared-matched barcodes, BOTH endpoints ----
    ax = axes[1, 0]
    g = lambda key: [np.mean([float(r[key]) for r in dj if r['cell_type'] == c]) for c in cells]
    shD, diD, shY, diY = g('r_shared_matched'), g('r_disjoint'), g('rY_shared_matched'), g('rY_disjoint')
    for i_, c in enumerate(cells):
        ax.plot([i_ - 0.17, i_ + 0.17], [shY[i_], diY[i_]], color='#9ecae1', lw=0.8, zorder=1)
        ax.plot([i_ - 0.17, i_ + 0.17], [shD[i_], diD[i_]], color='#f0b267', lw=0.8, zorder=1)
    ax.scatter(x - 0.17, shY, s=20, color=CY, marker='s', zorder=3, label='$Y$ shared barcodes')
    ax.scatter(x + 0.17, diY, s=20, facecolors='none', edgecolors=CY, marker='s',
               linewidths=0.9, zorder=3, label='$Y$ disjoint, own input')
    ax.scatter(x - 0.17, shD, s=24, color=CD, zorder=3, label='$D$ shared barcodes')
    ax.scatter(x + 0.17, diD, s=24, facecolors='none', edgecolors=CD,
               linewidths=0.9, zorder=3, label='$D$ disjoint, own input')
    ax.axhline(0, color='k', lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels(cells, rotation=30, ha='right')
    ax.set_ylabel('Pearson $r$ between replicates')
    ax.set_ylim(-0.05, 1.46)
    ax.set_title('C  Disjoint barcodes with their own input:\n$D$ collapses, $Y$ largely survives',
                 fontsize=7.5, loc='left')
    ax.legend(frameon=False, fontsize=5.8, ncol=2, loc='upper center')

    # ---- D: variance decomposition of D ----
    ax = axes[1, 1]
    vcp = summ['shared_input_check']['variance_components_per_cell']
    sig = [vcp[c]['var_true_signal'] for c in cells]
    shr = [vcp[c]['var_shared_barcode_input'] for c in cells]
    rpl = [vcp[c]['var_replicate_specific'] for c in cells]
    ax.bar(x, sig, 0.62, color='#009E73', label='true instance signal')
    ax.bar(x, shr, 0.62, bottom=sig, color='#D55E00',
           label='shared barcode/plasmid error (same in all 3 reps)')
    ax.bar(x, rpl, 0.62, bottom=np.array(sig) + np.array(shr), color='#999999',
           label='replicate-specific error')
    for i_, c in enumerate(cells):
        ax.text(i_, 0.02, f"{sig[i_]*100:.1f}%", ha='center', va='bottom',
                fontsize=5.6, color='white', fontweight='bold')
    ax.set_xticks(x); ax.set_xticklabels(cells, rotation=30, ha='right')
    ax.set_ylabel('share of variance in $D$')
    ax.set_ylim(0, 1.30)
    vc = summ['shared_input_check']['variance_components']
    ax.set_title(f"D  Variance of $D$: naive $r_3$={vc['naive_spearman_brown_r3']:.2f}, "
                 f"actual={vc['reliability_of_k_replicate_mean']:.3f}\n(the shared term never averages away)",
                 fontsize=7.5, loc='left')
    ax.legend(frameon=False, fontsize=5.8, loc='upper center', ncol=1)

    fig.tight_layout(rect=[0, 0, 1, 0.965])
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(fig_dir, f'fig1_reliability.{ext}'),
                    dpi=600 if ext == 'png' else None, bbox_inches='tight')
    print('wrote fig1_reliability.{pdf,png}')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
