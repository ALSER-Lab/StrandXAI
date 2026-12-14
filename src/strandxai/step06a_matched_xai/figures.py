"""Figures A-E for Step 6A Matched XAI (LNCS 122 mm width, Okabe-Ito, PDF + 600 dpi PNG).

Same style as ``step06a_fixed_epoch.figures``: B orange, C blue. All panels use
replicate 1 and the 60-positive common subset unless the caption says otherwise.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from strandxai.step06a_fixed_epoch.figures import COLOR, TEXT_WIDTH_IN, _save, _style

ARCHS = ("B_undilated", "C_dilated")
ABBR = {"B_undilated": "B (RF 25 bp)", "C_dilated": "C (RF 71 bp)"}
METHOD_TXT = {
    "saliency_l2": "Saliency\n(L2)", "input_x_gradient": "Input×Grad\n(= signed sal.)",
    "integrated_gradients_zero": "IG\n(zero)", "integrated_gradients_uniform": "IG\n(uniform)",
    "deeplift_zero": "DeepLIFT\n(zero)", "in_silico_mutagenesis": "ISM",
}
SHORT_M = {"saliency_l2": "Sal-L2", "input_x_gradient": "I×G", "integrated_gradients_zero": "IG-0",
           "integrated_gradients_uniform": "IG-U", "deeplift_zero": "DL-0", "in_silico_mutagenesis": "ISM"}
MOTIF_COL = {"a": "#009E73", "b": "#CC79A7"}


def _sel(rows, **kw):
    return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]


def fig_a(plt, run_rows, ctrl, methods, out):
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 2.1))
    w = 0.36
    rng = np.random.default_rng(0)
    for i, m in enumerate(methods):
        for j, arch in enumerate(ARCHS):
            v = np.array([r["p16"] for r in _sel(run_rows, replicate="1", architecture=arch, method=m,
                                                  example_set="primary_subset60")])
            x = i + (j - 0.5) * w
            ax.bar(x, v.mean(), w * 0.92, color=COLOR[arch], alpha=0.85, label=ABBR[arch] if i == 0 else None)
            ax.errorbar(x, v.mean(), yerr=v.std(ddof=1), color="k", lw=0.6, capsize=1.5)
            ax.scatter(x + rng.uniform(-w / 4, w / 4, len(v)), v, s=2.5, color="k", alpha=0.45, lw=0, zorder=3)
    for L, ls in ((150, "--"), (300, ":")):
        rr = [c["p16"] for c in ctrl if c["method"] == "control_random_closed_form" and c["length_bp"] == L
              and c["example_set"] == "primary_subset60"][0]
        ax.axhline(rr, color="0.4", lw=0.6, ls=ls, label=f"random, {L} bp ({rr:.3f})")
    ax.axhline(1.0, color="0.2", lw=0.6, label="oracle (1.0)")
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([METHOD_TXT[m] for m in methods])
    ax.set_ylabel("Precision@16 (motif A ∪ B)")
    ax.set_ylim(0, 1.05)
    ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    _save(fig, out, "fig_A_p16_by_method")
    plt.close(fig)


def fig_b(plt, run_rows, methods, out):
    fig, axes = plt.subplots(2, 3, figsize=(TEXT_WIDTH_IN, 3.0), sharex=True, sharey=True)
    for ax, m in zip(axes.flat, methods):
        for arch in ARCHS:
            rs = _sel(run_rows, replicate="1", architecture=arch, method=m, example_set="primary_subset60")
            for r in rs:
                mk = "o" if r["model"] == "standard" else "^"
                ax.scatter(r["clf_bad_spacing_acc"], r["p16"], s=9, marker=mk, color=COLOR[arch],
                           edgecolor="k" if r["length_bp"] == 300 else "none", lw=0.4, alpha=0.9)
        ax.set_title(SHORT_M[m])
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(0, 1.0)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="", marker="o", color=COLOR[a], label=ABBR[a]) for a in ARCHS]
    h += [Line2D([], [], ls="", marker="o", color="0.5", label="standard"),
          Line2D([], [], ls="", marker="^", color="0.5", label="RC-aug."),
          Line2D([], [], ls="", marker="o", color="w", markeredgecolor="k", label="300 bp (outlined)")]
    fig.legend(handles=h, ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.04))
    fig.supxlabel("Test accuracy on incorrect-spacing negatives (epoch 60)", fontsize=7.5)
    fig.supylabel("Precision@16 (A ∪ B)", fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, out, "fig_B_spacing_accuracy_vs_localization")
    plt.close(fig)


def fig_c(plt, out_dir: Path, config, subset_ids, by_id, out):
    spec = config["figure_c_examples"]
    ids = subset_ids[150]
    chosen = []
    for want in ("le20", "gt20"):
        for rid in ids:
            g = by_id[rid].generation["gap"]
            if (want == "le20" and g <= 20) or (want == "gt20" and g > 20):
                chosen.append(rid)
                break
    methods = spec["methods"]
    arr = {a: np.load(out_dir / "replicate_1" / a / "arrays" / "L150_standard_seed0.npz", allow_pickle=True) for a in ARCHS}
    nrow = len(chosen) * len(ARCHS)
    fig, axes = plt.subplots(nrow, len(methods), figsize=(TEXT_WIDTH_IN, 0.62 * nrow + 0.4), sharex=True)
    for e, rid in enumerate(chosen):
        rec = by_id[rid]
        g = rec.generation
        for a_i, arch in enumerate(ARCHS):
            A = arr[arch]
            rids = [str(x) for x in A["record_ids"]]
            p = float(A["prob_forward"][rids.index(rid)])
            for j, m in enumerate(methods):
                ax = axes[e * len(ARCHS) + a_i, j]
                index = list(A[f"{m}__index"])
                row = index.index(rids.index(rid))
                v = np.abs(A[f"{m}__forward"][row].astype(float))
                v = v / (v.max() or 1)
                ax.axvspan(*g["a_span"], color=MOTIF_COL["a"], alpha=0.25, lw=0)
                ax.axvspan(*g["b_span"], color=MOTIF_COL["b"], alpha=0.25, lw=0)
                top = np.argsort(-v, kind="stable")[:16]
                ax.bar(np.arange(len(v)) + 0.5, v, 1.0, color=COLOR[arch], lw=0)
                ax.scatter(top + 0.5, np.full(16, 1.08), s=1.2, color="k", lw=0)
                ax.set_ylim(0, 1.15)
                ax.set_yticks([])
                ax.set_xlim(0, len(v))
                if e == 0 and a_i == 0:
                    ax.set_title(SHORT_M[m], pad=16)
                if j == 0:
                    ax.set_ylabel(f"{arch[0]}\np={p:.2f}", rotation=0, ha="right", va="center", fontsize=6.5)
            if a_i == 0:
                axes[e * len(ARCHS), 0].annotate(f"{rid} (gap {g['gap']} bp)", (0, 1.14), xycoords="axes fraction",
                                                 fontsize=6, ha="left")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=MOTIF_COL["a"], alpha=0.4, label="motif A"),
                        Patch(color=MOTIF_COL["b"], alpha=0.4, label="motif B"),
                        Patch(color="k", label="dots: top-16 positions")],
               ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.03))
    fig.supxlabel("Position (bp); |attribution| scaled to max = 1; seed 0, standard, 150 bp", fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save(fig, out, "fig_C_attribution_maps")
    plt.close(fig)


def fig_d(plt, rank_rows, methods, out):
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.3), sharey=True)
    for ax, arch in zip(axes, ARCHS):
        for i, m in enumerate(methods):
            p8 = _sel(rank_rows, replicate="1", metric="legacy_p8", architecture=arch, method=m)[0]
            p16 = _sel(rank_rows, replicate="1", metric="p16", architecture=arch, method=m)[0]
            ax.plot([i, i], [p8["mean"], p16["mean"]], color=COLOR[arch], lw=0.8, alpha=0.6)
            ax.scatter(i, p8["mean"], s=14, facecolor="white", edgecolor=COLOR[arch], lw=0.9, zorder=3,
                       label="legacy: motif A, P@8" if i == 0 else None)
            ax.scatter(i, p16["mean"], s=14, color=COLOR[arch], zorder=3,
                       label="corrected: A ∪ B, P@16" if i == 0 else None)
            ax.annotate(f"#{p8['rank_of_mean']}", (i, p8["mean"]), xytext=(5, -2), textcoords="offset points",
                        fontsize=5.5, color="0.35")
            ax.annotate(f"#{p16['rank_of_mean']}", (i, p16["mean"]), xytext=(5, -2), textcoords="offset points",
                        fontsize=5.5, color="k")
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels([SHORT_M[m] for m in methods], rotation=45, ha="right")
        ax.set_xlim(-0.5, len(methods) - 0.3)
        ax.set_title(ABBR[arch], color=COLOR[arch])
        ax.legend(frameon=False, loc="lower right", fontsize=5.5)
    axes[0].set_ylabel("Mean precision (12 runs); #rank")
    axes[0].set_ylim(0, 1.05)
    fig.tight_layout()
    _save(fig, out, "fig_D_legacy_vs_corrected")
    plt.close(fig)


def fig_e(plt, aug_rows, methods, out):
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.4))
    w = 0.2
    for ax, metric, lab, ylim in ((axes[0], "strand_r", "Forward vs aligned-RC map (Pearson r)", (-0.6, 1.05)),
                                  (axes[1], "rc_p16", "Precision@16 of aligned-RC map", (0, 1.05))):
        k = 0
        for arch in ARCHS:
            for model, alpha in (("standard", 0.4), ("rc_augmented", 1.0)):
                for i, m in enumerate(methods):
                    r = _sel(aug_rows, replicate="1", metric=metric, architecture=arch, method=m)[0]
                    mean = r["standard_mean"] if model == "standard" else r["rc_aug_mean"]
                    sd = r["standard_sd"] if model == "standard" else r["rc_aug_sd"]
                    x = i + (k - 1.5) * w
                    ax.bar(x, mean, w * 0.92, color=COLOR[arch], alpha=alpha,
                           label=f"{arch[0]}, {'RC-aug.' if model == 'rc_augmented' else 'standard'}" if i == 0 else None)
                    ax.errorbar(x, mean, yerr=sd, color="k", lw=0.5, capsize=1)
                k += 1
        ax.axhline(0, color="0.3", lw=0.5)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels([SHORT_M[m] for m in methods], rotation=45, ha="right")
        ax.set_ylabel(lab, fontsize=6.5)
        ax.set_ylim(*ylim)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _save(fig, out, "fig_E_strand_consistency")
    plt.close(fig)


def make_from_csv(results_dir, out_dir, config):
    """Rebuild all figures from the saved CSVs (no re-scoring or bootstrap)."""
    import csv

    from strandxai.nn.dataset import load_records
    from strandxai.step05.pipeline import data_dir_for

    def load(name):
        rows = list(csv.DictReader(open(Path(results_dir) / name)))
        for r in rows:
            for k, v in r.items():
                if k in ("replicate", "architecture", "method", "model", "example_set", "metric", "best", "worst"):
                    continue
                try:
                    r[k] = int(v) if v.lstrip("-").isdigit() else float(v)
                except (ValueError, AttributeError):
                    pass
        return rows
    records = load_records(data_dir_for(config["benchmark"]))
    by_id = {r.record_id: r for r in records}
    subset_ids = {L: [r.record_id for r in sorted((r for r in records if r.split == "test" and r.label == 1
                                                  and r.length == L), key=lambda r: r.record_id)][:60]
                  for L in (150, 300)}
    make_all(results_dir, out_dir, config, load("per_run_localization.csv"), load("method_rankings.csv"),
             load("rc_augmentation_effect.csv"), load("controls.csv"), None, subset_ids, by_id)


def make_all(results_dir, out_dir, config, run_rows, rank_rows, aug_rows, ctrl, clf, subset_ids, by_id):
    plt = _style()
    out = Path(results_dir) / "figures"
    methods = list(config["distinct_methods"])
    fig_a(plt, run_rows, ctrl, methods, out)
    fig_b(plt, run_rows, methods, out)
    try:
        fig_c(plt, Path(out_dir), config, subset_ids, by_id, out)
    except FileNotFoundError as exc:  # smoke runs may lack seed-0 arrays
        print(f"[6a-xai] figure C skipped: {exc}")
    fig_d(plt, rank_rows, methods, out)
    fig_e(plt, aug_rows, methods, out)
