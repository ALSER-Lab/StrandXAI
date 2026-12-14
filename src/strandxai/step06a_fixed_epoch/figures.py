"""Figures A-D for Step 6A-FixedEpoch, sized for Springer LNCS (122 mm text width).

Okabe-Ito colours (colour-blind safe): B orange, C blue. Thin lines are
individual seeds; thick lines are the seed mean. Vector PDF (TrueType fonts
embedded) plus a 600 dpi PNG of each.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

COLOR = {"B_undilated": "#E69F00", "C_dilated": "#0072B2"}
SHORT = {"B_undilated": "B: undilated (RF 25 bp)", "C_dilated": "C: dilated (RF 71 bp)"}
MODEL_TXT = {"standard": "standard", "rc_augmented": "RC-augmented"}
TEXT_WIDTH_IN = 122 / 25.4


def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })
    return plt


def _save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=600)


def _curves(plt, runs, config, key: str, ylabel: str, ylim, orig_stops, name: str, out: Path, title: str):
    lengths, models, seeds = config["lengths"], config["models"], config["seeds"]
    fig, axes = plt.subplots(len(models), len(lengths), figsize=(TEXT_WIDTH_IN, 3.3), sharex=True, sharey=True)
    for i, m in enumerate(models):
        for j, L in enumerate(lengths):
            ax = axes[i, j]
            for arch in COLOR:
                ys = []
                for s in seeds:
                    r = runs.get((arch, L, m, s))
                    if r is None:
                        continue
                    y = np.array([h[key] for h in r["history"]])
                    ys.append(y)
                    ax.plot(np.arange(1, len(y) + 1), y, color=COLOR[arch], lw=0.5, alpha=0.45)
                    stop = orig_stops.get((arch, L, m, s))
                    if stop:  # where Step 6A's early stopping ended this run
                        ax.plot(stop, y[stop - 1], marker="v", ms=3.2, color=COLOR[arch],
                                mec="black", mew=0.3, ls="none", zorder=4)
                if ys:
                    ax.plot(np.arange(1, len(ys[0]) + 1), np.mean(ys, 0), color=COLOR[arch], lw=1.5,
                            label=SHORT[arch])
            ax.set_title(f"{L} bp, {MODEL_TXT[m]}", pad=2)
            if ylim:
                ax.set_ylim(*ylim)
            ax.set_xlim(0, config["training"]["epochs"] + 1)
            ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
            ax.grid(axis="y", lw=0.3, alpha=0.4)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    from matplotlib.lines import Line2D

    handles.append(Line2D([], [], marker="v", ls="none", color="grey", mec="black", mew=0.3, ms=3.2))
    labels.append("original early-stop epoch")
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.supxlabel("Training epoch (22 optimizer updates per epoch)", fontsize=7.5, y=0.0)
    fig.supylabel(ylabel.replace("\n", " "), fontsize=7.5, x=0.0)
    fig.tight_layout(h_pad=0.6, w_pad=0.6)
    _save(fig, out, name)
    plt.close(fig)


def make_all(results_dir: Path, runs: dict, config: dict[str, Any], orig_rows: list[dict]) -> None:
    plt = _style()
    out = Path(results_dir) / "figures"
    orig_stops = {(r["architecture"], r["length_bp"], r["model"], r["seed"]): r["orig_epochs_completed"]
                  for r in orig_rows}
    E = int(config["primary_epoch"])

    # Figure A — validation bad-spacing accuracy
    _curves(plt, runs, config, "val_acc_bad_spacing", "Val. accuracy,\nincorrect-spacing negatives",
            (-0.02, 1.02), orig_stops, "figA_val_bad_spacing_accuracy", out, "")
    # Figure B — validation loss
    max_loss = max(h["val_loss"] for r in runs.values() for h in r["history"])
    _curves(plt, runs, config, "val_loss", "Validation BCE loss", (0, min(max_loss * 1.05, 2.5)),
            orig_stops, "figB_val_loss", out, "")

    # Figure C — matched epoch-60 test comparison, paired by seed
    lengths, models, seeds = config["lengths"], config["models"], config["seeds"]
    panels = (("acc_bad_spacing", "Test accuracy, incorrect-\nspacing negatives (primary)"),
              ("accuracy", "Test accuracy, all sequences"))
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.2))
    groups = [(L, m) for L in lengths for m in models]
    for ax, (key, ylabel) in zip(axes, panels):
        for g, (L, m) in enumerate(groups):
            xb, xc = g - 0.17, g + 0.17
            bvals, cvals = [], []
            for k, s in enumerate(seeds):
                rb, rc = runs.get(("B_undilated", L, m, s)), runs.get(("C_dilated", L, m, s))
                if rb is None or rc is None:
                    continue
                b = rb["test"][str(E)]["forward"][key]
                c = rc["test"][str(E)]["forward"][key]
                bvals.append(b)
                cvals.append(c)
                jit = (k - 1) * 0.035
                ax.plot([xb + jit, xc + jit], [b, c], color="0.6", lw=0.5, zorder=1)
                ax.scatter([xb + jit], [b], s=9, color=COLOR["B_undilated"], edgecolor="black", lw=0.3, zorder=3)
                ax.scatter([xc + jit], [c], s=9, color=COLOR["C_dilated"], edgecolor="black", lw=0.3, zorder=3)
            if bvals:
                ax.hlines(np.mean(bvals), xb - 0.11, xb + 0.11, color=COLOR["B_undilated"], lw=1.6, zorder=2)
                ax.hlines(np.mean(cvals), xc - 0.11, xc + 0.11, color=COLOR["C_dilated"], lw=1.6, zorder=2)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([f"{L} bp\n{'std.' if m == 'standard' else 'RC-aug.'}" for L, m in groups])
        ax.set_ylabel(ylabel)
        ax.set_ylim(-0.02 if key == "acc_bad_spacing" else 0.45, 1.02)
        if key == "acc_bad_spacing":
            ax.axhline(0.5, color="0.3", lw=0.4, ls=":", zorder=0)
        ax.grid(axis="y", lw=0.3, alpha=0.4)
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], marker="o", ls="none", color=COLOR[a], mec="black", mew=0.3, ms=4, label=SHORT[a])
               for a in COLOR]
    handles.append(Line2D([], [], color="0.6", lw=0.5, label="same seed (paired)"))
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(w_pad=1.0)
    _save(fig, out, "figC_epoch60_test_comparison")
    plt.close(fig)

    # Figure D — original (early stopping, best-val checkpoint) vs fixed 60 epochs
    if orig_rows:
        fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.3), sharey=True)
        for ax, (ok, fk, ylabel) in zip(axes, (
            ("orig_test_acc_bad_spacing", "fixed_test_acc_bad_spacing", "Test accuracy, incorrect-spacing negatives"),
            ("orig_test_accuracy", "fixed_test_accuracy", "Test accuracy, all sequences"),
        )):
            for arch, x0 in (("B_undilated", 0.0), ("C_dilated", 1.7)):
                rows = [r for r in orig_rows if r["architecture"] == arch]
                for r in rows:
                    mk = "o" if r["model"] == "standard" else "s"
                    ax.plot([x0, x0 + 0.8], [r[ok], r[fk]], color=COLOR[arch], lw=0.5, alpha=0.6)
                    ax.plot([x0], [r[ok]], marker=mk, ms=3, color=COLOR[arch], mec="black", mew=0.3)
                    ax.plot([x0 + 0.8], [r[fk]], marker=mk, ms=3, color=COLOR[arch], mec="black", mew=0.3)
                if rows:
                    ax.hlines(np.mean([r[ok] for r in rows]), x0 - 0.12, x0 + 0.12, color="black", lw=1.4)
                    ax.hlines(np.mean([r[fk] for r in rows]), x0 + 0.68, x0 + 0.92, color="black", lw=1.4)
            ax.set_xticks([0, 0.8, 1.7, 2.5])
            ax.set_xlim(-0.35, 2.85)
            ax.set_xticklabels(["B\nearly\nstop", "B\n60\nepochs", "C\nearly\nstop", "C\n60\nepochs"])
            ax.set_title(ylabel, pad=2)
            ax.set_ylim(-0.02, 1.02)
            ax.grid(axis="y", lw=0.3, alpha=0.4)
        axes[0].set_ylabel("Accuracy")
        handles = [Line2D([], [], marker="o", ls="none", color="0.5", mec="black", mew=0.3, ms=4, label="standard"),
                   Line2D([], [], marker="s", ls="none", color="0.5", mec="black", mew=0.3, ms=4, label="RC-augmented"),
                   Line2D([], [], color="black", lw=1.4, label="mean of 6 runs")]
        fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.06))
        fig.tight_layout(w_pad=1.0)
        _save(fig, out, "figD_original_vs_fixed_epoch")
        plt.close(fig)
