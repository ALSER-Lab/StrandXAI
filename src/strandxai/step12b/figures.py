"""Step 12B figure: the positional ladder against its two controls."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["make_figure"]

LADDER = ["mean_full", "mean_proj", "bins2_proj", "bins5_proj", "bins10_proj", "bins25_proj"]
TICK = ["mean\n(Step 12)", "mean\nproj", "2 bins\n75 bp", "5 bins\n30 bp", "10 bins\n15 bp", "25 bins\n6 bp"]
COLOURS = {"nt500m": "#1b6ca8", "dnabert2": "#c45a1e", "hyenadna": "#2e8b57"}
LABELS = {"nt500m": "NT-500M", "dnabert2": "DNABERT-2", "hyenadna": "HyenaDNA"}


def make_figure(results: Path, out_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arms = pd.read_csv(results / "arm_metrics.csv")
    comparisons = pd.read_csv(results / "paired_comparisons.csv")
    models = [m for m in COLOURS if m in set(arms["model"])]

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.7))

    # -- Panel A: the ladder, with both controls as reference lines ---------
    ax = axes[0]
    x = np.arange(len(LADDER))
    for model in models:
        sub = arms[arms["model"] == model].set_index("arm")
        ax.plot(x, [sub.loc[a, "auroc_pos_vs_bad"] for a in LADDER], "o-",
                color=COLOURS[model], lw=1.6, ms=5, label=LABELS[model])
        ax.axhline(sub.loc["bins25_proj_shuffled", "auroc_pos_vs_bad"],
                   color=COLOURS[model], ls="--", lw=1.0, alpha=0.65)
    onehot = arms[arms["arm"] == "onehot_full"]["auroc_pos_vs_bad"].iloc[0]
    ax.axhline(onehot, color="firebrick", ls="-.", lw=1.5)
    ax.text(1.15, onehot - 0.020,
            "one-hot: perfect position, NO encoder = %.3f" % onehot,
            fontsize=6.8, color="firebrick")
    ax.axhline(0.5, color="grey", ls=":", lw=1.2)
    ax.text(len(LADDER) - 1.02, 0.504, "chance", fontsize=7, color="grey", ha="right")
    ax.set_xticks(x)
    ax.set_xticklabels(TICK, fontsize=6.8)
    ax.set_ylabel("AUROC, positives vs invalid gap")
    ax.set_ylim(0.40, 0.64)
    ax.set_title("A  More positional resolution does not recover spacing\n"
                 "(dashed = each model's shuffled-position capacity control)",
                 fontsize=8.5, loc="left")
    ax.legend(fontsize=7, frameon=False, loc="lower right")

    # -- Panel B: paired differences, with both references ------------------
    ax = axes[1]
    rows = []
    for model in models:
        for arm in ["bins5_proj", "bins10_proj", "bins25_proj"]:
            for reference, marker in (("mean_full", "o"), ("bins25_proj_shuffled", "s")):
                r = comparisons[(comparisons.model == model) & (comparisons.arm == arm)
                                & (comparisons.reference == reference)]
                if len(r):
                    rows.append((model, arm, reference, marker,
                                 float(r["delta_auroc_pos_vs_bad"].iloc[0]),
                                 float(r["ci_low"].iloc[0]), float(r["ci_high"].iloc[0])))
    y = np.arange(len(rows))
    for i, (model, arm, reference, marker, point, low, high) in enumerate(rows):
        ax.plot([low, high], [i, i], color=COLOURS[model], lw=1.5,
                alpha=0.9 if reference == "mean_full" else 0.45)
        ax.plot(point, i, marker, color=COLOURS[model], ms=4.5,
                mfc=COLOURS[model] if reference == "mean_full" else "white")
    ax.axvline(0, color="black", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(
        ["%s %s %s" % (LABELS[m], a.replace("_proj", ""),
                       "vs mean" if r == "mean_full" else "vs SHUFFLED")
         for m, a, r, *_ in rows], fontsize=5.8)
    ax.set_xlabel("Δ AUROC (paired bootstrap, 95 % CI)")
    ax.set_title("B  Every positional gain is matched by the\ncapacity control",
                 fontsize=8.5, loc="left")
    ax.invert_yaxis()

    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=7)
    fig.suptitle("Step 12B — testing the pooling hypothesis: it is NOT supported",
                 fontsize=10, y=1.03)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for suffix, kw in ((".pdf", {}), (".png", {"dpi": 600})):
        path = out_dir / f"fig_step12b_positional{suffix}"
        fig.savefig(path, bbox_inches="tight", **kw)
        written.append(path)
    plt.close(fig)
    return written
