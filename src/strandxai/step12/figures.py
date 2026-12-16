"""One readable figure: spacing, localization and strand discrepancy, apart.

The three panels are deliberately NOT combined into a single score. Step 6A's
central result is that these are distinct quantities, and a figure that merged
them would assert the opposite.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["make_figure"]

COLOURS = {
    "nt500m": "#1b6ca8",
    "dnabert2": "#c45a1e",
    "hyenadna": "#2e8b57",
    "B_undilated": "#e08214",
    "C_dilated": "#4575b4",
}
LABELS = {
    "nt500m": "NT-500M",
    "dnabert2": "DNABERT-2",
    "hyenadna": "HyenaDNA",
    "B_undilated": "CNN B (RF 25)",
    "C_dilated": "CNN C (RF 71)",
}


def make_figure(results: Path, out_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    predictions = pd.read_csv(results / "prediction_metrics.csv")
    loc_path = results / "localization_per_sequence.csv"
    bc_path = results / "bc_reference_150bp.csv"
    unc_path = results / "uncertainty.csv"

    primary = predictions[
        (predictions["pooling"] == "mean")
        & (predictions["regime"] == "forward_only")
    ]
    models = [m for m in ("nt500m", "dnabert2", "hyenadna") if m in set(primary["model"])]

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.5))

    # -- Panel A: spacing -------------------------------------------------
    ax = axes[0]
    width = 0.36
    x = np.arange(len(models))
    uncertainty = pd.read_csv(unc_path) if unc_path.exists() else None
    for offset, endpoint, hatch in (
        (-width / 2, "valid_positive_recall", None),
        (width / 2, "invalid_gap_rejection", "//"),
    ):
        values, lo, hi = [], [], []
        for model in models:
            row = primary[
                (primary["model"] == model) & (primary["orientation"] == "forward")
            ]
            value = float(row[endpoint].iloc[0])
            values.append(value)
            if uncertainty is not None:
                u = uncertainty[
                    (uncertainty["model"] == model)
                    & (uncertainty["endpoint"] == endpoint)
                    & (uncertainty["orientation"] == "forward")
                ]
                lo.append(value - float(u["ci_low"].iloc[0]) if len(u) else 0.0)
                hi.append(float(u["ci_high"].iloc[0]) - value if len(u) else 0.0)
            else:
                lo.append(0.0)
                hi.append(0.0)
        ax.bar(
            x + offset,
            values,
            width,
            yerr=[lo, hi],
            capsize=3,
            hatch=hatch,
            color=[COLOURS[m] for m in models],
            edgecolor="black",
            linewidth=0.6,
            alpha=0.85 if hatch is None else 0.55,
            label="valid-positive recall" if hatch is None else "invalid-gap rejection",
        )
    ax.axhline(0.5, color="grey", ls=":", lw=1)
    ax.text(
        len(models) - 0.45, 0.515, "chance", fontsize=7, color="grey", ha="right"
    )
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[m] for m in models], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("rate")
    ax.set_title("A  Spacing: the two endpoints separately", fontsize=9, loc="left")
    ax.legend(fontsize=6.5, frameon=False, loc="upper left")

    # -- Panel B: localization --------------------------------------------
    ax = axes[1]
    if loc_path.exists():
        loc = pd.read_csv(loc_path)
        entries, colours = [], []
        for model in models:
            sub = loc[loc["model"] == model]
            if len(sub):
                entries.append((LABELS[model], sub["p16"].to_numpy()))
                colours.append(COLOURS[model])
        if bc_path.exists():
            bc = pd.read_csv(bc_path)
            for system in ("B_undilated", "C_dilated"):
                rows = bc[bc["system"] == system]
                if len(rows):
                    entries.append(
                        (LABELS[system] + " · 6A", rows["p16_mean"].to_numpy())
                    )
                    colours.append(COLOURS[system])
        if entries:
            positions = np.arange(len(entries))
            parts = ax.boxplot(
                [e[1] for e in entries],
                positions=positions,
                widths=0.55,
                patch_artist=True,
                showfliers=False,
                medianprops=dict(color="black", lw=1.1),
            )
            for patch, colour in zip(parts["boxes"], colours):
                patch.set_facecolor(colour)
                patch.set_alpha(0.55)
            for position, (_, values) in zip(positions, entries):
                jitter = (np.random.default_rng(0).random(len(values)) - 0.5) * 0.22
                ax.plot(position + jitter, values, ".", ms=2.2, color="black", alpha=0.45)
            ax.set_xticks(positions)
            ax.set_xticklabels(
                [e[0] for e in entries], fontsize=6.5, rotation=28, ha="right"
            )
        ax.axhline(16 / 150, color="grey", ls=":", lw=1)
        ax.text(0.02, 16 / 150 + 0.02, "random", fontsize=7, color="grey")
        ax.axhline(1.0, color="firebrick", ls="--", lw=1)
        ax.text(0.02, 0.95, "oracle / motif scan = 1.00", fontsize=7, color="firebrick")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("ISM precision@16 (A ∪ B)")
    ax.set_title("B  Localization, 60 fixed positives", fontsize=9, loc="left")

    # -- Panel C: strand discrepancy --------------------------------------
    ax = axes[2]
    gaps, disagreements, colours, names = [], [], [], []
    for model in models:
        row = primary[
            (primary["model"] == model) & (primary["orientation"] == "forward")
        ]
        if not len(row):
            continue
        gaps.append(float(row["paired_abs_prob_gap_mean"].iloc[0]))
        disagreements.append(float(row["threshold_disagreement_rate"].iloc[0]))
        colours.append(COLOURS[model])
        names.append(LABELS[model])
    x = np.arange(len(names))
    ax.bar(x - 0.18, gaps, 0.36, color=colours, edgecolor="black", lw=0.6, alpha=0.85,
           label="mean |Δp| forward vs RC")
    ax.bar(x + 0.18, disagreements, 0.36, color=colours, edgecolor="black", lw=0.6,
           alpha=0.5, hatch="//", label="threshold disagreement")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylim(0, max([*gaps, *disagreements, 0.1]) * 1.35)
    ax.set_ylabel("rate / probability")
    ax.set_title("C  Strand discrepancy (same threshold)", fontsize=9, loc="left")
    ax.legend(fontsize=6.5, frameon=False)

    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=7.5)
    fig.suptitle(
        "Step 12 — frozen DNA-model encoders + standardised linear readout, "
        "artificial V2-B, 150 bp (reused benchmark)",
        fontsize=9.5,
        y=1.02,
    )
    fig.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for suffix, kwargs in ((".pdf", {}), (".png", {"dpi": 600})):
        path = out_dir / f"fig_step12_overview{suffix}"
        fig.savefig(path, bbox_inches="tight", **kwargs)
        written.append(path)
    plt.close(fig)
    return written
