#!/usr/bin/env python3
"""Small multiples of strand_fix_table.csv: 4 measures x 4 fixes, 25 bp vs 71 bp model. Usage: <csv> <out.png>"""
import csv, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
rows = list(csv.DictReader(open(sys.argv[1])))
fixes = ["no fix", "augmentation", "test-time averaging", "strand-symmetric by design"]
short = ["No fix", "Augment", "Test-time\naverage", "Symmetric\nby design"]
arch = {"B_undilated": ("25 bp model", "#257de0"), "C_dilated": ("71 bp model", "#f47230")}
panels = [("accuracy", "Accuracy"), ("prediction_strand_agreement", "Prediction agreement\nbetween strands"),
          ("map_strand_correlation", "Explanation agreement\nbetween strands (r)"),
          ("localization_combined_p16", "Finds both motifs\n(precision@16)")]
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#333", "xtick.color": "#555", "ytick.color": "#555"})
fig, axes = plt.subplots(1, 4, figsize=(15, 4.2), sharey=True)
w = 0.38
for ax, (col, title) in zip(axes, panels):
    for j, (a, (lab, c)) in enumerate(arch.items()):
        v = [float(next(r for r in rows if r["architecture"] == a and r["fix"] == f)[col]) for f in fixes]
        xs = [i + (j - 0.5) * (w + 0.02) for i in range(4)]
        ax.bar(xs, v, w, color=c, label=lab, edgecolor="white", linewidth=1)
        for x, y in zip(xs, v):
            ax.text(x, y + 0.015, f"{y:.2f}", ha="center", va="bottom", fontsize=8, color="#333")
    ax.set_title(title, fontsize=11, color="#111", loc="left")
    ax.set_xticks(range(4)); ax.set_xticklabels(short, fontsize=9)
    ax.set_ylim(0, 1.1); ax.grid(axis="y", color="#e6e6e6", linewidth=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, loc="upper right", ncol=2, fontsize=10)
fig.suptitle("Four ways to fix the strand problem (V2-B relational task, mean of 3 seeds x 2 lengths)", x=0.01, ha="left", fontsize=12, color="#111")
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(sys.argv[2], dpi=160)
