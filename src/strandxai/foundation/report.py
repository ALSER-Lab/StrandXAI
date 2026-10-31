"""Step 6B result files and figures.

Comparisons against the CNNs are read from Steps 5/6A's published files rather
than recomputed, so they cannot drift from what those reports stated.

Two rules are enforced in the output rather than left to the reader:
token-resolution and base-resolution attributions are tagged and never pooled,
and every token-resolution localization number is accompanied by the
token-resolution ceiling it should be read against.
"""

from __future__ import annotations

import csv
import gzip
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from strandxai.step05.report import paired_difference

__all__ = ["write_all"]

_DPI = 150
PRIMARY = "deletion_auc_normalised"
BONFERRONI_ALPHA = 0.05 / 3


def _finite(values: Iterable[Any]) -> list[float]:
    out = []
    for v in values:
        if v is None:
            continue
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if np.isfinite(f):
            out.append(f)
    return out


def _write_csv(rows: Sequence[dict[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = ((lambda: gzip.open(path, "wt", newline="")) if path.suffix == ".gz"
              else (lambda: path.open("w", newline="")))
    if not rows:
        with opener() as handle:
            handle.write("")
        return path
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with opener() as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def _aggregate(rows, group_keys, value_keys):
    per_seed: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    seqs: dict[tuple, set] = defaultdict(set)
    for row in rows:
        key = tuple(row.get(k) for k in group_keys) + (row.get("seed"),)
        if "record_id" in row:
            seqs[key].add(row["record_id"])
        for vk in value_keys:
            try:
                f = float(row.get(vk))
            except (TypeError, ValueError):
                continue
            if np.isfinite(f):
                per_seed[key][vk].append(f)
    seed_means = {k: {vk: float(np.mean(v)) for vk, v in vals.items() if v}
                  for k, vals in per_seed.items()}
    grouped: dict[tuple, list[tuple]] = defaultdict(list)
    for key in seed_means:
        grouped[key[:-1]].append(key)
    out = []
    for group, keys in sorted(grouped.items(), key=lambda kv: tuple(map(str, kv[0]))):
        row = dict(zip(group_keys, group))
        row["n_seeds"] = len(keys)
        row["n_sequences"] = int(np.mean([len(seqs[k]) for k in keys])) if seqs else 0
        for vk in value_keys:
            vals = [seed_means[k][vk] for k in keys if vk in seed_means[k]]
            row[f"{vk}_mean"] = float(np.mean(vals)) if vals else float("nan")
            row[f"{vk}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan")
        out.append(row)
    return out


def _cnn_reference(repo: Path) -> dict[str, list[dict]]:
    """Step 5 / 6A numbers, tagged by system, read from published files."""
    out: dict[str, list[dict]] = {"classification": [], "subtypes": [],
                                  "localization": [], "counterfactuals": []}
    p = repo / "results" / "step_06a" / "classification_metrics.csv"
    if p.exists():
        for row in csv.DictReader(p.open()):
            out["classification"].append({"system": row["architecture"], **row})
    p = repo / "results" / "step_06a" / "negative_subtype_analysis.csv"
    if p.exists():
        for row in csv.DictReader(p.open()):
            out["subtypes"].append({"system": row["architecture"], **row})
    p = repo / "results" / "step_06a" / "xai_localization.csv"
    if p.exists():
        for row in csv.DictReader(p.open()):
            out["localization"].append(
                {"system": row.get("architecture"), "resolution": "base", **row}
            )
    p = repo / "results" / "step_06a" / "motif_interaction_analysis.csv"
    if p.exists():
        for row in csv.DictReader(p.open()):
            if row.get("condition") == "FACTORIAL":
                out["counterfactuals"].append({"system": row["architecture"], **row})
    return out


def _setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _bar(ax, rows, metric, systems, groups, key=lambda r: (r["length_bp"], r["model"])):
    width = 0.8 / max(len(systems), 1)
    for j, system in enumerate(systems):
        xs, ys, es = [], [], []
        for i, g in enumerate(groups):
            cell = _finite(r[metric] for r in rows
                           if r.get("system") == system and key(r) == g)
            if not cell:
                continue
            xs.append(i + j * width - 0.4 + width / 2)
            ys.append(np.mean(cell)); es.append(np.std(cell))
        ax.bar(xs, ys, width=width, yerr=es, capsize=2, label=system)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f"{a}bp\n{b}" for a, b in groups], fontsize=7)


def plot_classification(rows, path: Path) -> Path:
    plt = _setup()
    systems = sorted({r["system"] for r in rows})
    groups = sorted({(r["length_bp"], r["model"]) for r in rows},
                    key=lambda g: (str(g[0]), str(g[1])))
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, metric, label in ((axes[0], "accuracy", "test accuracy"),
                              (axes[1], "roc_auc", "test ROC-AUC")):
        _bar(ax, rows, metric, systems, groups)
        ax.axhline(0.5, color="grey", linestyle=":", linewidth=1)
        ax.set_ylabel(label); ax.set_ylim(0.3, 1.02); ax.legend(fontsize=7)
        ax.set_title(f"V2-B {label}")
    fig.suptitle("Foundation model vs CNNs on the identical V2-B splits", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=_DPI); plt.close(fig)
    return path


def plot_rc(rows, path: Path) -> Path:
    plt = _setup()
    systems = sorted({r["system"] for r in rows})
    fig, ax = plt.subplots(figsize=(11, 5.5))
    width = 0.35
    for j, variant in enumerate(("standard", "rc_augmented")):
        xs, ys, es = [], [], []
        for i, system in enumerate(systems):
            cell = _finite(r["rc_agreement_rate"] for r in rows
                           if r["system"] == system and r["model"] == variant)
            if not cell:
                continue
            xs.append(i + j * width - width / 2)
            ys.append(np.mean(cell)); es.append(np.std(cell))
        ax.bar(xs, ys, width=width, yerr=es, capsize=3, label=variant)
    ax.axhline(0.5, color="red", linestyle="--", linewidth=1, label="chance agreement")
    ax.set_xticks(range(len(systems)))
    ax.set_xticklabels(systems, rotation=15, ha="right", fontsize=8)
    ax.set_ylabel("reverse-complement prediction agreement")
    ax.set_ylim(0, 1.05); ax.legend(fontsize=8)
    ax.set_title("Strand consistency: does augmentation matter more for stronger models?",
                 fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=_DPI); plt.close(fig)
    return path


def plot_localization(rows, path: Path) -> Path:
    plt = _setup()
    systems = sorted({r["system"] for r in rows if r.get("system")})
    methods = sorted({r["method"] for r in rows})
    fig, ax = plt.subplots(figsize=(14, 6))
    width = 0.8 / max(len(systems), 1)
    for j, system in enumerate(systems):
        xs, ys, es = [], [], []
        for i, method in enumerate(methods):
            cell = _finite(r.get("precision_at_k_mean", r.get("precision_at_k"))
                           for r in rows if r.get("system") == system and r["method"] == method)
            if not cell:
                continue
            xs.append(i + j * width - 0.4 + width / 2)
            ys.append(np.mean(cell)); es.append(np.std(cell))
        ax.bar(xs, ys, width=width, yerr=es, capsize=2, label=system)
    ceilings = _finite(r.get("token_resolution_ceiling_mean", r.get("token_resolution_ceiling"))
                       for r in rows)
    if ceilings:
        ax.axhline(np.mean(ceilings), color="black", linestyle="--", linewidth=1.3,
                   label=f"token-resolution ceiling ({np.mean(ceilings):.3f})")
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("precision@16 against the combined evidence mask")
    ax.set_ylim(0, 1.0); ax.legend(fontsize=8)
    ax.set_title(
        "Motif localization. Token-resolution methods cannot exceed the dashed ceiling;\n"
        "only in silico mutagenesis is base resolution.", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=_DPI); plt.close(fig)
    return path


def plot_evaluator(ranking_rows, path: Path) -> Path:
    plt = _setup()
    systems = sorted({r["system"] for r in ranking_rows})
    fig, axes = plt.subplots(1, len(systems), figsize=(6.5 * len(systems), 5), squeeze=False)
    for col, system in enumerate(systems):
        ax = axes[0][col]
        cell = [r for r in ranking_rows if r["system"] == system]
        operators = sorted({r["operator"] for r in cell})
        methods = sorted({r["method"] for r in cell})
        grid = np.full((len(methods), len(operators)), np.nan)
        for r in cell:
            grid[methods.index(r["method"]), operators.index(r["operator"])] = r["rank"]
        im = ax.imshow(grid, cmap="RdYlGn_r", aspect="auto")
        ax.set_xticks(range(len(operators)))
        ax.set_xticklabels(operators, rotation=25, ha="right", fontsize=7)
        ax.set_yticks(range(len(methods)))
        ax.set_yticklabels(methods, fontsize=7)
        for i in range(len(methods)):
            for j in range(len(operators)):
                if np.isfinite(grid[i, j]):
                    ax.text(j, i, f"{grid[i,j]:.0f}", ha="center", va="center", fontsize=8)
        ax.set_title(system, fontsize=9)
        fig.colorbar(im, ax=ax, label="rank (1 = most faithful)")
    fig.suptitle("Does the perturbation operator still reorder methods on a transformer?",
                 fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=_DPI); plt.close(fig)
    return path


def write_all(results: dict[str, Any], out_dir: Path | str, repo: Path) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    config = results["config"]
    reference = _cnn_reference(repo)

    classification = [r for s in results["systems"].values() for r in s["classification"]]
    classification_all = classification + reference["classification"]
    written["classification_metrics"] = _write_csv(
        classification_all, out_dir / "classification_metrics.csv")

    subtypes = [r for s in results["systems"].values() for r in s["negative_subtypes"]]
    written["negative_subtype_analysis"] = _write_csv(
        subtypes + reference["subtypes"], out_dir / "negative_subtype_analysis.csv")

    written["rc_consistency"] = _write_csv(
        _aggregate(classification_all, ("system", "length_bp", "model"),
                   ("rc_agreement_rate", "rc_mean_abs_prob_diff", "rc_max_abs_prob_diff")),
        out_dir / "rc_consistency.csv")

    interaction = [r for s in results["systems"].values() for r in s["counterfactuals"]]
    written["motif_interaction"] = _write_csv(
        interaction + reference["counterfactuals"], out_dir / "motif_interaction.csv")

    localization = [r for s in results["systems"].values() for r in s["localization"]]
    localization_summary = _aggregate(
        localization, ("system", "length_bp", "method", "resolution"),
        ("precision_at_k", "average_precision", "mass_fraction",
         "precision_motif_a", "precision_motif_b", "mass_motif_a", "mass_motif_b",
         "token_resolution_ceiling"))
    written["xai_localization"] = _write_csv(
        localization_summary + reference["localization"], out_dir / "xai_localization.csv")

    rc_attr = [r for s in results["systems"].values() for r in s["rc_attribution"]]
    written["rc_attribution"] = _write_csv(
        _aggregate(rc_attr, ("system", "length_bp", "method", "resolution"),
                   ("spearman", "cosine", "top_k_overlap")),
        out_dir / "rc_attribution_consistency.csv")

    faith = [r for s in results["systems"].values() for r in s["faithfulness"]]
    written["faithfulness_metrics"] = _write_csv(
        _aggregate(faith, ("system", "length_bp", "operator", "method", "resolution"),
                   (PRIMARY, "deletion_auc", "insertion_auc", "comprehensiveness")),
        out_dir / "faithfulness_metrics.csv")

    # ---- rankings, disagreement, paired differences ----
    from strandxai.faithfulness.rankings import rank_methods, ranking_disagreement

    ranking_rows, paired_rows, disagreement = [], [], []
    for system in sorted({r["system"] for r in faith}):
        by_operator: dict[str, dict[str, float]] = {}
        for operator in sorted({r["operator"] for r in faith if r["system"] == system}):
            per_method: dict[str, dict[str, float]] = {}
            scores: dict[str, float] = {}
            for method in sorted({r["method"] for r in faith if r["system"] == system}):
                acc: dict[str, list[float]] = defaultdict(list)
                for r in faith:
                    if (r["system"], r["operator"], r["method"]) != (system, operator, method):
                        continue
                    try:
                        v = float(r.get(PRIMARY))
                    except (TypeError, ValueError):
                        continue
                    if np.isfinite(v):
                        acc[r["record_id"]].append(v)
                if not acc:
                    continue
                per_method[method] = {k: float(np.mean(v)) for k, v in acc.items()}
                scores[method] = float(np.mean(list(per_method[method].values())))
            if not scores:
                continue
            ranks = rank_methods(scores, higher_is_better=False)
            by_operator[operator] = ranks
            for method, rank in ranks.items():
                ranking_rows.append({"system": system, "operator": operator,
                                     "method": method, "score": scores[method],
                                     "rank": rank, "metric": PRIMARY})
            for a, b in combinations(sorted(per_method), 2):
                stats = paired_difference(
                    per_method[a], per_method[b],
                    n_resamples=int(config["faithfulness"]["bootstrap"]["n_resamples"]),
                    seed=int(config["faithfulness"]["bootstrap"]["seed"]), confidence=0.95)
                adjusted = paired_difference(
                    per_method[a], per_method[b],
                    n_resamples=int(config["faithfulness"]["bootstrap"]["n_resamples"]),
                    seed=int(config["faithfulness"]["bootstrap"]["seed"]),
                    confidence=1 - BONFERRONI_ALPHA)
                paired_rows.append(
                    {"system": system, "operator": operator, "method_a": a, "method_b": b,
                     "analysis": "exploratory", **stats,
                     "bonferroni_ci_low": adjusted["ci_low"],
                     "bonferroni_ci_high": adjusted["ci_high"],
                     "excludes_zero_bonferroni": adjusted["excludes_zero"]})
        for row in ranking_disagreement(by_operator):
            disagreement.append({"system": system, **row})
    written["evaluator_rankings"] = _write_csv(ranking_rows, out_dir / "evaluator_rankings.csv")
    written["evaluator_disagreement"] = _write_csv(
        disagreement, out_dir / "evaluator_disagreement.csv")
    written["paired_comparisons"] = _write_csv(
        paired_rows, out_dir / "paired_comparisons.csv")

    manifest = {s: results["systems"][s]["checkpoints"] for s in results["systems"]}
    (out_dir / "model_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=float) + "\n")
    written["model_manifest"] = out_dir / "model_manifest.json"

    summary = {
        "step": "6b", "config": config,
        "primary_contrasts": config.get("primary_contrasts"),
        "bonferroni_alpha": BONFERRONI_ALPHA,
        "systems": sorted(results["systems"]),
        "n_classification_rows": len(classification),
        "n_localization_rows": len(localization),
        "n_faithfulness_rows": len(faith),
        "n_checkpoints": sum(len(v) for v in manifest.values()),
        "runtime_seconds": results.get("runtime_seconds"),
        "environment": results.get("environment"),
    }
    (out_dir / "experiment_summary.json").write_text(
        json.dumps(summary, indent=2, default=float) + "\n")
    written["experiment_summary"] = out_dir / "experiment_summary.json"

    if classification_all:
        written["classification_comparison"] = plot_classification(
            classification_all, out_dir / "classification_comparison.png")
        written["rc_consistency_png"] = plot_rc(
            classification_all, out_dir / "rc_consistency.png")
    if localization_summary:
        written["motif_localization"] = plot_localization(
            localization_summary, out_dir / "motif_localization.png")
    if ranking_rows:
        written["evaluator_comparison"] = plot_evaluator(
            ranking_rows, out_dir / "evaluator_comparison.png")
    return written
