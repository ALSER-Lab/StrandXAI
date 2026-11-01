"""Step 7 result files and figures."""

from __future__ import annotations

import csv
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
    if not rows:
        path.write_text("")
        return path
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)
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


def _setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def write_all(results: dict[str, Any], out_dir: Path | str) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    config = results["config"]
    arms = results["arms"]

    classification, subtypes, interaction, localization, faith = [], [], [], [], []
    for name, payload in arms.items():
        for run in payload.get("training", {}).get("results", []):
            m = run["metrics_forward"]
            classification.append({
                "background": name, "length_bp": run["length"], "model": run["model"],
                "seed": run["seed"], "accuracy": m["accuracy"], "precision": m["precision"],
                "recall": m["recall"], "macro_f1": m["macro_f1"], "roc_auc": m["roc_auc"],
                "rc_agreement_rate": run["rc_consistency"]["agreement_rate"],
                "rc_mean_abs_prob_diff": run["rc_consistency"]["mean_abs_prob_diff"],
                "rc_max_abs_prob_diff": run["rc_consistency"]["max_abs_prob_diff"]})
        for r in payload.get("negative_subtypes", []):
            subtypes.append({"background": name, **r})
        for r in payload.get("counterfactuals", []):
            interaction.append({"background": name, **r})
        rows = [r for r in payload.get("attribution", {}).get("localization", [])
                if r.get("orientation") == "forward"]
        for agg in _aggregate(rows, ("length_bp", "model", "method"),
                              ("precision_at_k", "average_precision", "mass_fraction")):
            localization.append({"background": name, **agg})
        for r in payload.get("faithfulness", {}).get("rows", []):
            if r["population"] == "positive":
                faith.append({"background": name, **r})

    if "species" in results:
        for r in results["species"]["rows"]:
            classification.append({"background": "species_native", **r})
    written["classification_metrics"] = _write_csv(
        classification, out_dir / "classification_metrics.csv")
    written["negative_subtype_analysis"] = _write_csv(
        subtypes, out_dir / "negative_subtype_analysis.csv")
    written["motif_interaction"] = _write_csv(
        interaction, out_dir / "motif_interaction.csv")
    written["rc_consistency"] = _write_csv(
        _aggregate([c for c in classification if "rc_agreement_rate" in c],
                   ("background", "model"),
                   ("rc_agreement_rate", "rc_mean_abs_prob_diff", "rc_max_abs_prob_diff")),
        out_dir / "rc_consistency.csv")
    written["xai_localization"] = _write_csv(localization, out_dir / "xai_localization.csv")
    written["faithfulness_metrics"] = _write_csv(
        _aggregate(faith, ("background", "operator", "method"),
                   (PRIMARY, "deletion_auc", "insertion_auc", "comprehensiveness")),
        out_dir / "faithfulness_metrics.csv")
    if "species" in results:
        written["species_per_class"] = _write_csv(
            results["species"]["per_species"], out_dir / "species_per_class.csv")

    from strandxai.faithfulness.rankings import rank_methods, ranking_disagreement

    ranking_rows, paired_rows, disagreement = [], [], []
    for background in sorted({r["background"] for r in faith}):
        by_operator: dict[str, dict[str, float]] = {}
        for operator in sorted({r["operator"] for r in faith if r["background"] == background}):
            per_method, scores = {}, {}
            for method in sorted({r["method"] for r in faith if r["background"] == background}):
                acc: dict[str, list[float]] = defaultdict(list)
                for r in faith:
                    if (r["background"], r["operator"], r["method"]) != (background, operator, method):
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
                ranking_rows.append({"background": background, "operator": operator,
                                     "method": method, "score": scores[method],
                                     "rank": rank, "metric": PRIMARY})
            boot = config["faithfulness"]["bootstrap"]
            for a, b in combinations(sorted(per_method), 2):
                stats = paired_difference(per_method[a], per_method[b],
                                          n_resamples=int(boot["n_resamples"]),
                                          seed=int(boot["seed"]), confidence=0.95)
                adj = paired_difference(per_method[a], per_method[b],
                                        n_resamples=int(boot["n_resamples"]),
                                        seed=int(boot["seed"]),
                                        confidence=1 - BONFERRONI_ALPHA)
                paired_rows.append({"background": background, "operator": operator,
                                    "method_a": a, "method_b": b, "analysis": "exploratory",
                                    **stats, "bonferroni_ci_low": adj["ci_low"],
                                    "bonferroni_ci_high": adj["ci_high"],
                                    "excludes_zero_bonferroni": adj["excludes_zero"]})
        for row in ranking_disagreement(by_operator):
            disagreement.append({"background": background, **row})
    written["evaluator_rankings"] = _write_csv(ranking_rows, out_dir / "evaluator_rankings.csv")
    written["evaluator_disagreement"] = _write_csv(
        disagreement, out_dir / "evaluator_disagreement.csv")

    # Primary contrast 1: do the two backgrounds rank methods the same way?
    if len({r["background"] for r in ranking_rows}) > 1:
        from strandxai.xai.consistency import spearman_correlation

        for operator in sorted({r["operator"] for r in ranking_rows}):
            per_background = {}
            for background in sorted({r["background"] for r in ranking_rows}):
                per_background[background] = {
                    r["method"]: r["rank"] for r in ranking_rows
                    if r["background"] == background and r["operator"] == operator}
            names = sorted(set.intersection(*(set(v) for v in per_background.values())))
            if len(names) > 2 and len(per_background) == 2:
                a, b = sorted(per_background)
                paired_rows.append({
                    "background": "real_vs_synthetic", "operator": operator,
                    "method_a": a, "method_b": b, "analysis": "primary",
                    "mean_difference": float("nan"), "n_paired": len(names),
                    "rank_spearman": spearman_correlation(
                        np.array([per_background[a][m] for m in names]),
                        np.array([per_background[b][m] for m in names]))})
    written["paired_comparisons"] = _write_csv(
        paired_rows, out_dir / "paired_comparisons.csv")

    summary = {
        "step": 7, "config": config,
        "primary_contrasts": config.get("primary_contrasts"),
        "bonferroni_alpha": BONFERRONI_ALPHA,
        "arms": sorted(arms),
        "n_classification_rows": len(classification),
        "n_localization_rows": len(localization),
        "n_faithfulness_rows": len(faith),
        "artifacts": {n: p.get("artifacts") for n, p in arms.items()},
        "runtime_seconds": results.get("runtime_seconds"),
    }
    (out_dir / "experiment_summary.json").write_text(
        json.dumps(summary, indent=2, default=float) + "\n")
    written["experiment_summary"] = out_dir / "experiment_summary.json"

    # ------------------------------------------------------------ figures
    plt = _setup()
    if classification:
        rows = [c for c in classification if "accuracy" in c and c.get("background") in arms]
        backgrounds = sorted({r["background"] for r in rows})
        fig, ax = plt.subplots(figsize=(9, 5))
        width = 0.35
        for j, variant in enumerate(("standard", "rc_augmented")):
            xs, ys, es = [], [], []
            for i, bg in enumerate(backgrounds):
                cell = _finite(r["accuracy"] for r in rows
                               if r["background"] == bg and r.get("model") == variant)
                if cell:
                    xs.append(i + j * width - width / 2)
                    ys.append(np.mean(cell)); es.append(np.std(cell))
            ax.bar(xs, ys, width=width, yerr=es, capsize=3, label=variant)
        ax.set_xticks(range(len(backgrounds))); ax.set_xticklabels(backgrounds)
        ax.set_ylabel("test accuracy"); ax.set_ylim(0.4, 1.02); ax.legend(fontsize=8)
        ax.set_title("Same rule, same length, different background realism", fontsize=10)
        fig.tight_layout(); fig.savefig(out_dir / "classification_comparison.png", dpi=_DPI)
        plt.close(fig)
        written["classification_comparison"] = out_dir / "classification_comparison.png"

        fig, ax = plt.subplots(figsize=(9, 5))
        for j, variant in enumerate(("standard", "rc_augmented")):
            xs, ys, es = [], [], []
            for i, bg in enumerate(backgrounds):
                cell = _finite(r["rc_agreement_rate"] for r in rows
                               if r["background"] == bg and r.get("model") == variant)
                if cell:
                    xs.append(i + j * width - width / 2)
                    ys.append(np.mean(cell)); es.append(np.std(cell))
            ax.bar(xs, ys, width=width, yerr=es, capsize=3, label=variant)
        ax.axhline(0.5, color="red", linestyle="--", linewidth=1, label="chance")
        ax.set_xticks(range(len(backgrounds))); ax.set_xticklabels(backgrounds)
        ax.set_ylabel("reverse-complement prediction agreement"); ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8); ax.set_title("Strand consistency by background", fontsize=10)
        fig.tight_layout(); fig.savefig(out_dir / "rc_consistency.png", dpi=_DPI); plt.close(fig)
        written["rc_consistency_png"] = out_dir / "rc_consistency.png"

    if localization:
        methods = sorted({r["method"] for r in localization})
        backgrounds = sorted({r["background"] for r in localization})
        fig, ax = plt.subplots(figsize=(12, 5.5))
        width = 0.8 / max(len(backgrounds), 1)
        for j, bg in enumerate(backgrounds):
            xs, ys, es = [], [], []
            for i, m in enumerate(methods):
                cell = _finite(r["precision_at_k_mean"] for r in localization
                               if r["background"] == bg and r["method"] == m)
                if cell:
                    xs.append(i + j * width - 0.4 + width / 2)
                    ys.append(np.mean(cell)); es.append(np.std(cell))
            ax.bar(xs, ys, width=width, yerr=es, capsize=2, label=bg)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("precision@16"); ax.set_ylim(0, 1.0); ax.legend(fontsize=8)
        ax.set_title("Motif localization: real vs synthetic background", fontsize=10)
        fig.tight_layout(); fig.savefig(out_dir / "xai_localization.png", dpi=_DPI); plt.close(fig)
        written["xai_localization_png"] = out_dir / "xai_localization.png"

    if ranking_rows:
        backgrounds = sorted({r["background"] for r in ranking_rows})
        fig, axes = plt.subplots(1, len(backgrounds), figsize=(6.5 * len(backgrounds), 5),
                                 squeeze=False)
        for col, bg in enumerate(backgrounds):
            ax = axes[0][col]
            cell = [r for r in ranking_rows if r["background"] == bg]
            operators = sorted({r["operator"] for r in cell})
            methods = sorted({r["method"] for r in cell})
            grid = np.full((len(methods), len(operators)), np.nan)
            for r in cell:
                grid[methods.index(r["method"]), operators.index(r["operator"])] = r["rank"]
            im = ax.imshow(grid, cmap="RdYlGn_r", aspect="auto")
            ax.set_xticks(range(len(operators)))
            ax.set_xticklabels(operators, rotation=25, ha="right", fontsize=7)
            ax.set_yticks(range(len(methods))); ax.set_yticklabels(methods, fontsize=7)
            for i in range(len(methods)):
                for j2 in range(len(operators)):
                    if np.isfinite(grid[i, j2]):
                        ax.text(j2, i, f"{grid[i,j2]:.0f}", ha="center", va="center", fontsize=8)
            ax.set_title(bg, fontsize=9)
            fig.colorbar(im, ax=ax, label="rank (1 = most faithful)")
        fig.suptitle("Does the operator reorder methods on real backgrounds too?", fontsize=10)
        fig.tight_layout(); fig.savefig(out_dir / "evaluator_disagreement.png", dpi=_DPI)
        plt.close(fig)
        written["evaluator_disagreement_png"] = out_dir / "evaluator_disagreement.png"
    return written
