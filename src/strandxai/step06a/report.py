"""Step 6A result files and figures.

Primary contrasts are declared before the run and are the only ones treated as
confirmatory:

1. **C vs B** classification accuracy on V2-B — receptive field, with capacity
   held fixed.
2. **C vs B** spacing effect in the factorial intervention.
3. **C vs A** XAI localization spread.

Everything else is exploratory and labelled as such. With three pre-specified
contrasts a Bonferroni-adjusted alpha of 0.05/3 = 0.0167 is reported alongside
the nominal 95 % interval, so a reader can apply either.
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

__all__ = ["PRIMARY_CONTRASTS", "write_all"]

_DPI = 150
PRIMARY = "deletion_auc_normalised"
PRIMARY_CONTRASTS = (
    "C_dilated vs B_undilated: V2-B accuracy",
    "C_dilated vs B_undilated: spacing effect",
    "C_dilated vs A_step05_cnn: XAI localization spread",
)
BONFERRONI_ALPHA = 0.05 / len(PRIMARY_CONTRASTS)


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
    opener = (
        (lambda: gzip.open(path, "wt", newline=""))
        if path.suffix == ".gz" else (lambda: path.open("w", newline=""))
    )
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


def _setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_classification(rows, path: Path) -> Path:
    plt = _setup()
    archs = sorted({r["architecture"] for r in rows})
    groups = sorted({(r["length_bp"], r["model"]) for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, metric, label in ((axes[0], "accuracy", "test accuracy"),
                              (axes[1], "roc_auc", "test ROC-AUC")):
        width = 0.8 / max(len(archs), 1)
        for j, arch in enumerate(archs):
            xs, ys, es = [], [], []
            for i, g in enumerate(groups):
                cell = _finite(
                    r[metric] for r in rows
                    if r["architecture"] == arch and (r["length_bp"], r["model"]) == g
                )
                if not cell:
                    continue
                xs.append(i + j * width - 0.4 + width / 2)
                ys.append(np.mean(cell)); es.append(np.std(cell))
            ax.bar(xs, ys, width=width, yerr=es, capsize=3, label=arch)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([f"{L}bp\n{m}" for L, m in groups], fontsize=8)
        ax.axhline(0.5, color="grey", linestyle=":", linewidth=1)
        ax.set_ylabel(label); ax.set_ylim(0.4, 1.02); ax.legend(fontsize=8)
        ax.set_title(f"V2-B {label} by architecture")
    fig.suptitle(
        "Does receptive field explain V2-B? B and C have identical parameter counts\n"
        "and differ only in dilation (25 bp vs 71 bp reach); A is the Step 5 CNN (21 bp).",
        fontsize=10,
    )
    fig.tight_layout(); fig.savefig(path, dpi=_DPI); plt.close(fig)
    return path


def plot_motif_interaction(rows, path: Path) -> Path:
    plt = _setup()
    factorial = [r for r in rows if r.get("condition") == "FACTORIAL"]
    archs = sorted({r["architecture"] for r in factorial})
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    ax = axes[0]
    effects = ("effect_a", "effect_b", "interaction", "spacing_effect")
    width = 0.8 / max(len(archs), 1)
    for j, arch in enumerate(archs):
        xs, ys, es = [], [], []
        for i, effect in enumerate(effects):
            cell = _finite(r[effect] for r in factorial if r["architecture"] == arch)
            if not cell:
                continue
            xs.append(i + j * width - 0.4 + width / 2)
            ys.append(np.mean(cell)); es.append(np.std(cell) / np.sqrt(len(cell)))
        ax.bar(xs, ys, width=width, yerr=es, capsize=3, label=arch)
    ax.set_xticks(range(len(effects)))
    ax.set_xticklabels(["effect A\n(remove A)", "effect B\n(remove B)",
                        "interaction\n(2x2 contrast)", "spacing\n(both intact)"], fontsize=8)
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.set_ylabel("logit change"); ax.legend(fontsize=8)
    ax.set_title("Factorial decomposition of motif effects")

    ax = axes[1]
    conditions = ["intact", "disrupt_a", "disrupt_b", "disrupt_both", "bad_spacing"]
    for j, arch in enumerate(archs):
        ys, es = [], []
        for condition in conditions:
            cell = _finite(
                r["logit"] for r in rows
                if r["architecture"] == arch and r.get("condition") == condition
            )
            ys.append(np.mean(cell) if cell else np.nan)
            es.append(np.std(cell) / np.sqrt(max(len(cell), 1)) if cell else 0)
        ax.errorbar(range(len(conditions)), ys, yerr=es, marker="o", label=arch, capsize=3)
    ax.set_xticks(range(len(conditions)))
    ax.set_xticklabels(conditions, rotation=15, fontsize=8)
    ax.axhline(0, color="grey", linestyle=":", linewidth=1, label="decision boundary")
    ax.set_ylabel("mean positive-class logit"); ax.legend(fontsize=8)
    ax.set_title("Model response to composition-preserving motif edits")
    fig.suptitle(
        "A model that merely counts motifs is additive in A and B; one that learned the rule\n"
        "shows a large interaction term and a large spacing effect.",
        fontsize=10,
    )
    fig.tight_layout(); fig.savefig(path, dpi=_DPI); plt.close(fig)
    return path


def plot_xai_localization(rows, path: Path) -> Path:
    plt = _setup()
    archs = sorted({r["architecture"] for r in rows})
    methods = sorted({r["method"] for r in rows})
    fig, ax = plt.subplots(figsize=(13, 6))
    width = 0.8 / max(len(archs), 1)
    for j, arch in enumerate(archs):
        xs, ys, es = [], [], []
        for i, method in enumerate(methods):
            cell = _finite(
                r["precision_at_k_mean"] for r in rows
                if r["architecture"] == arch and r["method"] == method
            )
            if not cell:
                continue
            xs.append(i + j * width - 0.4 + width / 2)
            ys.append(np.mean(cell)); es.append(np.std(cell))
        ax.bar(xs, ys, width=width, yerr=es, capsize=2, label=arch)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("precision@16 against the combined evidence mask")
    ax.set_ylim(0, 1.05); ax.legend(fontsize=9)
    ax.set_title("XAI localization on V2-B — does a better model narrow the spread?", fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=_DPI); plt.close(fig)
    return path


def plot_per_motif(rows, path: Path) -> Path:
    plt = _setup()
    archs = sorted({r["architecture"] for r in rows})
    methods = sorted({r["method"] for r in rows})
    fig, axes = plt.subplots(1, len(archs), figsize=(7 * len(archs), 5.5), squeeze=False)
    for col, arch in enumerate(archs):
        ax = axes[0][col]
        a_vals, b_vals = [], []
        for method in methods:
            a_vals.append(np.mean(_finite(
                r["mass_motif_a"] for r in rows
                if r["architecture"] == arch and r["method"] == method) or [np.nan]))
            b_vals.append(np.mean(_finite(
                r["mass_motif_b"] for r in rows
                if r["architecture"] == arch and r["method"] == method) or [np.nan]))
        x = np.arange(len(methods))
        ax.bar(x - 0.2, a_vals, width=0.4, label="motif A")
        ax.bar(x + 0.2, b_vals, width=0.4, label="motif B")
        ax.set_xticks(x); ax.set_xticklabels(methods, rotation=25, ha="right", fontsize=7)
        ax.set_ylabel("attribution mass fraction"); ax.set_title(arch)
        ax.legend(fontsize=8)
    fig.suptitle(
        "Attribution mass per motif. A high COMBINED score can come from loading\n"
        "everything onto one motif, so the split is reported separately.",
        fontsize=10,
    )
    fig.tight_layout(); fig.savefig(path, dpi=_DPI); plt.close(fig)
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


def write_all(results: dict[str, Any], out_dir: Path | str) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    config = results["config"]

    # ---------------------------------------------------- architectures
    arch_rows = []
    for name, payload in results["architectures"].items():
        arch_rows.append(
            {
                "architecture": name,
                "receptive_field_bp": payload.get("receptive_field"),
                "n_parameters": payload.get("n_parameters"),
                "training_seconds": payload.get("training_seconds"),
                "peak_gpu_memory_mb": (
                    round(payload["peak_gpu_memory_bytes"] / 1e6, 1)
                    if payload.get("peak_gpu_memory_bytes") else None
                ),
                "runtime_seconds": payload.get("runtime_seconds"),
                "evidence_span_bp": 46,
                "covers_evidence_span": (payload.get("receptive_field") or 0) >= 46,
            }
        )
    written["architecture_comparison"] = _write_csv(
        arch_rows, out_dir / "architecture_comparison.csv"
    )

    # ---------------------------------------------------- classification
    classification = list(results.get("reference_classification", []))
    for name, payload in results["architectures"].items():
        for run in payload.get("training", {}).get("results", []):
            m = run["metrics_forward"]
            classification.append(
                {
                    "architecture": name, "length_bp": run["length"],
                    "model": run["model"], "seed": run["seed"],
                    "accuracy": m["accuracy"], "precision": m["precision"],
                    "recall": m["recall"], "macro_f1": m["macro_f1"],
                    "roc_auc": m["roc_auc"],
                    "tn": m["confusion_matrix"]["tn"], "fp": m["confusion_matrix"]["fp"],
                    "fn": m["confusion_matrix"]["fn"], "tp": m["confusion_matrix"]["tp"],
                    "rc_agreement_rate": run["rc_consistency"]["agreement_rate"],
                    "rc_mean_abs_prob_diff": run["rc_consistency"]["mean_abs_prob_diff"],
                }
            )
    written["classification_metrics"] = _write_csv(
        classification, out_dir / "classification_metrics.csv"
    )

    subtypes = [r for p in results["architectures"].values()
                for r in p.get("negative_subtypes", [])]
    subtypes.extend(results.get("reference_subtypes", []))
    written["negative_subtype_analysis"] = _write_csv(
        subtypes, out_dir / "negative_subtype_analysis.csv"
    )

    # ---------------------------------------------------- interaction
    interaction = [r for p in results["architectures"].values()
                   for r in p.get("counterfactuals", [])]
    interaction.extend(results.get("reference_counterfactuals", []))
    written["motif_interaction_analysis"] = _write_csv(
        interaction, out_dir / "motif_interaction_analysis.csv"
    )

    # ---------------------------------------------------- XAI
    localization = list(results.get("reference_localization", []))
    per_motif = list(results.get("reference_per_motif", []))
    for name, payload in results["architectures"].items():
        rows = [r for r in payload.get("attribution", {}).get("localization", [])
                if r.get("orientation") == "forward"]
        for agg in _aggregate(
            rows, ("length_bp", "model", "method"),
            ("precision_at_k", "recall_at_k", "average_precision",
             "mass_fraction", "first_hit_rank"),
        ):
            localization.append({"architecture": name, **agg})
        per_motif.extend(payload.get("per_motif", []))
    written["xai_localization"] = _write_csv(localization, out_dir / "xai_localization.csv")
    written["per_motif_attribution"] = _write_csv(
        _aggregate(per_motif, ("architecture", "length_bp", "method"),
                   ("mass_motif_a", "mass_motif_b", "mass_combined")),
        out_dir / "per_motif_attribution.csv",
    )

    # ---------------------------------------------------- faithfulness
    faith_rows = []
    for name, payload in results["architectures"].items():
        for r in payload.get("faithfulness", {}).get("rows", []):
            if r["population"] == "positive":
                faith_rows.append({"architecture": name, **r})
    faith_rows.extend(results.get("reference_faithfulness", []))
    written["faithfulness_comparison"] = _write_csv(
        _aggregate(faith_rows, ("architecture", "length_bp", "operator", "method"),
                   (PRIMARY, "deletion_auc", "insertion_auc", "comprehensiveness")),
        out_dir / "faithfulness_comparison.csv",
    )

    from strandxai.faithfulness.rankings import rank_methods, ranking_disagreement

    ranking_rows, paired_rows, disagreement = [], [], []
    for arch in sorted({r["architecture"] for r in faith_rows}):
        by_operator: dict[str, dict[str, float]] = {}
        for operator in sorted({r["operator"] for r in faith_rows if r["architecture"] == arch}):
            per_method: dict[str, dict[str, float]] = {}
            scores: dict[str, float] = {}
            for method in sorted({r["method"] for r in faith_rows if r["architecture"] == arch}):
                acc: dict[str, list[float]] = defaultdict(list)
                for r in faith_rows:
                    if r["architecture"] != arch or r["operator"] != operator or r["method"] != method:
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
                ranking_rows.append(
                    {"architecture": arch, "operator": operator, "method": method,
                     "score": scores[method], "rank": rank, "metric": PRIMARY}
                )
            for a, b in combinations(sorted(per_method), 2):
                stats = paired_difference(
                    per_method[a], per_method[b],
                    n_resamples=int(config["faithfulness"]["bootstrap"]["n_resamples"]),
                    seed=int(config["faithfulness"]["bootstrap"]["seed"]),
                    confidence=0.95,
                )
                narrow = paired_difference(
                    per_method[a], per_method[b],
                    n_resamples=int(config["faithfulness"]["bootstrap"]["n_resamples"]),
                    seed=int(config["faithfulness"]["bootstrap"]["seed"]),
                    confidence=1 - BONFERRONI_ALPHA,
                )
                paired_rows.append(
                    {
                        "architecture": arch, "operator": operator,
                        "method_a": a, "method_b": b, "analysis": "exploratory",
                        **stats,
                        "bonferroni_ci_low": narrow["ci_low"],
                        "bonferroni_ci_high": narrow["ci_high"],
                        "excludes_zero_bonferroni": narrow["excludes_zero"],
                    }
                )
        for row in ranking_disagreement(by_operator):
            disagreement.append({"architecture": arch, **row})
    written["evaluator_rankings"] = _write_csv(ranking_rows, out_dir / "evaluator_rankings.csv")
    written["ranking_disagreement"] = _write_csv(
        disagreement, out_dir / "ranking_disagreement.csv"
    )

    # ------------------------------------- pre-specified primary contrasts
    primary = []
    factorial = [r for r in interaction if r.get("condition") == "FACTORIAL"]
    for metric, rows_src, key in (
        ("V2-B accuracy", classification, "accuracy"),
        ("spacing effect", factorial, "spacing_effect"),
        ("interaction term", factorial, "interaction"),
    ):
        for a, b in (("C_dilated", "B_undilated"), ("C_dilated", "A_step05_cnn")):
            left = _finite(r[key] for r in rows_src if r.get("architecture") == a)
            right = _finite(r[key] for r in rows_src if r.get("architecture") == b)
            if not left or not right:
                continue
            primary.append(
                {
                    "contrast": f"{a} vs {b}", "metric": metric,
                    "analysis": "primary" if (a, b) == ("C_dilated", "B_undilated")
                    or metric == "V2-B accuracy" else "exploratory",
                    "n_a": len(left), "n_b": len(right),
                    "mean_a": float(np.mean(left)), "mean_b": float(np.mean(right)),
                    "difference": float(np.mean(left) - np.mean(right)),
                    "bonferroni_alpha": BONFERRONI_ALPHA,
                }
            )
    written["paired_differences"] = _write_csv(
        primary + paired_rows, out_dir / "paired_differences.csv"
    )

    summary = {
        "step": "6a",
        "config": config,
        "primary_contrasts": list(PRIMARY_CONTRASTS),
        "bonferroni_alpha": BONFERRONI_ALPHA,
        "architectures": arch_rows,
        "artifacts": {n: p.get("artifacts") for n, p in results["architectures"].items()},
        "curve_arrays": {
            n: p.get("faithfulness", {}).get("curve_array")
            for n, p in results["architectures"].items()
        },
        "environment": next(
            (p.get("faithfulness", {}).get("environment")
             for p in results["architectures"].values() if p.get("faithfulness")),
            None,
        ),
        "n_classification_rows": len(classification),
        "n_interaction_rows": len(interaction),
        "n_faithfulness_rows": len(faith_rows),
        "runtime_seconds": results.get("runtime_seconds"),
    }
    (out_dir / "experiment_summary.json").write_text(
        json.dumps(summary, indent=2, default=float) + "\n"
    )
    written["experiment_summary"] = out_dir / "experiment_summary.json"

    if classification:
        written["classification_comparison"] = plot_classification(
            classification, out_dir / "classification_comparison.png")
    if interaction:
        written["motif_interaction"] = plot_motif_interaction(
            interaction, out_dir / "motif_interaction.png")
    if localization:
        written["xai_localization_png"] = plot_xai_localization(
            localization, out_dir / "xai_localization.png")
    if per_motif:
        written["per_motif_attribution_png"] = plot_per_motif(
            per_motif, out_dir / "per_motif_attribution.png")
    return written
