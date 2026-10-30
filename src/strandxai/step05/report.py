"""Step 5 result files and figures, plus the statistics Step 4 got wrong.

**The statistical correction.** Step 4 judged whether two methods differed by
whether their individual confidence intervals overlapped. That test is both
wrong and conservative: the methods are scored on the *same* sequences, so
their scores are strongly correlated and the variance of the difference is far
smaller than the variances of the two means suggest. Step 5 bootstraps the
**paired per-sequence difference**, resampling sequences, which keeps that
correlation. A difference is called distinguishable when the CI of the
difference excludes zero — never by eyeballing two separate intervals.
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

__all__ = ["paired_difference", "write_all"]

_DPI = 150
PRIMARY = "deletion_auc_normalised"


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
        if path.suffix == ".gz"
        else (lambda: path.open("w", newline=""))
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


def paired_difference(
    a_by_sequence: dict[str, float],
    b_by_sequence: dict[str, float],
    *,
    n_resamples: int = 4000,
    seed: int = 7,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Bootstrap the paired difference ``a - b`` over shared sequences.

    Sequences, not observations, are resampled, and only sequences scored by
    both methods are used — so the comparison is genuinely paired and a method
    evaluated on fewer sequences cannot shift the contrast.
    """
    shared = sorted(set(a_by_sequence) & set(b_by_sequence))
    diffs = np.array(
        [a_by_sequence[s] - b_by_sequence[s] for s in shared], dtype=np.float64
    )
    diffs = diffs[np.isfinite(diffs)]
    if diffs.size < 2:
        return {
            "n_paired": int(diffs.size), "mean_difference": float("nan"),
            "ci_low": float("nan"), "ci_high": float("nan"),
            "excludes_zero": False, "cohens_dz": float("nan"),
        }
    rng = np.random.default_rng(seed)
    means = diffs[rng.integers(0, diffs.size, size=(n_resamples, diffs.size))].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    low = float(np.quantile(means, alpha))
    high = float(np.quantile(means, 1.0 - alpha))
    sd = float(np.std(diffs, ddof=1))
    return {
        "n_paired": int(diffs.size),
        "mean_difference": float(diffs.mean()),
        "sd_difference": sd,
        "ci_low": low,
        "ci_high": high,
        "excludes_zero": bool(low > 0 or high < 0),
        # Cohen's d_z: the paired effect size, mean difference over its own sd.
        "cohens_dz": float(diffs.mean() / sd) if sd > 0 else float("nan"),
    }


def _by_sequence(rows, predicate, value_key=PRIMARY) -> dict[str, float]:
    """Mean score per sequence, averaged over seeds/configs for that method."""
    acc: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if not predicate(row):
            continue
        value = row.get(value_key)
        try:
            f = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(f):
            acc[row["record_id"]].append(f)
    return {k: float(np.mean(v)) for k, v in acc.items()}


def _aggregate(rows, group_keys, value_keys):
    per_seed: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    seqs: dict[tuple, set] = defaultdict(set)
    for row in rows:
        key = tuple(row[k] for k in group_keys) + (row.get("seed"),)
        if "record_id" in row:
            seqs[key].add(row["record_id"])
        for vk in value_keys:
            try:
                f = float(row.get(vk))
            except (TypeError, ValueError):
                continue
            if np.isfinite(f):
                per_seed[key][vk].append(f)
    seed_means = {
        k: {vk: float(np.mean(v)) for vk, v in vals.items() if v}
        for k, vals in per_seed.items()
    }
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


def plot_classification_comparison(rows, path: Path) -> Path:
    plt = _setup()
    benches = sorted({r["benchmark"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, metric, label in (
        (axes[0], "accuracy", "test accuracy"),
        (axes[1], "roc_auc", "test ROC-AUC"),
    ):
        width = 0.8 / max(len(benches), 1)
        groups = sorted({(r["length_bp"], r["model"]) for r in rows})
        for j, bench in enumerate(benches):
            xs, ys, es = [], [], []
            for i, g in enumerate(groups):
                cell = _finite(
                    r[metric] for r in rows
                    if r["benchmark"] == bench and (r["length_bp"], r["model"]) == g
                )
                if not cell:
                    continue
                xs.append(i + j * width - 0.4 + width / 2)
                ys.append(np.mean(cell))
                es.append(np.std(cell))
            ax.bar(xs, ys, width=width, yerr=es, capsize=3, label=bench)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([f"{L}bp\n{m}" for L, m in groups], fontsize=8)
        ax.set_ylabel(label)
        ax.set_ylim(0.4, 1.02)
        ax.axhline(0.5, color="grey", linestyle=":", linewidth=1, label="chance")
        ax.legend(fontsize=8)
        ax.set_title(f"{label} by benchmark")
    fig.suptitle(
        "Benchmark difficulty: v1 vs the two v2 conditions\nBars: mean over 3 seeds; error bars: sd.",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=_DPI)
    plt.close(fig)
    return path


def plot_localization_comparison(rows, path: Path) -> Path:
    plt = _setup()
    benches = sorted({r["benchmark"] for r in rows})
    methods = sorted({r["method"] for r in rows})
    fig, ax = plt.subplots(figsize=(13, 6))
    width = 0.8 / max(len(benches), 1)
    palette = plt.get_cmap("tab10")
    for j, bench in enumerate(benches):
        xs, ys, es = [], [], []
        for i, method in enumerate(methods):
            cell = _finite(
                r["precision_at_k_mean"] for r in rows
                if r["benchmark"] == bench and r["method"] == method
            )
            if not cell:
                continue
            xs.append(i + j * width - 0.4 + width / 2)
            ys.append(np.mean(cell))
            es.append(np.std(cell))
        ax.bar(xs, ys, width=width, yerr=es, capsize=2, label=bench, color=palette(j))
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("precision@k against known evidence")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9)
    ax.set_title(
        "XAI motif localization by benchmark — does the harder data spread the methods out?",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=_DPI)
    plt.close(fig)
    return path


def plot_evaluator_discrimination(control_rows, path: Path) -> Path:
    """The Part F headline: measured faithfulness against known quality."""
    plt = _setup()
    benches = sorted({r["benchmark"] for r in control_rows})
    fig, axes = plt.subplots(1, len(benches), figsize=(7 * len(benches), 5.5), squeeze=False)
    for col, bench in enumerate(benches):
        ax = axes[0][col]
        for operator in sorted({r["operator"] for r in control_rows}):
            cell = [
                r for r in control_rows
                if r["benchmark"] == bench and r["operator"] == operator
            ]
            cell.sort(key=lambda r: r["expected_precision_at_k"])
            xs = [r["expected_precision_at_k"] for r in cell]
            ys = [r[f"{PRIMARY}_mean"] for r in cell]
            ax.plot(xs, ys, marker="o", linewidth=1.3, label=operator)
        ax.set_xlabel("known localization quality (expected precision@k)")
        ax.set_ylabel(f"measured {PRIMARY}\n(lower = more faithful)")
        ax.set_title(f"{bench}")
        ax.legend(fontsize=8)
    fig.suptitle(
        "Can perturbation-based evaluators recognise explanation quality they are told in advance?\n"
        "A working evaluator should fall monotonically from right to left.",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=_DPI)
    plt.close(fig)
    return path


def plot_ranking_comparison(ranking_rows, path: Path) -> Path:
    plt = _setup()
    benches = sorted({r["benchmark"] for r in ranking_rows})
    fig, axes = plt.subplots(1, len(benches), figsize=(7 * len(benches), 6), squeeze=False)
    for col, bench in enumerate(benches):
        ax = axes[0][col]
        cell = [r for r in ranking_rows if r["benchmark"] == bench]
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
                    ax.text(j, i, f"{grid[i, j]:.0f}", ha="center", va="center", fontsize=7)
        ax.set_title(f"{bench} — rank by {PRIMARY}")
        fig.colorbar(im, ax=ax, label="rank (1 = most faithful)")
    fig.suptitle(
        "Does the operator still reorder methods when explanations are genuinely distinguishable?",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=_DPI)
    plt.close(fig)
    return path


def write_all(results: dict[str, Any], out_dir: Path | str) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    config = results["config"]
    bootstrap = config["faithfulness"]["bootstrap"]

    # ------------------------------------------------ classification
    classification: list[dict[str, Any]] = []
    for bench, payload in results["benchmarks"].items():
        for run in payload.get("training", {}).get("results", []):
            metrics = run["metrics_forward"]
            classification.append(
                {
                    "benchmark": bench,
                    "length_bp": run["length"],
                    "model": run["model"],
                    "seed": run["seed"],
                    "accuracy": metrics["accuracy"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "macro_f1": metrics["macro_f1"],
                    "roc_auc": metrics["roc_auc"],
                    "tn": metrics["confusion_matrix"]["tn"],
                    "fp": metrics["confusion_matrix"]["fp"],
                    "fn": metrics["confusion_matrix"]["fn"],
                    "tp": metrics["confusion_matrix"]["tp"],
                    "rc_agreement_rate": run["rc_consistency"]["agreement_rate"],
                    "rc_mean_abs_prob_diff": run["rc_consistency"]["mean_abs_prob_diff"],
                    "rc_max_abs_prob_diff": run["rc_consistency"]["max_abs_prob_diff"],
                }
            )
    for row in results.get("v1_classification", []):
        classification.append(row)
    written["classification_metrics"] = _write_csv(
        classification, out_dir / "classification_metrics.csv"
    )

    # ------------------------------------------------ XAI localization
    localization: list[dict[str, Any]] = []
    for bench, payload in results["benchmarks"].items():
        rows = [
            r for r in payload.get("attribution", {}).get("localization", [])
            if r.get("orientation") == "forward"
        ]
        for agg in _aggregate(
            rows, ("length_bp", "model", "method"),
            ("precision_at_k", "recall_at_k", "average_precision",
             "mass_fraction", "first_hit_rank"),
        ):
            localization.append({"benchmark": bench, **agg})
    localization.extend(results.get("v1_localization", []))
    written["xai_localization"] = _write_csv(
        localization, out_dir / "xai_localization.csv"
    )

    # ------------------------------------------- quality control ladder
    control_rows: list[dict[str, Any]] = []
    ranking_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    faithfulness_all: list[dict[str, Any]] = []

    for bench, payload in results["benchmarks"].items():
        rows = payload.get("faithfulness", {}).get("rows", [])
        positives = [r for r in rows if r["population"] == "positive"]
        for r in positives:
            faithfulness_all.append({"benchmark": bench, **r})
        ladder = {r["control"]: r for r in payload.get("quality_ladder", [])}

        for operator in sorted({r["operator"] for r in positives}):
            scores: dict[str, float] = {}
            per_method_sequence: dict[str, dict[str, float]] = {}
            for method in sorted({r["method"] for r in positives}):
                by_seq = _by_sequence(
                    positives,
                    lambda r, m=method, o=operator: r["method"] == m and r["operator"] == o,
                )
                if not by_seq:
                    continue
                per_method_sequence[method] = by_seq
                scores[method] = float(np.mean(list(by_seq.values())))
                if method in ladder:
                    control_rows.append(
                        {
                            "benchmark": bench,
                            "operator": operator,
                            "control": method,
                            "mechanism": ladder[method]["mechanism"],
                            "expected_precision_at_k": ladder[method][
                                "expected_precision_at_k"
                            ],
                            "expectation_is_exact": ladder[method]["expectation_is_exact"],
                            f"{PRIMARY}_mean": scores[method],
                            "n_sequences": len(by_seq),
                        }
                    )
            from strandxai.faithfulness.rankings import rank_methods

            ranks = rank_methods(scores, higher_is_better=False)
            for method, rank in ranks.items():
                ranking_rows.append(
                    {
                        "benchmark": bench, "operator": operator, "method": method,
                        "score": scores[method], "rank": rank, "metric": PRIMARY,
                        "is_quality_control": method in ladder,
                    }
                )
            # --- paired differences between every method pair ---------------
            for first, second in combinations(sorted(per_method_sequence), 2):
                stats = paired_difference(
                    per_method_sequence[first], per_method_sequence[second],
                    n_resamples=int(bootstrap["n_resamples"]),
                    seed=int(bootstrap["seed"]),
                    confidence=float(bootstrap["confidence"]),
                )
                paired_rows.append(
                    {
                        "benchmark": bench, "operator": operator,
                        "method_a": first, "method_b": second,
                        "is_quality_control_pair": first in ladder and second in ladder,
                        **stats,
                    }
                )
    written["explanation_quality_controls"] = _write_csv(
        control_rows, out_dir / "explanation_quality_controls.csv"
    )
    written["evaluator_rankings"] = _write_csv(
        ranking_rows, out_dir / "evaluator_rankings.csv"
    )
    written["paired_method_differences"] = _write_csv(
        paired_rows, out_dir / "paired_method_differences.csv"
    )
    # The per-sequence table is ~18 MB gzipped (126k rows x 24 attribution
    # maps), so it goes to $WORK with a checksum and the repository keeps the
    # aggregate. See experiment_summary.json -> per_sequence_table.
    import hashlib
    import os

    work = os.environ.get("WORK")
    big_dir = (
        Path(work) / "strandxai" / "outputs" / "step_05" if work else out_dir
    )
    big_dir.mkdir(parents=True, exist_ok=True)
    big_path = _write_csv(
        faithfulness_all, big_dir / "faithfulness_per_sequence.csv.gz"
    )
    results["_per_sequence_table"] = {
        "path": str(big_path),
        "bytes": big_path.stat().st_size,
        "sha256": hashlib.sha256(big_path.read_bytes()).hexdigest(),
        "n_rows": len(faithfulness_all),
    }
    written["faithfulness_per_sequence"] = big_path
    written["faithfulness_metrics"] = _write_csv(
        _aggregate(
            faithfulness_all,
            ("benchmark", "length_bp", "model", "operator", "method"),
            (PRIMARY, "deletion_auc", "insertion_auc", "comprehensiveness",
             "sufficiency", "mean_drop_first_8"),
        ),
        out_dir / "faithfulness_metrics.csv",
    )

    # ------------------------------------------------ ranking disagreement
    from strandxai.faithfulness.rankings import ranking_disagreement

    disagreement: list[dict[str, Any]] = []
    for bench in results["benchmarks"]:
        by_operator: dict[str, dict[str, float]] = defaultdict(dict)
        for r in ranking_rows:
            if r["benchmark"] == bench:
                by_operator[r["operator"]][r["method"]] = r["rank"]
        for row in ranking_disagreement(dict(by_operator)):
            disagreement.append({"benchmark": bench, **row})
    written["ranking_disagreement"] = _write_csv(
        disagreement, out_dir / "ranking_disagreement.csv"
    )

    # ------------------------------------------------ dataset statistics
    (out_dir / "dataset_statistics.json").write_text(
        json.dumps(results["dataset_statistics"], indent=2, default=float) + "\n"
    )
    written["dataset_statistics"] = out_dir / "dataset_statistics.json"

    summary = {
        "step": 5,
        "config": config,
        "benchmarks": sorted(results["benchmarks"]),
        "environment": next(
            (
                p.get("faithfulness", {}).get("environment")
                for p in results["benchmarks"].values()
                if p.get("faithfulness")
            ),
            None,
        ),
        "artifacts": {b: p["artifacts"] for b, p in results["benchmarks"].items()},
        "curve_arrays": {
            b: p.get("faithfulness", {}).get("curve_array")
            for b, p in results["benchmarks"].items()
        },
        "n_classification_rows": len(classification),
        "n_localization_rows": len(localization),
        "n_faithfulness_rows": len(faithfulness_all),
        "n_paired_comparisons": len(paired_rows),
        "per_sequence_table": results.get("_per_sequence_table"),
        "runtime_seconds": results.get("runtime_seconds"),
    }
    (out_dir / "experiment_summary.json").write_text(
        json.dumps(summary, indent=2, default=float) + "\n"
    )
    written["experiment_summary"] = out_dir / "experiment_summary.json"

    if classification:
        written["classification_comparison"] = plot_classification_comparison(
            classification, out_dir / "classification_comparison.png"
        )
    if localization:
        written["motif_localization_comparison"] = plot_localization_comparison(
            localization, out_dir / "motif_localization_comparison.png"
        )
    if control_rows:
        written["evaluator_discrimination"] = plot_evaluator_discrimination(
            control_rows, out_dir / "evaluator_discrimination.png"
        )
    if ranking_rows:
        written["evaluator_ranking_comparison"] = plot_ranking_comparison(
            ranking_rows, out_dir / "evaluator_ranking_comparison.png"
        )
    return written
