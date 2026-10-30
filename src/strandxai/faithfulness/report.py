"""Step 4 result files and figures.

Aggregation follows Step 3's policy: summarise within a seed first, then take
mean and sd **across seeds**, so sequence-level and training-seed variability
are never mixed. Sequences appear under several methods and several operators,
so those rows are repeated measurements of the same sequence, not independent
samples; every comparison here is therefore **paired on `record_id`** and the
bootstrap resamples *sequences*, not rows.
"""

from __future__ import annotations

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from strandxai.faithfulness.experiment import LOWER_IS_BETTER
from strandxai.faithfulness.rankings import rank_methods, ranking_disagreement

__all__ = ["paired_bootstrap_ci", "write_all"]

_DPI = 150
#: The headline faithfulness score. Normalised so operators with different
#: endpoints are comparable; see curves.py.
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
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with opener() as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def paired_bootstrap_ci(
    by_sequence: dict[str, float],
    *,
    n_resamples: int,
    seed: int,
    confidence: float,
) -> tuple[float, float]:
    """Percentile CI for a mean, resampling **sequences** not observations."""
    values = np.array(_finite(by_sequence.values()), dtype=np.float64)
    if values.size < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, values.size, size=(n_resamples, values.size))].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    return (
        float(np.quantile(means, alpha)),
        float(np.quantile(means, 1.0 - alpha)),
    )


def _aggregate(rows, group_keys, value_keys):
    per_seed: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    counts: dict[tuple, set] = defaultdict(set)
    for row in rows:
        key = tuple(row[k] for k in group_keys) + (row["seed"],)
        counts[key].add(row["record_id"])
        for value_key in value_keys:
            value = row.get(value_key)
            if value is not None:
                try:
                    f = float(value)
                except (TypeError, ValueError):
                    continue
                if np.isfinite(f):
                    per_seed[key][value_key].append(f)
    seed_means = {
        key: {vk: float(np.mean(v)) for vk, v in values.items() if v}
        for key, values in per_seed.items()
    }
    grouped: dict[tuple, list[tuple]] = defaultdict(list)
    for key in seed_means:
        grouped[key[:-1]].append(key)
    out = []
    for group, keys in sorted(grouped.items(), key=lambda kv: tuple(map(str, kv[0]))):
        row = dict(zip(group_keys, group))
        row["n_seeds"] = len(keys)
        row["n_sequences"] = int(np.mean([len(counts[k]) for k in keys]))
        for value_key in value_keys:
            vals = [seed_means[k][value_key] for k in keys if value_key in seed_means[k]]
            row[f"{value_key}_mean"] = float(np.mean(vals)) if vals else float("nan")
            row[f"{value_key}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan")
        out.append(row)
    return out


# ------------------------------------------------------------------ figures


def _setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_deletion_insertion(experiment, path: Path) -> Path:
    plt = _setup()
    curves = np.load(experiment["curve_array"]["path"])
    operators = list(experiment["config"]["curve_operators"])
    schedules = experiment["schedule_by_length"]

    fig, axes = plt.subplots(2, len(operators), figsize=(5 * len(operators), 9), squeeze=False)
    key_prefix = "L150_standard_seed0__positive"
    schedule = np.array(schedules["150"], dtype=float) / 150.0
    for col, operator in enumerate(operators):
        for row_i, kind in enumerate(("deletion", "insertion")):
            ax = axes[row_i][col]
            for name in sorted(
                {k.split("__")[3] for k in curves.files if k.startswith(key_prefix)}
            ):
                key = f"{key_prefix}__{operator}__{name}__{kind}"
                if key not in curves.files:
                    continue
                mean = curves[key].mean(axis=0)
                style = "--" if name in experiment["config"]["controls"] else "-"
                ax.plot(schedule, mean, style, linewidth=1.3, label=name)
            ax.set_xlabel("fraction of sequence perturbed" if kind == "deletion"
                          else "fraction of sequence restored")
            ax.set_ylabel("mean positive-class logit")
            ax.set_title(f"{kind} — {operator}")
            if col == 0 and row_i == 0:
                ax.legend(fontsize=6, loc="best")
    fig.suptitle(
        "Deletion and insertion curves, 150 bp standard CNN seed 0, 60 positives\n"
        "Dashed = controls. Deletion: lower/earlier collapse is more faithful. "
        "Insertion: faster recovery is more faithful.",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=_DPI)
    plt.close(fig)
    return path


def plot_ranking_heatmap(ranking_rows, path: Path) -> Path:
    plt = _setup()
    operators = sorted({r["operator"] for r in ranking_rows})
    methods = sorted({r["method"] for r in ranking_rows})
    grid = np.full((len(methods), len(operators)), np.nan)
    for r in ranking_rows:
        grid[methods.index(r["method"]), operators.index(r["operator"])] = r["rank"]

    fig, ax = plt.subplots(figsize=(1.9 * len(operators) + 4, 0.55 * len(methods) + 3))
    im = ax.imshow(grid, cmap="RdYlGn_r", aspect="auto")
    ax.set_xticks(range(len(operators)))
    ax.set_xticklabels(operators, rotation=20, ha="right", fontsize=8)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods, fontsize=8)
    for i in range(len(methods)):
        for j in range(len(operators)):
            if np.isfinite(grid[i, j]):
                ax.text(j, i, f"{grid[i, j]:.1f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="rank (1 = most faithful)")
    ax.set_title(
        "Experiment C: XAI method ranking under each perturbation operator\n"
        f"Score: {PRIMARY}. Only the operator differs between columns.",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=_DPI)
    plt.close(fig)
    return path


def plot_baseline_sensitivity(summary_rows, path: Path) -> Path:
    plt = _setup()
    operators = sorted({r["operator"] for r in summary_rows})
    methods = sorted({r["method"] for r in summary_rows})
    fig, ax = plt.subplots(figsize=(12, 6))
    width = 0.8 / max(len(operators), 1)
    palette = plt.get_cmap("tab10")
    for j, operator in enumerate(operators):
        xs, ys, es = [], [], []
        for i, method in enumerate(methods):
            cell = [
                r for r in summary_rows
                if r["operator"] == operator and r["method"] == method
            ]
            if not cell:
                continue
            means = _finite(r[f"{PRIMARY}_mean"] for r in cell)
            sds = _finite(r[f"{PRIMARY}_sd"] for r in cell)
            if not means:
                continue
            xs.append(i + j * width - 0.4 + width / 2)
            ys.append(float(np.mean(means)))
            # sd is undefined with a single seed; draw no error bar rather than NaN.
            es.append(float(np.mean(sds)) if sds else 0.0)
        ax.bar(xs, ys, width=width, yerr=es, capsize=2, label=operator, color=palette(j))
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel(f"{PRIMARY} (lower = more faithful)")
    ax.set_title(
        "Baseline sensitivity: the same explanations scored by four perturbation operators\n"
        "Error bars: sd across the three training seeds.",
        fontsize=10,
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=_DPI)
    plt.close(fig)
    return path


def plot_strand_faithfulness(rows, path: Path) -> Path:
    plt = _setup()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    ax = axes[0]
    palette = plt.get_cmap("tab10")
    for i, operator in enumerate(sorted({r["operator"] for r in rows})):
        cell = [r for r in rows if r["operator"] == operator and not r["is_control"]]
        xs = _finite(r["deletion_auc"] for r in cell)
        ys = _finite(r["rc_deletion_auc"] for r in cell)
        n = min(len(xs), len(ys))
        ax.scatter(xs[:n], ys[:n], s=5, alpha=0.3, label=operator, color=palette(i))
    lim = ax.get_xlim()
    ax.plot(lim, lim, "k--", linewidth=1, label="identical across strands")
    ax.set_xlabel("deletion AUC, forward strand")
    ax.set_ylabel("deletion AUC, reverse complement")
    ax.set_title("Experiment D: paired faithfulness scores across strands")
    ax.legend(fontsize=7, markerscale=2)

    ax = axes[1]
    data, labels = [], []
    for operator in sorted({r["operator"] for r in rows}):
        cell = [r for r in rows if r["operator"] == operator and not r["is_control"]]
        diffs = _finite(
            abs(r["deletion_auc"] - r["rc_deletion_auc"])
            for r in cell
            if r.get("deletion_auc") is not None and r.get("rc_deletion_auc") is not None
        )
        if diffs:
            data.append(diffs)
            labels.append(f"{operator}\n(n={len(diffs)})")
    if data:
        ax.boxplot(data, tick_labels=labels, showfliers=False)
    ax.set_ylabel("|forward - RC| deletion AUC")
    ax.set_title("Absolute strand difference by operator")
    ax.tick_params(axis="x", labelsize=7)
    fig.suptitle(
        "Perturbations are coupled across strands: a biological position receives\n"
        "corresponding complemented replacements in both orientations.",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=_DPI)
    plt.close(fig)
    return path


def plot_signal_background(signal_rows, threshold_rows, path: Path) -> Path:
    plt = _setup()
    methods = sorted({r["method"] for r in signal_rows})
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    ax = axes[0]
    width = 0.26
    for j, (region, key) in enumerate(
        (("motif (8 bp)", "motif_spearman"),
         ("background", "background_spearman"),
         ("whole sequence", "whole_spearman"))
    ):
        xs, ys, es = [], [], []
        for i, method in enumerate(methods):
            vals = _finite(r[key] for r in signal_rows if r["method"] == method)
            if not vals:
                continue
            xs.append(i + j * width - width)
            ys.append(np.mean(vals))
            es.append(np.std(vals))
        ax.bar(xs, ys, width=width, yerr=es, capsize=2, label=region)
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=20, ha="right", fontsize=7)
    ax.set_ylabel("Spearman (forward vs RC)")
    ax.set_title("Experiment E: agreement by sequence region")
    ax.legend(fontsize=8)

    ax = axes[1]
    for method in methods:
        quantiles, means = [], []
        for q in sorted({r["quantile"] for r in threshold_rows}):
            vals = _finite(
                r["spearman"] for r in threshold_rows
                if r["method"] == method and r["quantile"] == q
            )
            if vals:
                quantiles.append(q)
                means.append(np.mean(vals))
        ax.plot(quantiles, means, marker="o", linewidth=1.2, label=method)
    ax.set_xlabel("magnitude quantile cutoff (positions below are dropped)")
    ax.set_ylabel("Spearman (forward vs RC)")
    ax.set_title("Threshold sensitivity — swept, not chosen")
    ax.legend(fontsize=7)
    fig.suptitle(
        "Does the Step 3 strand inconsistency survive removing low-attribution background?",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=_DPI)
    plt.close(fig)
    return path


# ------------------------------------------------------------------- entry


def write_all(experiment: dict[str, Any], out_dir: Path | str) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    config = experiment["config"]
    rows = experiment["faithfulness"]
    positives = [r for r in rows if r["population"] == "positive"]

    value_keys = (
        "deletion_auc", "insertion_auc", "deletion_auc_normalised",
        "insertion_auc_normalised", "mean_drop_first_8", "comprehensiveness",
        "sufficiency", "dynamic_range", "rc_deletion_auc",
        "deletion_auc_prob", "insertion_auc_prob",
    )
    summary = _aggregate(
        positives,
        ("length_bp", "model", "operator", "method", "population"),
        value_keys,
    )
    for row in summary:
        cell = [
            r for r in positives
            if all(r[k] == row[k] for k in ("length_bp", "model", "operator", "method"))
        ]
        row["n_not_normalisable"] = sum(1 for r in cell if not r["normalisable"])
        by_sequence: dict[str, list[float]] = defaultdict(list)
        for r in cell:
            v = r.get(PRIMARY)
            if v is not None and np.isfinite(float(v)):
                by_sequence[r["record_id"]].append(float(v))
        means = {k: float(np.mean(v)) for k, v in by_sequence.items()}
        low, high = paired_bootstrap_ci(
            means,
            n_resamples=int(config["bootstrap"]["n_resamples"]),
            seed=int(config["bootstrap"]["seed"]),
            confidence=float(config["bootstrap"]["confidence"]),
        )
        row[f"{PRIMARY}_ci_low"] = low
        row[f"{PRIMARY}_ci_high"] = high
    written["faithfulness_metrics"] = _write_csv(
        summary, out_dir / "faithfulness_metrics.csv"
    )
    written["faithfulness_per_sequence"] = _write_csv(
        rows, out_dir / "faithfulness_per_sequence.csv.gz"
    )

    # --- Experiment C: rankings under each operator -------------------------
    ranking_rows: list[dict[str, Any]] = []
    rankings_by_operator: dict[str, dict[str, float]] = {}
    for operator in sorted({r["operator"] for r in positives}):
        scores: dict[str, float] = {}
        for method in sorted({r["method"] for r in positives}):
            vals = _finite(
                r[PRIMARY] for r in positives
                if r["operator"] == operator and r["method"] == method
            )
            if vals:
                scores[method] = float(np.mean(vals))
        if not scores:
            continue
        ranks = rank_methods(scores, higher_is_better=PRIMARY not in LOWER_IS_BETTER)
        rankings_by_operator[operator] = ranks
        for method, rank in ranks.items():
            ranking_rows.append(
                {
                    "operator": operator,
                    "method": method,
                    "score": scores[method],
                    "rank": rank,
                    "metric": PRIMARY,
                    "is_control": method in config["controls"],
                }
            )
    written["evaluator_rankings"] = _write_csv(
        ranking_rows, out_dir / "evaluator_rankings.csv"
    )

    disagreement = ranking_disagreement(rankings_by_operator)
    # Localization ranking from Step 3, for the ground-truth-vs-faithfulness gap.
    try:
        step3 = json.loads(
            (Path(__file__).resolve().parents[3] / "results" / "step_03"
             / "attribution_metrics.json").read_text()
        )
        loc_scores: dict[str, list[float]] = defaultdict(list)
        for row in step3["localization_summary"]:
            if row["orientation"] == "forward" and row["method"] in config["methods"]:
                loc_scores[row["method"]].append(row["precision_at_k_mean"])
        if loc_scores:
            loc_rank = rank_methods(
                {k: float(np.mean(v)) for k, v in loc_scores.items()},
                higher_is_better=True,
            )
            for operator, ranks in rankings_by_operator.items():
                shared = sorted(set(loc_rank) & set(ranks))
                if len(shared) > 2:
                    from strandxai.xai.consistency import spearman_correlation

                    disagreement.append(
                        {
                            "evaluator_a": "ground_truth_localization",
                            "evaluator_b": operator,
                            "n_methods": len(shared),
                            "spearman": spearman_correlation(
                                np.array([loc_rank[m] for m in shared]),
                                np.array([ranks[m] for m in shared]),
                            ),
                            "kendall_tau_b": float("nan"),
                            "pairwise_reversal_rate": float("nan"),
                            "n_reversals": -1,
                            "n_comparable_pairs": -1,
                        }
                    )
    except FileNotFoundError:
        pass
    written["ranking_disagreement"] = _write_csv(
        disagreement, out_dir / "ranking_disagreement.csv"
    )

    # --- Experiment D -------------------------------------------------------
    rc_rows = []
    for operator in sorted({r["operator"] for r in positives}):
        for method in sorted({r["method"] for r in positives}):
            cell = [
                r for r in positives
                if r["operator"] == operator and r["method"] == method
            ]
            forward = _finite(r["deletion_auc"] for r in cell)
            reverse = _finite(r["rc_deletion_auc"] for r in cell)
            n = min(len(forward), len(reverse))
            if n < 2:
                continue
            from strandxai.xai.consistency import spearman_correlation

            diffs = np.abs(np.array(forward[:n]) - np.array(reverse[:n]))
            rc_rows.append(
                {
                    "operator": operator,
                    "method": method,
                    "n": n,
                    "mean_abs_difference": float(diffs.mean()),
                    "median_abs_difference": float(np.median(diffs)),
                    "q95_abs_difference": float(np.quantile(diffs, 0.95)),
                    "paired_spearman": spearman_correlation(
                        np.array(forward[:n]), np.array(reverse[:n])
                    ),
                    "mean_forward": float(np.mean(forward[:n])),
                    "mean_rc": float(np.mean(reverse[:n])),
                    "is_control": method in config["controls"],
                }
            )
    # Ranking changes between orientations.
    for orientation_key, label in (("deletion_auc", "forward"), ("rc_deletion_auc", "rc")):
        scores = {}
        for method in sorted({r["method"] for r in positives}):
            vals = _finite(r[orientation_key] for r in positives if r["method"] == method)
            if vals:
                scores[method] = float(np.mean(vals))
        if scores:
            ranks = rank_methods(scores, higher_is_better=False)
            for method, rank in ranks.items():
                rc_rows.append(
                    {
                        "operator": "ALL",
                        "method": method,
                        "n": -1,
                        "mean_abs_difference": float("nan"),
                        "orientation_ranking": label,
                        "rank": rank,
                        "is_control": method in config["controls"],
                    }
                )
    written["rc_faithfulness"] = _write_csv(rc_rows, out_dir / "rc_faithfulness.csv")

    # --- Experiment F -------------------------------------------------------
    interventions = experiment["interventions"]
    written["ground_truth_interventions"] = _write_csv(
        interventions, out_dir / "ground_truth_interventions.csv"
    )

    # --- Validity -----------------------------------------------------------
    validity_summary = []
    for operator in sorted({r["operator"] for r in experiment["validity"]}):
        cell = [r for r in experiment["validity"] if r["operator"] == operator]
        spec = experiment["operators"].get(operator, {})
        validity_summary.append(
            {
                "operator": operator,
                "n": len(cell),
                "declared_valid_dna": spec.get("valid_dna"),
                "declared_in_distribution": spec.get("in_distribution"),
                "observed_valid_one_hot_dna": float(
                    np.mean([r["valid_one_hot_dna"] for r in cell])
                ),
                "mean_n_changed": float(np.mean([r["n_changed"] for r in cell])),
                "mean_fraction_unchanged_replacements": float(
                    np.mean(_finite(r["fraction_unchanged_replacements"] for r in cell))
                ),
                "mean_abs_gc_difference": float(
                    np.mean(np.abs(_finite(r["gc_difference"] for r in cell)))
                ),
                "mean_composition_l1": float(
                    np.mean(_finite(r["composition_l1"] for r in cell))
                ),
                "mean_dinucleotide_l1": float(
                    np.mean(_finite(r["dinucleotide_l1"] for r in cell))
                ),
                "fraction_motif_destroyed": float(
                    np.mean([r["motif_destroyed"] for r in cell])
                ),
                "fraction_motif_created": float(
                    np.mean([r["motif_created"] for r in cell])
                ),
            }
        )
    written["perturbation_validity"] = _write_csv(
        validity_summary, out_dir / "perturbation_validity.csv"
    )

    # --- Experiment E -------------------------------------------------------
    signal_summary = _aggregate(
        experiment["signal_background"],
        ("length_bp", "model", "method"),
        ("motif_spearman", "background_spearman", "whole_spearman",
         "motif_cosine", "background_cosine", "whole_cosine",
         "mean_abs_motif", "mean_abs_background",
         "magnitude_ratio_motif_to_background"),
    )
    written["signal_background"] = _write_csv(
        signal_summary, out_dir / "signal_background.csv"
    )
    threshold_summary = _aggregate(
        experiment["threshold_sensitivity"],
        ("length_bp", "method", "quantile"),
        ("spearman", "fraction_kept"),
    )
    written["threshold_sensitivity"] = _write_csv(
        threshold_summary, out_dir / "threshold_sensitivity.csv"
    )

    # --- summary JSON -------------------------------------------------------
    summary_json = {
        "step": 4,
        "config": config,
        "environment": experiment["environment"],
        "operators": experiment["operators"],
        "schedule_by_length": experiment["schedule_by_length"],
        "checkpoint_verification_passed": all(
            c["matches"] for c in experiment["checkpoint_verification"]
        ),
        "step03_array_verification_passed": all(
            c["matches"] for c in experiment["step03_array_verification"]
        ),
        "curve_array": experiment["curve_array"],
        "n_faithfulness_rows": len(rows),
        "n_positive_rows": len(positives),
        "n_intervention_rows": len(interventions),
        "rankings_by_operator": rankings_by_operator,
        "ranking_disagreement": disagreement,
        "runtime_seconds": experiment["runtime_seconds"],
    }
    (out_dir / "experiment_summary.json").write_text(
        json.dumps(summary_json, indent=2, default=float) + "\n"
    )
    written["experiment_summary"] = out_dir / "experiment_summary.json"

    written["deletion_insertion_curves"] = plot_deletion_insertion(
        experiment, out_dir / "deletion_insertion_curves.png"
    )
    written["evaluator_ranking_heatmap"] = plot_ranking_heatmap(
        ranking_rows, out_dir / "evaluator_ranking_heatmap.png"
    )
    written["baseline_sensitivity"] = plot_baseline_sensitivity(
        summary, out_dir / "baseline_sensitivity.png"
    )
    written["strand_faithfulness"] = plot_strand_faithfulness(
        positives, out_dir / "strand_faithfulness.png"
    )
    written["signal_background_analysis"] = plot_signal_background(
        experiment["signal_background"], experiment["threshold_sensitivity"],
        out_dir / "signal_background_analysis.png",
    )
    return written
