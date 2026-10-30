"""Step 3 result files and figures.

Aggregation policy, applied the same way everywhere:

- a *sequence-level* statistic is first summarised within a (length, model,
  seed, method) cell, then the **seed** mean and standard deviation are taken
  over those three per-seed values. Collapsing all sequences from all seeds
  into one pool would mix sequence variability with training-seed variability
  and shrink the error bars for the wrong reason;
- NaN entries (degenerate maps, negatives in a localization metric) are
  excluded from means and *counted*, so a metric can never be quietly averaged
  over a shifting denominator.
"""

from __future__ import annotations

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

__all__ = ["aggregate_by_seed", "write_all"]

_FIGURE_DPI = 150


def _finite(values: Iterable[float]) -> list[float]:
    return [float(v) for v in values if v is not None and np.isfinite(v)]


def _write_csv(rows: Sequence[dict[str, Any]], path: Path) -> Path:
    """Write rows as CSV, gzipped when the path ends in ``.gz``.

    The per-sequence tables are ~12 MB raw and compress about 4x. They are kept
    in the repository because reanalysis should not require cluster access, but
    gzipped so the history does not grow by that much at every step.
    """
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
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def aggregate_by_seed(
    rows: Sequence[dict[str, Any]],
    *,
    group_keys: Sequence[str],
    value_keys: Sequence[str],
) -> list[dict[str, Any]]:
    """Per-seed means first, then mean/sd across seeds (see module docstring)."""
    per_seed: dict[tuple, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    counts: dict[tuple, int] = defaultdict(int)
    for row in rows:
        key = tuple(row[k] for k in group_keys) + (row["seed"],)
        counts[key] += 1
        for value_key in value_keys:
            value = row.get(value_key)
            if value is not None and np.isfinite(value):
                per_seed[key][value_key].append(float(value))

    seed_means: dict[tuple, dict[str, float]] = {}
    for key, values in per_seed.items():
        seed_means[key] = {
            value_key: float(np.mean(v)) for value_key, v in values.items() if v
        }

    grouped: dict[tuple, list[tuple]] = defaultdict(list)
    for key in seed_means:
        grouped[key[:-1]].append(key)

    out: list[dict[str, Any]] = []
    for group, keys in sorted(grouped.items(), key=lambda kv: tuple(map(str, kv[0]))):
        row: dict[str, Any] = dict(zip(group_keys, group))
        row["n_seeds"] = len(keys)
        row["n_sequences_per_seed"] = int(
            np.mean([counts[k] for k in keys])
        )
        for value_key in value_keys:
            values = [
                seed_means[k][value_key] for k in keys if value_key in seed_means[k]
            ]
            row[f"{value_key}_mean"] = float(np.mean(values)) if values else float("nan")
            row[f"{value_key}_sd"] = (
                float(np.std(values, ddof=1)) if len(values) > 1 else float("nan")
            )
        out.append(row)
    return out


def _quantiles(rows, key, qs=(0.05, 0.25, 0.5, 0.75, 0.95)) -> dict[str, float]:
    values = _finite(r.get(key) for r in rows)
    if not values:
        return {f"q{int(q * 100):02d}": float("nan") for q in qs}
    return {f"q{int(q * 100):02d}": float(np.quantile(values, q)) for q in qs}


# --------------------------------------------------------------------------- figures


def _method_colour(methods: Sequence[str]) -> dict[str, Any]:
    import matplotlib.pyplot as plt

    palette = plt.get_cmap("tab10")
    return {m: palette(i % 10) for i, m in enumerate(sorted(methods))}


def plot_motif_localization(
    localization: Sequence[dict[str, Any]],
    random_ref: dict[str, dict[str, float]],
    path: Path,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in localization if r.get("orientation") == "forward"]
    lengths = sorted({r["length_bp"] for r in rows})
    methods = sorted({r["method"] for r in rows})
    colours = _method_colour(methods)

    fig, axes = plt.subplots(1, len(lengths), figsize=(7 * len(lengths), 5), squeeze=False)
    for col, length in enumerate(lengths):
        ax = axes[0][col]
        width = 0.8 / max(len(methods), 1)
        for i, method in enumerate(methods):
            cells = [
                r for r in rows if r["length_bp"] == length and r["method"] == method
            ]
            if not cells:
                continue
            configs = sorted({(r["model"],) for r in cells})
            xs, heights, errs = [], [], []
            for j, (model,) in enumerate(configs):
                values = _finite(
                    r["precision_at_k"] for r in cells if r["model"] == model
                )
                if not values:
                    continue
                xs.append(j + i * width - 0.4 + width / 2)
                heights.append(np.mean(values))
                errs.append(np.std(values))
            ax.bar(xs, heights, width=width, yerr=errs, capsize=3,
                   label=method, color=colours[method])
        reference = random_ref.get(str(length), {}).get("precision_at_k")
        if reference is not None:
            ax.axhline(reference, color="black", linestyle="--", linewidth=1.2,
                       label=f"random ranking ({reference:.3f})")
        ax.set_xticks(range(len({r['model'] for r in rows if r['length_bp'] == length})))
        ax.set_xticklabels(sorted({r["model"] for r in rows if r["length_bp"] == length}))
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Precision@8 against known motif")
        ax.set_xlabel("CNN training configuration")
        ax.set_title(f"{length} bp — motif localization (positives, forward strand)")
        ax.legend(fontsize=7, loc="upper right")
    fig.suptitle(
        "Experiment A: does the attribution find the planted 8-mer?\n"
        "Bars: mean over seeds and positive test sequences; error bars: sd over sequences.",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=_FIGURE_DPI)
    plt.close(fig)
    return path


def plot_rc_attribution_comparison(
    consistency: Sequence[dict[str, Any]], path: Path
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lengths = sorted({r["length_bp"] for r in consistency})
    methods = sorted({r["method"] for r in consistency})
    fig, axes = plt.subplots(
        len(lengths), 2, figsize=(13, 4.6 * len(lengths)), squeeze=False
    )
    for row_i, length in enumerate(lengths):
        for col, model in enumerate(sorted({r["model"] for r in consistency})):
            ax = axes[row_i][col]
            data, labels = [], []
            for method in methods:
                values = _finite(
                    r["spearman"]
                    for r in consistency
                    if r["length_bp"] == length
                    and r["model"] == model
                    and r["method"] == method
                )
                if values:
                    data.append(values)
                    labels.append(f"{method}\n(n={len(values)})")
            if data:
                ax.boxplot(data, tick_labels=labels, showfliers=False)
            ax.axhline(1.0, color="green", linestyle=":", linewidth=1,
                       label="perfect strand consistency")
            ax.set_ylim(-1.05, 1.05)
            ax.set_ylabel("Spearman(forward, RC aligned)")
            ax.set_title(f"{length} bp — {model}")
            ax.tick_params(axis="x", labelsize=6, rotation=30)
            ax.legend(fontsize=7, loc="lower right")
    fig.suptitle(
        "Experiment B: attribution agreement between a sequence and its reverse complement\n"
        "RC maps pulled back into forward coordinates. Boxes: sequence-level distribution, all seeds pooled.",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=_FIGURE_DPI)
    plt.close(fig)
    return path


def plot_prediction_vs_explanation(
    relationship: Sequence[dict[str, Any]], thresholds: dict[str, Any], path: Path
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = sorted({r["method"] for r in relationship})
    colours = _method_colour(methods)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    ax = axes[0]
    for method in methods:
        points = [
            (r["abs_prob_difference"], r["spearman"])
            for r in relationship
            if r["method"] == method
            and r.get("spearman") is not None
            and np.isfinite(r.get("spearman", float("nan")))
        ]
        if not points:
            continue
        xs, ys = zip(*points)
        ax.scatter(xs, ys, s=5, alpha=0.3, label=method, color=colours[method])
    large = thresholds.get("large_abs_prob_difference")
    if large is not None:
        ax.axvline(large, color="black", linestyle="--", linewidth=1,
                   label=f"large-change threshold ({large})")
    ax.set_xlabel("|p(forward) - p(reverse complement)|")
    ax.set_ylabel("Attribution Spearman (forward vs RC)")
    ax.set_title("Prediction shift vs explanation agreement")
    ax.legend(fontsize=7, markerscale=2)

    ax = axes[1]
    strata = [
        ("same class\nsmall change", lambda r: r["same_predicted_class"] and r["abs_prob_difference"] < thresholds["small_abs_prob_difference"]),
        ("same class\nlarge change", lambda r: r["same_predicted_class"] and r["abs_prob_difference"] >= thresholds["large_abs_prob_difference"]),
        ("class flipped", lambda r: not r["same_predicted_class"]),
    ]
    data, labels = [], []
    for label, predicate in strata:
        values = _finite(
            r["spearman"] for r in relationship if predicate(r)
        )
        if values:
            data.append(values)
            labels.append(f"{label}\n(n={len(values)})")
    if data:
        ax.boxplot(data, tick_labels=labels, showfliers=False)
    ax.set_ylabel("Attribution Spearman (forward vs RC)")
    ax.set_title("Explanation agreement by prediction-stability stratum")
    ax.tick_params(axis="x", labelsize=8)

    fig.suptitle(
        "Experiment C: does explanation instability follow the model's own prediction shift?\n"
        "Thresholds fixed in configs/xai_step03.json before results were inspected.",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=_FIGURE_DPI)
    plt.close(fig)
    return path


def plot_attribution_examples(
    experiment: dict[str, Any], array_dir: Path, path: Path, n_examples: int = 4
) -> Path:
    """Per-nucleotide attribution for a few sequences, forward vs aligned RC.

    Examples are chosen by a fixed rule — the first sequences of the paired
    subset by record_id — rather than by how well they illustrate anything.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    manifest = experiment.get("array_manifest", [])
    if not manifest:
        raise RuntimeError("no attribution arrays were written")
    entry = manifest[0]
    data = np.load(entry["path"], allow_pickle=True)
    record_ids = list(data["record_ids"])
    labels = data["labels"]
    masks = data["motif_mask"]

    method = next(
        (
            k.split("__")[0]
            for k in data.files
            if k.endswith("__forward") and "saliency" in k
        ),
        None,
    ) or next(k.split("__")[0] for k in data.files if k.endswith("__forward"))
    index = data[f"{method}__index"]
    forward = data[f"{method}__forward"]
    aligned = data[f"{method}__rc_aligned"]

    positive_rows = [i for i, idx in enumerate(index) if labels[idx] == 1]
    chosen = positive_rows[:n_examples]

    fig, axes = plt.subplots(len(chosen), 1, figsize=(13, 2.9 * len(chosen)), squeeze=False)
    for ax_i, row in enumerate(chosen):
        idx = int(index[row])
        ax = axes[ax_i][0]
        positions = np.arange(forward.shape[1])
        ax.plot(positions, forward[row], linewidth=0.9, label="forward strand")
        ax.plot(positions, aligned[row], linewidth=0.9, alpha=0.8,
                label="reverse complement (mapped to forward coordinates)")
        motif = np.where(masks[idx] > 0)[0]
        if motif.size:
            ax.axvspan(motif.min() - 0.5, motif.max() + 0.5, color="orange",
                       alpha=0.3, label="true motif (8 bp)")
        ax.axhline(0, color="grey", linewidth=0.6)
        ax.set_title(
            f"{record_ids[idx]}  |  {method}  |  {entry['key']}  |  "
            f"p(fwd)={data['prob_forward'][idx]:.3f}  p(rc)={data['prob_rc'][idx]:.3f}",
            fontsize=9,
        )
        ax.set_ylabel("attribution")
        if ax_i == 0:
            ax.legend(fontsize=7, loc="upper right")
    axes[-1][0].set_xlabel("position (bp)")
    fig.suptitle(
        "Attribution examples — first positives of the paired subset by record_id,\n"
        "not selected for how well they illustrate the hypothesis.",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=_FIGURE_DPI)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- entry


def write_all(experiment: dict[str, Any], out_dir: Path | str) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    localization = experiment["localization"]
    consistency = experiment["consistency"]
    relationship = experiment["relationship"]

    loc_values = (
        "precision_at_k", "recall_at_k", "average_precision",
        "mass_fraction", "first_hit_rank",
    )
    localization_summary = aggregate_by_seed(
        localization,
        group_keys=("length_bp", "model", "method", "orientation"),
        value_keys=loc_values,
    )
    written["attribution_metrics_csv"] = _write_csv(
        localization_summary, out_dir / "attribution_metrics.csv"
    )
    written["attribution_metrics_per_sequence_csv"] = _write_csv(
        localization, out_dir / "attribution_metrics_per_sequence.csv.gz"
    )

    cons_values = (
        "spearman", "cosine", "top_k_overlap", "mean_abs_difference",
        "normalised_mean_abs_difference", "localization_precision_difference",
    )
    consistency_summary = aggregate_by_seed(
        consistency,
        group_keys=("length_bp", "model", "method"),
        value_keys=cons_values,
    )
    for row in consistency_summary:
        cell = [
            r for r in consistency
            if r["length_bp"] == row["length_bp"]
            and r["model"] == row["model"]
            and r["method"] == row["method"]
        ]
        row["n_degenerate"] = sum(1 for r in cell if r.get("degenerate"))
        row.update({f"spearman_{k}": v for k, v in _quantiles(cell, "spearman").items()})
    written["rc_attribution_consistency_csv"] = _write_csv(
        consistency_summary, out_dir / "rc_attribution_consistency.csv"
    )
    written["rc_attribution_consistency_per_sequence_csv"] = _write_csv(
        consistency, out_dir / "rc_attribution_consistency_per_sequence.csv.gz"
    )

    thresholds = experiment["config"]["thresholds"]
    strata_rows: list[dict[str, Any]] = []
    for method in sorted({r["method"] for r in relationship}):
        cell = [r for r in relationship if r["method"] == method]
        definitions = {
            "all": lambda r: True,
            "same_predicted_class": lambda r: r["same_predicted_class"],
            "different_predicted_class": lambda r: not r["same_predicted_class"],
            "small_prob_change": lambda r: r["abs_prob_difference"]
            < thresholds["small_abs_prob_difference"],
            "large_prob_change": lambda r: r["abs_prob_difference"]
            >= thresholds["large_abs_prob_difference"],
            "correct_forward": lambda r: r["correct_forward"],
            "incorrect_forward": lambda r: not r["correct_forward"],
        }
        for name, predicate in definitions.items():
            subset = [r for r in cell if predicate(r)]
            spearmans = _finite(r["spearman"] for r in subset)
            overlaps = _finite(r["top_k_overlap"] for r in subset)
            probs = _finite(r["abs_prob_difference"] for r in subset)
            strata_rows.append(
                {
                    "method": method,
                    "stratum": name,
                    "n": len(subset),
                    "n_evaluable_spearman": len(spearmans),
                    "spearman_mean": float(np.mean(spearmans)) if spearmans else float("nan"),
                    "spearman_sd": float(np.std(spearmans, ddof=1)) if len(spearmans) > 1 else float("nan"),
                    "spearman_median": float(np.median(spearmans)) if spearmans else float("nan"),
                    "top_k_overlap_mean": float(np.mean(overlaps)) if overlaps else float("nan"),
                    "abs_prob_difference_mean": float(np.mean(probs)) if probs else float("nan"),
                }
            )
    # Correlation between prediction shift and explanation disagreement.
    from strandxai.xai.consistency import spearman_correlation

    for method in sorted({r["method"] for r in relationship}):
        cell = [
            r for r in relationship
            if r["method"] == method and np.isfinite(r.get("spearman", float("nan")))
        ]
        if len(cell) > 2:
            strata_rows.append(
                {
                    "method": method,
                    "stratum": "correlation_absprob_vs_attrspearman",
                    "n": len(cell),
                    "n_evaluable_spearman": len(cell),
                    "spearman_mean": spearman_correlation(
                        np.array([r["abs_prob_difference"] for r in cell]),
                        np.array([r["spearman"] for r in cell]),
                    ),
                    "spearman_sd": float("nan"),
                    "spearman_median": float("nan"),
                    "top_k_overlap_mean": spearman_correlation(
                        np.array([r["abs_logit_difference"] for r in cell]),
                        np.array([r["top_k_overlap"] for r in cell]),
                    ),
                    "abs_prob_difference_mean": float("nan"),
                }
            )
    written["prediction_explanation_relationship_csv"] = _write_csv(
        strata_rows, out_dir / "prediction_explanation_relationship.csv"
    )
    written["prediction_explanation_per_sequence_csv"] = _write_csv(
        relationship, out_dir / "prediction_explanation_per_sequence.csv.gz"
    )
    written["randomization_check_csv"] = _write_csv(
        experiment["randomization_check"], out_dir / "randomization_check.csv"
    )

    metrics_json = {
        "config": experiment["config"],
        "environment": experiment["environment"],
        "sampling": experiment["sampling"],
        "random_reference": experiment["random_reference"],
        "method_availability": experiment["method_availability"],
        "localization_summary": localization_summary,
        "rc_consistency_summary": consistency_summary,
        "prediction_explanation_strata": strata_rows,
        "randomization_check": experiment["randomization_check"],
    }
    (out_dir / "attribution_metrics.json").write_text(
        json.dumps(metrics_json, indent=2, default=float) + "\n"
    )
    written["attribution_metrics_json"] = out_dir / "attribution_metrics.json"

    summary = {
        "step": 3,
        "config": experiment["config"],
        "environment": experiment["environment"],
        "sampling": experiment["sampling"],
        "method_availability": experiment["method_availability"],
        "checkpoint_verification": experiment["checkpoint_verification"],
        "array_manifest": experiment["array_manifest"],
        "random_reference": experiment["random_reference"],
        "n_models": len(experiment["array_manifest"]),
        "n_localization_rows": len(localization),
        "n_consistency_rows": len(consistency),
        "runtime_seconds": experiment["runtime_seconds"],
    }
    (out_dir / "experiment_summary.json").write_text(
        json.dumps(summary, indent=2, default=float) + "\n"
    )
    written["experiment_summary"] = out_dir / "experiment_summary.json"

    array_dir = Path(experiment["array_manifest"][0]["path"]).parent if experiment["array_manifest"] else out_dir
    written["motif_localization"] = plot_motif_localization(
        localization, experiment["random_reference"], out_dir / "motif_localization.png"
    )
    written["rc_attribution_comparison"] = plot_rc_attribution_comparison(
        consistency, out_dir / "rc_attribution_comparison.png"
    )
    written["prediction_vs_explanation"] = plot_prediction_vs_explanation(
        relationship, thresholds, out_dir / "prediction_vs_explanation.png"
    )
    written["attribution_examples"] = plot_attribution_examples(
        experiment, array_dir, out_dir / "attribution_examples.png"
    )
    return written
