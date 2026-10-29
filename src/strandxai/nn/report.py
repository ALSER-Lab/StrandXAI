"""Writing Step 2 results: CSV, JSON and figures."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless: no display on a compute node
import matplotlib.pyplot as plt  # noqa: E402

from strandxai.nn.experiment import MODEL_A, MODEL_B, MODEL_LABELS  # noqa: E402

METRIC_COLUMNS = ("accuracy", "precision", "recall", "macro_f1", "roc_auc")


def write_classification_csv(results: list[dict[str, Any]], path: Path) -> Path:
    """One row per (length, model, seed, test orientation)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "length_bp",
                "model",
                "seed",
                "test_orientation",
                *METRIC_COLUMNS,
                "tn",
                "fp",
                "fn",
                "tp",
                "n",
            ]
        )
        for run in results:
            for orientation, key in (
                ("forward", "metrics_forward"),
                ("reverse_complement", "metrics_reverse"),
            ):
                metrics = run[key]
                cm = metrics["confusion_matrix"]
                writer.writerow(
                    [
                        run["length"],
                        run["model"],
                        run["seed"],
                        orientation,
                        *[f"{metrics[m]:.6f}" for m in METRIC_COLUMNS],
                        cm["tn"],
                        cm["fp"],
                        cm["fn"],
                        cm["tp"],
                        metrics["n"],
                    ]
                )
    return path


def write_rc_consistency_csv(results: list[dict[str, Any]], path: Path) -> Path:
    """One row per trained model, describing its behaviour under an RC flip."""
    columns = (
        "agreement_rate",
        "flip_fraction",
        "mean_abs_prob_diff",
        "median_abs_prob_diff",
        "max_abs_prob_diff",
        "prob_correlation",
        "accuracy_forward",
        "accuracy_reverse",
        "accuracy_drop",
        "roc_auc_forward",
        "roc_auc_reverse",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["length_bp", "model", "seed", "n_test", *columns])
        for run in results:
            rc = run["rc_consistency"]
            writer.writerow(
                [
                    run["length"],
                    run["model"],
                    run["seed"],
                    rc["n"],
                    *[f"{rc[c]:.6f}" for c in columns],
                ]
            )
    return path


def write_training_history_csv(results: list[dict[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "length_bp",
                "model",
                "seed",
                "epoch",
                "train_loss",
                "val_loss",
                "val_accuracy",
                "val_macro_f1",
                "val_roc_auc",
            ]
        )
        for run in results:
            for row in run["history"]:
                writer.writerow(
                    [
                        run["length"],
                        run["model"],
                        run["seed"],
                        row["epoch"],
                        f"{row['train_loss']:.6f}",
                        f"{row['val_loss']:.6f}",
                        f"{row['val_accuracy']:.6f}",
                        f"{row['val_macro_f1']:.6f}",
                        f"{row['val_roc_auc']:.6f}",
                    ]
                )
    return path


def write_checkpoint_manifest(results: list[dict[str, Any]], path: Path) -> Path:
    """Checkpoints stay out of git; their paths and checksums do not."""
    manifest = [
        {
            "length_bp": run["length"],
            "model": run["model"],
            "seed": run["seed"],
            "path": run["checkpoint"],
            "sha256": run["checkpoint_sha256"],
            "best_epoch": run["best_epoch"],
            "n_parameters": run["n_parameters"],
        }
        for run in results
        if run["checkpoint"]
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return path


_COLORS = {MODEL_A: "#3b6ea5", MODEL_B: "#c2622d"}


def plot_training_curves(results: list[dict[str, Any]], path: Path) -> Path:
    """Training and validation loss per length, one line per model and seed."""
    lengths = sorted({r["length"] for r in results})
    fig, axes = plt.subplots(
        1, len(lengths), figsize=(6 * len(lengths), 4.2), squeeze=False
    )
    for col, length in enumerate(lengths):
        ax = axes[0][col]
        for model_name in (MODEL_A, MODEL_B):
            runs = [
                r for r in results if r["length"] == length and r["model"] == model_name
            ]
            for i, run in enumerate(runs):
                epochs = [h["epoch"] for h in run["history"]]
                ax.plot(
                    epochs,
                    [h["train_loss"] for h in run["history"]],
                    color=_COLORS[model_name],
                    alpha=0.85,
                    linewidth=1.4,
                    label=f"{MODEL_LABELS[model_name]} — train" if i == 0 else None,
                )
                ax.plot(
                    epochs,
                    [h["val_loss"] for h in run["history"]],
                    color=_COLORS[model_name],
                    alpha=0.55,
                    linewidth=1.4,
                    linestyle="--",
                    label=f"{MODEL_LABELS[model_name]} — val" if i == 0 else None,
                )
        ax.set_title(f"{length} bp")
        ax.set_xlabel("epoch")
        ax.set_ylabel("BCE loss")
        ax.grid(alpha=0.25, linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        if col == 0:
            ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Step 2 — training and validation loss (all seeds)", fontsize=12)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_confusion_matrices(results: list[dict[str, Any]], path: Path) -> Path:
    """Seed-summed confusion matrices, forward test orientation."""
    lengths = sorted({r["length"] for r in results})
    # Only plot cells that actually ran: a partial grid is a legitimate result.
    models = [m for m in (MODEL_A, MODEL_B) if any(r["model"] == m for r in results)]
    fig, axes = plt.subplots(
        len(models), len(lengths), figsize=(3.6 * len(lengths), 3.4 * len(models)),
        squeeze=False,
    )
    for row, model_name in enumerate(models):
        for col, length in enumerate(lengths):
            ax = axes[row][col]
            runs = [
                r for r in results if r["length"] == length and r["model"] == model_name
            ]
            if not runs:
                ax.axis("off")
                ax.set_title(f"{MODEL_LABELS[model_name]}\n{length} bp — not run", fontsize=9)
                continue
            totals = {"tn": 0, "fp": 0, "fn": 0, "tp": 0}
            for run in runs:
                for key in totals:
                    totals[key] += run["metrics_forward"]["confusion_matrix"][key]
            matrix = [[totals["tn"], totals["fp"]], [totals["fn"], totals["tp"]]]
            ax.imshow(matrix, cmap="Blues", vmin=0)
            for i in range(2):
                for j in range(2):
                    total = sum(totals.values())
                    ax.text(
                        j,
                        i,
                        f"{matrix[i][j]}\n{matrix[i][j] / total:.1%}",
                        ha="center",
                        va="center",
                        fontsize=10,
                        color="white" if matrix[i][j] > total * 0.25 else "black",
                    )
            ax.set_xticks([0, 1], ["pred 0", "pred 1"])
            ax.set_yticks([0, 1], ["true 0", "true 1"])
            ax.set_title(f"{MODEL_LABELS[model_name]}\n{length} bp", fontsize=9)
    fig.suptitle(
        "Step 2 — confusion matrices, forward test sequences (summed over seeds)",
        fontsize=11,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_rc_consistency(results: list[dict[str, Any]], path: Path) -> Path:
    """Agreement rate and probability shift under reverse complementation."""
    lengths = sorted({r["length"] for r in results})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    width = 0.35
    positions = range(len(lengths))

    present = [m for m in (MODEL_A, MODEL_B) if any(r["model"] == m for r in results)]
    offsets = (-width / 2, width / 2) if len(present) == 2 else (0.0,)
    for offset, model_name in zip(offsets, present):
        agreements, deltas = [], []
        for length in lengths:
            runs = [
                r for r in results if r["length"] == length and r["model"] == model_name
            ]
            agreements.append(
                sum(r["rc_consistency"]["agreement_rate"] for r in runs) / len(runs)
                if runs
                else 0.0
            )
            deltas.append(
                sum(r["rc_consistency"]["mean_abs_prob_diff"] for r in runs) / len(runs)
                if runs
                else 0.0
            )
        axes[0].bar(
            [p + offset for p in positions],
            agreements,
            width,
            color=_COLORS[model_name],
            label=MODEL_LABELS[model_name],
        )
        axes[1].bar(
            [p + offset for p in positions],
            deltas,
            width,
            color=_COLORS[model_name],
            label=MODEL_LABELS[model_name],
        )

    for ax, title, ylabel in (
        (axes[0], "Prediction agreement, sequence vs. reverse complement", "agreement rate"),
        (axes[1], "Mean |p(forward) − p(reverse complement)|", "mean absolute difference"),
    ):
        ax.set_xticks(list(positions), [f"{length} bp" for length in lengths])
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25, linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylim(0, 1.05)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def write_all(experiment: dict[str, Any], out_dir: Path) -> dict[str, Path]:
    """Write every Step 2 artifact and return the paths actually produced."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = experiment["results"]

    written = {
        "classification_metrics_csv": write_classification_csv(
            results, out_dir / "classification_metrics.csv"
        ),
        "rc_consistency_csv": write_rc_consistency_csv(
            results, out_dir / "rc_consistency.csv"
        ),
        "training_history_csv": write_training_history_csv(
            results, out_dir / "training_history.csv"
        ),
        "checkpoint_manifest": write_checkpoint_manifest(
            results, out_dir / "checkpoint_manifest.json"
        ),
        "training_curves": plot_training_curves(results, out_dir / "training_curves.png"),
        "confusion_matrices": plot_confusion_matrices(
            results, out_dir / "confusion_matrices.png"
        ),
        "rc_consistency_figure": plot_rc_consistency(
            results, out_dir / "rc_consistency.png"
        ),
    }

    metrics_json = {
        "config": experiment["config"],
        "environment": experiment["environment"],
        "summary": experiment["summary"],
        "runs": [
            {
                k: v
                for k, v in run.items()
                if k not in ("history",)
            }
            for run in results
        ],
    }
    (out_dir / "classification_metrics.json").write_text(
        json.dumps(metrics_json, indent=2) + "\n"
    )
    written["classification_metrics_json"] = out_dir / "classification_metrics.json"

    experiment_summary = {
        "step": 2,
        "config": experiment["config"],
        "environment": experiment["environment"],
        "leakage_check": experiment["leakage_check"],
        "summary": experiment["summary"],
        "n_runs": len(results),
    }
    (out_dir / "experiment_summary.json").write_text(
        json.dumps(experiment_summary, indent=2) + "\n"
    )
    written["experiment_summary"] = out_dir / "experiment_summary.json"
    return written
