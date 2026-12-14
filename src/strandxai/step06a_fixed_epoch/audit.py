"""Audit of the ORIGINAL Step 6A training runs (job 488278), read-only.

Sources, in order of authority, and what each one can and cannot tell us:

1. ``$WORK/.../step_06a/B_undilated/training/{training_history.csv,
   classification_metrics.json}`` — B's complete per-epoch history, epochs run,
   best epoch and per-run training seconds, as written by the job.
2. ``$WORK/.../step_06a/logs/job.488278.out`` — for **both** models: the
   ``early stop at epoch N (best epoch M ...)`` line, and train loss / val loss /
   val AUC at epoch 1 and every 5th epoch.
3. Step 6A's checkpoint files, which embed ``best_epoch``.

C's per-epoch history and per-run training seconds were **overwritten** on
2026-10-31 by a later 101 bp run that reused ``outputs/step_06a/C_dilated/
training`` (see the ``work_dir`` note in ``step06a.pipeline.run_architecture``).
C's checkpoints for 150/300 bp still carry their 2026-10-30 timestamps; this
module re-scores them on the test split and checks the result against the
per-run accuracies committed in ``results/step_06a/classification_metrics.csv``
to prove they are the originals. Epoch counts are never inferred from time.
"""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Any

from strandxai.nn.experiment import REPO_ROOT

ORIGINAL_JOB = "488278"
LOG_MODEL = {"Model A (standard)": "standard", "Model B (RC-augmented)": "rc_augmented"}
ARCHS = ("B_undilated", "C_dilated")


def _step06a_root(work_root: Path) -> Path:
    return work_root / "outputs" / "step_06a"


def parse_log(path: Path) -> dict[tuple, dict[str, Any]]:
    """Per-run facts printed by the original trainer."""
    runs: dict[tuple, dict[str, Any]] = {}
    arch = None
    key = None
    run_re = re.compile(r"\[step02\] (\d+)bp\s+(Model [AB] \([^)]*\))\s+seed (\d+)")
    epoch_re = re.compile(
        r"epoch\s+(\d+)\s+train_loss ([\d.]+)\s+val_loss ([\d.]+)\s+val_auc ([\d.]+)"
    )
    stop_re = re.compile(r"early stop at epoch (\d+) \(best epoch (\d+), val roc_auc ([\d.]+)\)")
    for line in Path(path).read_text().splitlines():
        if "[step06a] training" in line:
            arch = line.split("training", 1)[1].split()[0]
            continue
        m = run_re.search(line)
        if m and arch:
            key = (arch, int(m.group(1)), LOG_MODEL[m.group(2)], int(m.group(3)))
            runs[key] = {"logged_epochs": [], "early_stop_line": None}
            continue
        if key is None:
            continue
        m = epoch_re.search(line)
        if m:
            runs[key]["logged_epochs"].append(
                {"epoch": int(m.group(1)), "train_loss": float(m.group(2)),
                 "val_loss": float(m.group(3)), "val_roc_auc": float(m.group(4))}
            )
            continue
        m = stop_re.search(line)
        if m:
            runs[key]["early_stop_line"] = {
                "epochs_run": int(m.group(1)), "best_epoch": int(m.group(2)),
                "best_val_roc_auc": float(m.group(3)),
            }
    return runs


def _committed_test_accuracy() -> dict[tuple, float]:
    out = {}
    with (REPO_ROOT / "results" / "step_06a" / "classification_metrics.csv").open() as fh:
        for row in csv.DictReader(fh):
            out[(row["architecture"], int(row["length_bp"]), row["model"], int(row["seed"]))] = float(row["accuracy"])
    return out


def _committed_subtypes() -> dict[tuple, dict[str, float]]:
    out: dict[tuple, dict[str, float]] = {}
    with (REPO_ROOT / "results" / "step_06a" / "negative_subtype_analysis.csv").open() as fh:
        for row in csv.DictReader(fh):
            k = (row["architecture"], int(row["length_bp"]), row["model"], int(row["seed"]))
            out.setdefault(k, {})[row["negative_kind"]] = float(row["accuracy"])
    return out


def run_audit(work_root: Path, *, n_train_per_length: dict[int, int], batch_size: int,
              rescore_checkpoints: bool = True, device: str = "cpu") -> dict[str, Any]:
    root = _step06a_root(work_root)
    log = parse_log(root / "logs" / f"job.{ORIGINAL_JOB}.out")
    committed_acc = _committed_test_accuracy()
    committed_sub = _committed_subtypes()

    b_runs = {
        (r["length"], r["model"], r["seed"]): r
        for r in json.loads(
            (root / "B_undilated" / "training" / "classification_metrics.json").read_text()
        )["runs"]
    }
    b_history: dict[tuple, list[dict[str, float]]] = {}
    with (root / "B_undilated" / "training" / "training_history.csv").open() as fh:
        for row in csv.DictReader(fh):
            b_history.setdefault((int(row["length_bp"]), row["model"], int(row["seed"])), []).append(
                {k: (int(v) if k == "epoch" else float(v)) for k, v in row.items()
                 if k not in ("length_bp", "model", "seed")}
            )

    rescored = {}
    if rescore_checkpoints:
        rescored = _rescore_original_checkpoints(root, device)

    rows, curves = [], []
    for (arch, length, model, seed), entry in sorted(log.items()):
        stop = entry["early_stop_line"]
        logged = entry["logged_epochs"]
        last_logged = max(e["epoch"] for e in logged)
        epochs_run = stop["epochs_run"] if stop else last_logged
        best_from_log = stop["best_epoch"] if stop else None
        ck = rescored.get((arch, length, model, seed), {})
        best_epoch = best_from_log if best_from_log is not None else ck.get("best_epoch")
        b = b_runs.get((length, model, seed)) if arch == "B_undilated" else None
        if b is not None:
            assert b["epochs_run"] == epochs_run and b["best_epoch"] == best_epoch, (arch, length, model, seed)
        upe = math.ceil(n_train_per_length[length] / batch_size)
        rows.append(
            {
                "architecture": arch, "length_bp": length, "model": model, "seed": seed,
                "epochs_completed": epochs_run,
                "best_val_epoch": best_epoch,
                "best_epoch_source": "log early-stop line" if best_from_log is not None else "checkpoint payload",
                "early_stopped": stop is not None,
                "stop_reason": (f"patience 10 exhausted (no val AUC gain after epoch {best_epoch})"
                                if stop else "reached 60-epoch cap"),
                "epochs_after_best": epochs_run - best_epoch,
                "optimizer_updates_completed": epochs_run * upe,
                "optimizer_updates_to_best": best_epoch * upe,
                "updates_per_epoch": upe,
                # Without an early-stop line the log never prints the best
                # epoch's AUC (only every 5th epoch), so it is left missing.
                "best_val_roc_auc": stop["best_val_roc_auc"] if stop else None,
                "train_seconds": b["train_seconds"] if b else None,
                "train_seconds_source": "B classification_metrics.json" if b else
                    "unavailable (C per-run record overwritten 2026-10-31; aggregate 505 s for 12 runs)",
                "history_source": "full per-epoch CSV" if b else "job log, epoch 1 and every 5th",
                "test_accuracy_committed": committed_acc.get((arch, length, model, seed)),
                "test_bad_spacing_committed": committed_sub.get((arch, length, model, seed), {}).get("bad_spacing"),
                "checkpoint_rescored_accuracy": ck.get("test_accuracy"),
                "checkpoint_matches_committed": (
                    None if not ck else
                    abs(ck["test_accuracy"] - committed_acc[(arch, length, model, seed)]) < 1e-9
                ),
                "checkpoint_best_epoch": ck.get("best_epoch"),
            }
        )
        if b is not None:
            for h in b_history[(length, model, seed)]:
                curves.append({"architecture": arch, "length_bp": length, "model": model, "seed": seed,
                               "source": "csv", **h})
        else:
            for h in logged:
                curves.append({"architecture": arch, "length_bp": length, "model": model, "seed": seed,
                               "source": "log", **h})
    # The log and the CSV must agree wherever both exist.
    disagreements = 0
    for (arch, length, model, seed), entry in log.items():
        if arch != "B_undilated":
            continue
        hist = {h["epoch"]: h for h in b_history[(length, model, seed)]}
        for e in entry["logged_epochs"]:
            h = hist[e["epoch"]]
            if abs(h["val_roc_auc"] - e["val_roc_auc"]) > 6e-5 or abs(h["train_loss"] - e["train_loss"]) > 6e-5:
                disagreements += 1
    return {"runs": rows, "curves": curves, "log_csv_disagreements_B": disagreements}


def _rescore_original_checkpoints(root: Path, device: str) -> dict[tuple, dict[str, Any]]:
    import numpy as np
    import torch

    from strandxai.nn.dataset import load_records, split_tensors
    from strandxai.nn.dilated import DilatedCNNConfig, build_dilated_model
    from strandxai.step05.pipeline import data_dir_for

    records = load_records(data_dir_for("v2b"))
    out = {}
    tensors = {L: split_tensors(records, L, "test") for L in (150, 300)}
    for arch in ARCHS:
        for path in sorted((root / arch / "checkpoints").glob("L*_seed*.pt")):
            m = re.match(r"L(\d+)_(standard|rc_augmented)_seed(\d+)\.pt", path.name)
            length = int(m.group(1))
            if length not in tensors:
                continue  # the 2026-10-31 L101 files belong to a later step
            payload = torch.load(path, map_location="cpu", weights_only=False)
            model = build_dilated_model(DilatedCNNConfig.from_dict(payload["cnn_config"])).to(device)
            model.load_state_dict(payload["state_dict"])
            model.eval()
            fwd, _, labels, _ = tensors[length]
            with torch.no_grad():
                prob = torch.sigmoid(model(fwd.to(device))).cpu().numpy()
            acc = float(np.mean((prob >= 0.5) == labels.numpy()))
            out[(arch, length, m.group(2), int(m.group(3)))] = {
                "best_epoch": int(payload["best_epoch"]), "test_accuracy": acc,
                "mtime": path.stat().st_mtime,
            }
    return out
