"""Run the 24 fixed-epoch trainings and score their pre-specified checkpoints.

Layout (nothing from Step 6A is read for writing):

* ``results/step_06a_fixed_epoch/runs/<run_id>.json`` — one record per run:
  full per-epoch history, test metrics at every checkpoint epoch, optimizer
  updates, fingerprints, replay check. Written atomically, so an interrupted
  job resumes by skipping completed runs.
* ``results/step_06a_fixed_epoch/predictions/<run_id>.npz`` — per-sequence test
  probabilities at each checkpoint epoch and validation probabilities at every
  epoch, for paired item-level resampling.
* ``$WORK/strandxai/outputs/step_06a_fixed_epoch/checkpoints/`` — the weights.

Runs are ordered pair by pair (B then C for the same length/augmentation/seed),
so a partial grid always contains complete pairs.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from strandxai.nn.dataset import build_dataloaders, load_records, split_tensors, validate_splits
from strandxai.nn.dilated import DilatedCNNConfig, build_dilated_model
from strandxai.nn.experiment import REPO_ROOT, environment_info, sha256_file
from strandxai.nn.metrics import classification_metrics
from strandxai.nn.train import TrainConfig, resolve_device
from strandxai.step05.pipeline import data_dir_for
from strandxai.step06a_fixed_epoch.trainer import state_fingerprint, train_fixed_epochs

CONFIG_PATH = REPO_ROOT / "configs" / "step06a_fixed_epoch.json"
SUBTYPES = ("a_only", "b_only", "bad_spacing")
ARCHITECTURES = ("B_undilated", "C_dilated")


def _work_root() -> Path:
    work = os.environ.get("WORK")
    return Path(work) / "strandxai" if work else REPO_ROOT


def default_work_dir() -> Path:
    return _work_root() / "outputs" / "step_06a_fixed_epoch"


def original_checkpoint(architecture: str, length: int, model: str, seed: int) -> Path:
    """Step 6A's best-validation checkpoint (read only)."""
    return (
        _work_root() / "outputs" / "step_06a" / architecture / "checkpoints"
        / f"L{length}_{model}_seed{seed}.pt"
    )


def run_id(architecture: str, length: int, model: str, seed: int) -> str:
    return f"{architecture}_L{length}_{model}_seed{seed}"


def load_config(path: Path | None = None) -> dict[str, Any]:
    return json.loads(Path(path or CONFIG_PATH).read_text())


def config_hash(config: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]


def git_state() -> dict[str, Any]:
    def _git(*args: str) -> str:
        try:
            return subprocess.run(
                ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
            ).stdout.strip()
        except Exception:  # noqa: BLE001 - provenance is best effort
            return ""

    return {
        "commit": _git("rev-parse", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty_files": [l for l in _git("status", "--porcelain").splitlines() if l],
    }


# --------------------------------------------------------------------- metrics


def full_metrics(
    y_true: np.ndarray, prob: np.ndarray, kinds: np.ndarray, threshold: float,
    logits: np.ndarray | None = None,
) -> dict[str, float]:
    """Every endpoint, with Step 6A's definitions.

    ``accuracy``/``roc_auc`` come from ``strandxai.nn.metrics`` exactly as in
    Step 6A; subtype accuracy is ``(prob >= threshold) == label`` within the
    subtype, as in ``step06a.pipeline.negative_subtype_analysis``.
    """
    from sklearn.metrics import average_precision_score

    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob, dtype=np.float64)
    base = classification_metrics(y_true, prob, threshold)
    pred = (prob >= threshold).astype(int)
    pos = y_true == 1
    neg = ~pos
    out = {
        "accuracy": float(base["accuracy"]),
        "roc_auc": float(base["roc_auc"]),
        "auprc": float(average_precision_score(y_true, prob)),
        "macro_f1": float(base["macro_f1"]),
        "positive_accuracy": float((pred[pos] == 1).mean()),
        "negative_accuracy": float((pred[neg] == 0).mean()),
    }
    out["balanced_accuracy"] = 0.5 * (out["positive_accuracy"] + out["negative_accuracy"])
    for kind in SUBTYPES:
        mask = neg & (kinds == kind)
        out[f"acc_{kind}"] = float((pred[mask] == 0).mean()) if mask.any() else float("nan")
        out[f"n_{kind}"] = int(mask.sum())
    out["n"] = int(len(y_true))
    if logits is not None:
        out["loss"] = float(
            nn.functional.binary_cross_entropy_with_logits(
                torch.from_numpy(np.asarray(logits, dtype=np.float32)),
                torch.from_numpy(y_true.astype(np.float32)),
            ).item()
        )
    return out


@torch.no_grad()
def predict_logits(model: nn.Module, inputs: torch.Tensor, device, batch_size: int = 256) -> np.ndarray:
    """Eval-mode logits by slicing a tensor: no DataLoader, no RNG consumed."""
    model.eval()
    out = []
    for start in range(0, len(inputs), batch_size):
        out.append(model(inputs[start : start + batch_size].to(device)).detach().cpu())
    return torch.cat(out).numpy().astype(np.float64)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


# ------------------------------------------------------------------------- run


class Split:
    """Pre-encoded tensors, labels and subtype for one split and length."""

    def __init__(self, records, length: int, split: str) -> None:
        forward, reverse, labels, ids = split_tensors(records, length, split)
        lookup = {r.record_id: r for r in records}
        self.forward, self.reverse = forward, reverse
        self.labels = labels.numpy().astype(int)
        self.record_ids = list(ids)
        self.kinds = np.array(
            [
                "positive" if lookup[i].label == 1
                else lookup[i].generation.get("negative_kind", "unknown")
                for i in ids
            ]
        )


def run_one(
    *,
    records,
    architecture: str,
    length: int,
    model_name: str,
    seed: int,
    config: dict[str, Any],
    device: torch.device,
    work_dir: Path,
    results_dir: Path,
    verbose: bool = True,
) -> dict[str, Any]:
    spec = config["architectures"][architecture]
    cnn_config = DilatedCNNConfig.from_dict(spec)
    assert cnn_config.receptive_field == spec["expected_receptive_field"]
    tr = config["training"]
    rc_augment = model_name == "rc_augmented"
    train_config = TrainConfig(
        epochs=int(tr["epochs"]),
        batch_size=int(tr["batch_size"]),
        learning_rate=float(tr["learning_rate"]),
        weight_decay=float(tr["weight_decay"]),
        patience=int(tr["epochs"]) + 1,  # unused here; recorded for clarity
        seed=seed,
        rc_augment=rc_augment,
        monitor="roc_auc",
        threshold=float(tr["threshold"]),
    )
    rid = run_id(architecture, length, model_name, seed)
    threshold = train_config.threshold

    # Exactly Step 6A's loader construction (strandxai.nn.experiment.run_single).
    loaders = build_dataloaders(
        records, length, batch_size=train_config.batch_size, rc_augment=rc_augment, seed=seed
    )
    val_dataset = loaders["val"].dataset
    lookup = {r.record_id: r for r in records}
    val_kinds_by_index = np.array(
        [
            "positive" if lookup[i].label == 1
            else lookup[i].generation.get("negative_kind", "unknown")
            for i in val_dataset.record_ids
        ]
    )
    val_labels_by_index = val_dataset.labels.astype(int)
    train_split = Split(records, length, "train")
    test_split = Split(records, length, "test")

    # Original Step 6A checkpoint, for the replay check.
    orig_path = original_checkpoint(architecture, length, model_name, seed)
    orig_payload = None
    if orig_path.exists():
        orig_payload = torch.load(orig_path, map_location="cpu", weights_only=False)
    replay_epoch = int(orig_payload["best_epoch"]) if orig_payload else None

    val_prob_history: list[np.ndarray] = []

    def epoch_metrics(model, val, val_prob, val_index):
        # Validation: same per-record definitions as the test endpoints.
        kinds = val_kinds_by_index[val_index]
        labels = val_labels_by_index[val_index]
        order = np.argsort(val_index)
        val_prob_history.append(np.asarray(val_prob, dtype=np.float32)[order])
        v = full_metrics(labels, val_prob, kinds, threshold)
        row = {f"val_{k}": v[k] for k in (
            "auprc", "balanced_accuracy", "positive_accuracy",
            "acc_a_only", "acc_b_only", "acc_bad_spacing",
        )}
        # Training set in eval mode, unaugmented forward strand: does the model
        # *fit* the spacing rule on the data it is trained on?
        logits = predict_logits(model, train_split.forward, device)
        t = full_metrics(train_split.labels, _sigmoid(logits), train_split.kinds, threshold, logits)
        row.update({f"train_eval_{k}": t[k] for k in (
            "loss", "accuracy", "positive_accuracy", "acc_a_only", "acc_b_only", "acc_bad_spacing",
        )})
        return row

    if verbose:
        print(f"[6a-fixed] {rid}  RF={cnn_config.receptive_field}bp  replay_epoch={replay_epoch}", flush=True)

    snapshot_epochs = set(config["checkpoint_epochs"])
    if replay_epoch:
        snapshot_epochs.add(replay_epoch)
    outcome = train_fixed_epochs(
        loaders,
        lambda: build_dilated_model(cnn_config),
        train_config,
        device,
        snapshot_epochs=snapshot_epochs,
        epoch_metrics=epoch_metrics,
        verbose=verbose,
    )
    final_state = {k: v.detach().cpu() for k, v in outcome["model"].state_dict().items()}
    eval_model = copy.deepcopy(outcome["model"]).to(device)

    # Score each pre-specified checkpoint epoch on the test split. No selection
    # happens here or anywhere downstream: epoch 60 is the primary endpoint by
    # pre-specification; earlier epochs are descriptive only.
    ckpt_dir = work_dir / "checkpoints" / architecture
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pred_arrays: dict[str, np.ndarray] = {
        "test_record_ids": np.array(test_split.record_ids),
        "test_labels": test_split.labels,
        "test_kinds": test_split.kinds,
        "val_record_ids": np.array(val_dataset.record_ids),
        "val_labels": val_labels_by_index,
        "val_kinds": val_kinds_by_index,
        "val_prob_by_epoch": np.stack(val_prob_history),
    }
    checkpoints: dict[str, Any] = {}
    test_metrics: dict[str, Any] = {}
    for epoch in sorted(config["checkpoint_epochs"]):
        state = outcome["snapshots"][epoch]
        path = ckpt_dir / f"{rid}_ep{epoch:02d}.pt"
        torch.save(
            {
                "state_dict": state,
                "cnn_config": cnn_config.to_dict(),
                "architecture": architecture,
                "train_config": train_config.to_dict(),
                "length": length, "model": model_name, "seed": seed, "epoch": epoch,
                "optimizer_updates": outcome["history"][epoch - 1]["optimizer_updates"],
                "selection": "fixed epoch (no early stopping, no best restoration)",
            },
            path,
        )
        checkpoints[str(epoch)] = {"path": str(path), "sha256": sha256_file(path),
                                   "state_fingerprint": state_fingerprint(state)}
        eval_model.load_state_dict(state)
        lf = predict_logits(eval_model, test_split.forward, device)
        lr = predict_logits(eval_model, test_split.reverse, device)
        pf, pr = _sigmoid(lf), _sigmoid(lr)
        test_metrics[str(epoch)] = {
            "forward": full_metrics(test_split.labels, pf, test_split.kinds, threshold, lf),
            "reverse": full_metrics(test_split.labels, pr, test_split.kinds, threshold, lr),
            "rc_agreement_rate": float(np.mean((pf >= threshold) == (pr >= threshold))),
        }
        pred_arrays[f"test_prob_forward_ep{epoch:02d}"] = pf.astype(np.float32)
        pred_arrays[f"test_prob_reverse_ep{epoch:02d}"] = pr.astype(np.float32)

    # The epoch-60 snapshot must be the live final weights (nothing restored).
    final_epoch = int(config["primary_epoch"])
    assert state_fingerprint(outcome["snapshots"][final_epoch]) == state_fingerprint(final_state), \
        "epoch-60 snapshot differs from the final weights"

    # Replay check: at the original best epoch, this run should hold the very
    # weights Step 6A saved, if the trajectory is reproduced.
    replay: dict[str, Any] = {"available": orig_payload is not None}
    if orig_payload is not None:
        snap = outcome["snapshots"][replay_epoch]
        orig = orig_payload["state_dict"]
        diffs = [
            float((snap[k].double() - orig[k].double()).abs().max())
            for k in orig if torch.is_floating_point(orig[k])
        ]
        eval_model.load_state_dict(snap)
        p_new = _sigmoid(predict_logits(eval_model, test_split.forward, device))
        eval_model.load_state_dict(orig)
        p_old = _sigmoid(predict_logits(eval_model, test_split.forward, device))
        replay.update(
            {
                "original_checkpoint": str(orig_path),
                "original_sha256": sha256_file(orig_path),
                "original_best_epoch": replay_epoch,
                "max_abs_weight_diff": max(diffs),
                "bitwise_identical": state_fingerprint(snap) == state_fingerprint(orig),
                "max_abs_test_prob_diff": float(np.abs(p_new - p_old).max()),
                "test_decision_agreement": float(np.mean((p_new >= threshold) == (p_old >= threshold))),
                "original_test_accuracy": float(np.mean((p_old >= threshold) == test_split.labels)),
                "replayed_test_accuracy": float(np.mean((p_new >= threshold) == test_split.labels)),
            }
        )

    record = {
        "status": "complete",
        "run_id": rid,
        "architecture": architecture,
        "receptive_field": cnn_config.receptive_field,
        "length": length,
        "model": model_name,
        "seed": seed,
        "config_hash": config_hash(config),
        "train_config": train_config.to_dict(),
        "early_stopping": False,
        "n_parameters": outcome["n_parameters"],
        "epochs_run": outcome["epochs_run"],
        "n_updates": outcome["n_updates"],
        "updates_per_epoch": outcome["updates_per_epoch"],
        "n_train": len(loaders["train"].dataset),
        "train_seconds": outcome["train_seconds"],
        "initial_fingerprint": outcome["initial_fingerprint"],
        "batch_order_digests": outcome["batch_order_digests"],
        "batch_input_digests": outcome["batch_input_digests"],
        "history": outcome["history"],
        "test": test_metrics,
        "checkpoints": checkpoints,
        "replay": replay,
        "environment": environment_info(device),
        "git": git_state(),
    }
    (results_dir / "predictions").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(results_dir / "predictions" / f"{rid}.npz", **pred_arrays)
    _atomic_json(results_dir / "runs" / f"{rid}.json", record)
    if verbose:
        f60 = test_metrics[str(final_epoch)]["forward"]
        print(
            f"[6a-fixed] {rid} done: {outcome['n_updates']} updates, {outcome['train_seconds']}s; "
            f"test@{final_epoch} acc {f60['accuracy']:.4f} bad_spacing {f60['acc_bad_spacing']:.4f}; "
            f"replay max|dw| {replay.get('max_abs_weight_diff')}",
            flush=True,
        )
    return record


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=1, default=float) + "\n")
    os.replace(tmp, path)


def planned_runs(config: dict[str, Any]) -> list[tuple[str, int, str, int]]:
    """Pair-major order: B then C for each (length, augmentation, seed)."""
    return [
        (arch, length, model, seed)
        for length in config["lengths"]
        for model in config["models"]
        for seed in config["seeds"]
        for arch in ARCHITECTURES
    ]


def run_grid(
    config: dict[str, Any],
    *,
    results_dir: Path,
    work_dir: Path,
    device: str = "auto",
    only: list[str] | None = None,
    force: bool = False,
    verbose: bool = True,
) -> list[str]:
    device_obj = resolve_device(device)
    records = load_records(data_dir_for(config["benchmark"]))
    leakage = validate_splits(records)
    if verbose:
        print(f"[6a-fixed] device {device_obj}; {leakage['n_records']} records; "
              f"config {config_hash(config)}", flush=True)
    done = []
    for arch, length, model, seed in planned_runs(config):
        rid = run_id(arch, length, model, seed)
        if only and not any(tag in rid for tag in only):
            continue
        out = results_dir / "runs" / f"{rid}.json"
        if out.exists() and not force:
            prev = json.loads(out.read_text())
            if prev.get("status") == "complete" and prev.get("config_hash") == config_hash(config):
                if verbose:
                    print(f"[6a-fixed] {rid}: complete, skipping (resume)", flush=True)
                done.append(rid)
                continue
        run_one(
            records=records, architecture=arch, length=length, model_name=model, seed=seed,
            config=config, device=device_obj, work_dir=work_dir, results_dir=results_dir,
            verbose=verbose,
        )
        done.append(rid)
    return done
