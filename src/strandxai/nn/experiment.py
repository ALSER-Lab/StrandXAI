"""Step 2 experiment runner: Model A vs Model B, per length, across seeds.

Model A (standard) and Model B (RC-augmented) share architecture, splits and
seeds; they differ only in whether training sequences are randomly replaced by
their reverse complement. Both are evaluated on the *same* unaugmented test
split, in forward and reverse orientation.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from strandxai.data.io import write_json
from strandxai.nn.cnn import CNNConfig
from strandxai.nn.dataset import (
    build_dataloaders,
    load_records,
    split_tensors,
    validate_splits,
)
from strandxai.nn.rocm_compat import workaround_state
from strandxai.nn.metrics import (
    aggregate,
    classification_metrics,
    rc_consistency_metrics,
)
from strandxai.nn.train import TrainConfig, predict, resolve_device, train_model

REPO_ROOT = Path(__file__).resolve().parents[3]

MODEL_A = "standard"
MODEL_B = "rc_augmented"
MODEL_LABELS = {MODEL_A: "Model A (standard)", MODEL_B: "Model B (RC-augmented)"}


def default_checkpoint_dir() -> Path:
    """Checkpoints are bulk artifacts: they belong on $WORK, not in git."""
    work = os.environ.get("WORK")
    base = Path(work) / "strandxai" / "outputs" if work else REPO_ROOT / "outputs"
    return base / "step_02" / "checkpoints"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def environment_info(device: torch.device) -> dict[str, Any]:
    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": str(device),
        "hostname": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_partition": os.environ.get("SLURM_JOB_PARTITION"),
        "hip_version": getattr(torch.version, "hip", None),
        "cuda_version": getattr(torch.version, "cuda", None),
        "rocm_blas_workaround": workaround_state(),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_count"] = torch.cuda.device_count()
    return info


@dataclass
class RunResult:
    length: int
    model: str
    seed: int
    metrics_forward: dict[str, Any]
    metrics_reverse: dict[str, Any]
    rc_consistency: dict[str, Any]
    history: list[dict[str, float]]
    best_epoch: int
    epochs_run: int
    train_seconds: float
    n_parameters: int
    checkpoint: str | None
    checkpoint_sha256: str | None

    def to_dict(self) -> dict[str, Any]:
        payload = self.__dict__.copy()
        return payload


def run_single(
    records,
    length: int,
    model_name: str,
    seed: int,
    cnn_config: CNNConfig,
    train_config: TrainConfig,
    device: torch.device,
    checkpoint_dir: Path | None,
    *,
    verbose: bool = True,
    model_factory=None,
    architecture: str = "cnn_step02",
) -> RunResult:
    """Train and evaluate one (length, model, seed) combination."""
    rc_augment = model_name == MODEL_B
    config = TrainConfig.from_dict(
        {**train_config.to_dict(), "seed": seed, "rc_augment": rc_augment}
    )
    loaders = build_dataloaders(
        records,
        length,
        batch_size=config.batch_size,
        rc_augment=rc_augment,
        seed=seed,
    )
    if verbose:
        print(
            f"[step02] {length}bp  {MODEL_LABELS[model_name]}  seed {seed}",
            flush=True,
        )
    outcome = train_model(
        loaders, cnn_config, config, device, verbose=verbose,
        model_factory=model_factory,
    )
    model = outcome["model"]

    forward, reverse, labels, record_ids = split_tensors(records, length)
    prob_forward = predict(model, forward, device)
    prob_reverse = predict(model, reverse, device)
    y_true = labels.numpy()

    checkpoint_path = None
    checksum = None
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = checkpoint_dir / f"L{length}_{model_name}_seed{seed}.pt"
        torch.save(
            {
                "state_dict": outcome["state_dict"],
                "cnn_config": cnn_config.to_dict(),
                "architecture": architecture,
                "train_config": config.to_dict(),
                "length": length,
                "model": model_name,
                "seed": seed,
                "best_epoch": outcome["best_epoch"],
            },
            checkpoint_path,
        )
        checksum = sha256_file(checkpoint_path)

    return RunResult(
        length=length,
        model=model_name,
        seed=seed,
        metrics_forward=classification_metrics(y_true, prob_forward, config.threshold),
        metrics_reverse=classification_metrics(y_true, prob_reverse, config.threshold),
        rc_consistency=rc_consistency_metrics(
            y_true, prob_forward, prob_reverse, config.threshold
        ),
        history=outcome["history"],
        best_epoch=outcome["best_epoch"],
        epochs_run=outcome["epochs_run"],
        train_seconds=outcome["train_seconds"],
        n_parameters=outcome["n_parameters"],
        checkpoint=str(checkpoint_path) if checkpoint_path else None,
        checkpoint_sha256=checksum,
    )


def summarize_runs(results: list[RunResult]) -> dict[str, Any]:
    """Aggregate per (length, model) across seeds as mean and std."""
    summary: dict[str, Any] = {}
    for length in sorted({r.length for r in results}):
        for model_name in (MODEL_A, MODEL_B):
            subset = [r for r in results if r.length == length and r.model == model_name]
            if not subset:
                continue
            key = f"L{length}/{model_name}"
            summary[key] = {
                "length": length,
                "model": model_name,
                "n_seeds": len(subset),
                "seeds": sorted(r.seed for r in subset),
                "forward": {
                    metric: aggregate([r.metrics_forward[metric] for r in subset])
                    for metric in (
                        "accuracy",
                        "precision",
                        "recall",
                        "macro_f1",
                        "roc_auc",
                    )
                },
                "reverse": {
                    metric: aggregate([r.metrics_reverse[metric] for r in subset])
                    for metric in (
                        "accuracy",
                        "precision",
                        "recall",
                        "macro_f1",
                        "roc_auc",
                    )
                },
                "rc_consistency": {
                    metric: aggregate([r.rc_consistency[metric] for r in subset])
                    for metric in (
                        "agreement_rate",
                        "flip_fraction",
                        "mean_abs_prob_diff",
                        "median_abs_prob_diff",
                        "max_abs_prob_diff",
                        "prob_correlation",
                        "accuracy_forward",
                        "accuracy_reverse",
                        "accuracy_drop",
                    )
                },
                "best_epoch": aggregate([float(r.best_epoch) for r in subset]),
                "train_seconds": aggregate([r.train_seconds for r in subset]),
                "n_parameters": subset[0].n_parameters,
            }
    return summary


def run_experiment(
    *,
    lengths: tuple[int, ...],
    models: tuple[str, ...],
    seeds: tuple[int, ...],
    cnn_config: CNNConfig,
    train_config: TrainConfig,
    data_dir: Path | None = None,
    device_name: str = "auto",
    checkpoint_dir: Path | None = None,
    verbose: bool = True,
    model_factory=None,
    architecture: str = "cnn_step02",
) -> dict[str, Any]:
    """Run the full Step 2 grid and return everything needed for the report."""
    device = resolve_device(device_name)
    records = load_records(data_dir)
    leakage = validate_splits(records)
    if verbose:
        print(f"[step02] device: {device}", flush=True)
        print(
            f"[step02] loaded {leakage['n_records']} records in "
            f"{leakage['n_pairs']} pairs; split guarantees re-verified",
            flush=True,
        )

    results = [
        run_single(
            records,
            length,
            model_name,
            seed,
            cnn_config,
            train_config,
            device,
            checkpoint_dir,
            model_factory=model_factory,
            architecture=architecture,
            verbose=verbose,
        )
        for length in lengths
        for model_name in models
        for seed in seeds
    ]

    return {
        "results": [r.to_dict() for r in results],
        "summary": summarize_runs(results),
        "environment": environment_info(device),
        "leakage_check": leakage,
        "config": {
            "lengths": list(lengths),
            "models": list(models),
            "seeds": list(seeds),
            "cnn": cnn_config.to_dict(),
            "architecture": architecture,
            "training": train_config.to_dict(),
        },
        "_result_objects": results,
    }
