"""Step 5 pipeline: two benchmarks, end to end.

For each of V2-A and V2-B this runs the whole stack on the *new* data —
training, attribution, the controlled explanation-quality ladder, and
perturbation-based faithfulness — by pointing the existing Step 2/3/4 modules
at the new dataset, checkpoints and attribution arrays. Nothing from Steps 1–4
is modified; those artifacts stay on disk exactly as published.

The scientific point of the step is the comparison, so every stage records the
same quantities the v1 pipeline recorded, and the report puts them side by side.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from strandxai.data.synthetic_v2 import motif_masks
from strandxai.nn.cnn import CNNConfig
from strandxai.nn.dataset import load_records
from strandxai.nn.experiment import REPO_ROOT
from strandxai.nn.experiment import run_experiment as run_training
from strandxai.nn.train import TrainConfig
from strandxai.xai.experiment import run_experiment as run_attribution
from strandxai.xai.quality_controls import build_control_ladder, control_attributions
from strandxai.faithfulness.experiment import run_experiment as run_faithfulness

__all__ = ["BENCHMARKS", "data_dir_for", "run_benchmark", "work_dir_for"]

BENCHMARKS = ("v2a", "v2b")


def _work_root() -> Path:
    work = os.environ.get("WORK")
    return Path(work) / "strandxai" if work else REPO_ROOT


def data_dir_for(benchmark: str) -> Path:
    return _work_root() / "data" / benchmark


def work_dir_for(benchmark: str) -> Path:
    return _work_root() / "outputs" / "step_05" / benchmark


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _evidence_masks(records, order: list[str]) -> np.ndarray:
    """Combined evidence masks in the checkpoint's record order."""
    lookup = {r.record_id: r for r in records}
    return np.stack([motif_masks(lookup[rid])["combined"] for rid in order])


def _quality_maps(
    benchmark: str,
    attribution_dir: Path,
    records,
    config: dict[str, Any],
) -> tuple[dict[str, dict[str, np.ndarray]], list[dict[str, Any]]]:
    """Build the known-quality explanation ladder for every checkpoint."""
    k = int(config["top_k"])
    seed = int(config["quality_control_seed"])
    extra: dict[str, dict[str, np.ndarray]] = {}
    ladder_rows: list[dict[str, Any]] = []

    for path in sorted(attribution_dir.glob("*.npz")):
        key = path.stem
        arrays = np.load(path, allow_pickle=True)
        order = [str(r) for r in arrays["record_ids"]]
        masks = _evidence_masks(records, order)
        length = masks.shape[1]
        # Evidence width: V2-A has one 8 bp span, V2-B two.
        positives = masks.sum(axis=1)
        n_evidence = int(np.median(positives[positives > 0])) if (positives > 0).any() else 8
        span_width = 8
        ladder = build_control_ladder(
            length=length, n_evidence=n_evidence, span_width=span_width, k=k
        )
        extra[key] = control_attributions(ladder, masks, k=k, seed=seed)
        for control in ladder:
            ladder_rows.append(
                {
                    "benchmark": benchmark,
                    "checkpoint": key,
                    "control": control.name,
                    "mechanism": control.mechanism,
                    "parameter": control.parameter,
                    "expected_precision_at_k": control.expected_precision,
                    "expectation_is_exact": control.exact,
                    "n_evidence": n_evidence,
                    "length_bp": length,
                }
            )
    return extra, ladder_rows


def run_benchmark(
    benchmark: str,
    configs: dict[str, Any],
    *,
    device: str = "auto",
    stages: tuple[str, ...] = ("train", "attribute", "faithfulness"),
    verbose: bool = True,
) -> dict[str, Any]:
    """Run the full stack for one benchmark condition."""
    started = time.time()
    data_dir = data_dir_for(benchmark)
    work_dir = work_dir_for(benchmark)
    checkpoint_dir = work_dir / "checkpoints"
    attribution_dir = work_dir / "attributions"
    for directory in (checkpoint_dir, attribution_dir):
        directory.mkdir(parents=True, exist_ok=True)

    out: dict[str, Any] = {"benchmark": benchmark, "data_dir": str(data_dir)}
    records = load_records(data_dir)
    out["n_records"] = len(records)

    # ---------------------------------------------------------------- train
    cnn_cfg = configs["cnn"]
    manifest_path = work_dir / "checkpoint_manifest.json"
    if "train" in stages:
        if verbose:
            print(f"[step05:{benchmark}] training CNNs ...", flush=True)
        training = run_training(
            lengths=tuple(cnn_cfg["lengths"]),
            models=tuple(cnn_cfg["models"]),
            seeds=tuple(cnn_cfg["seeds"]),
            cnn_config=CNNConfig.from_dict(cnn_cfg["model"]),
            train_config=TrainConfig.from_dict(cnn_cfg["training"]),
            data_dir=data_dir,
            device_name=device,
            checkpoint_dir=checkpoint_dir,
            verbose=verbose,
        )
        from strandxai.nn.report import write_all as write_training_report

        training_out = work_dir / "training"
        written = write_training_report(training, training_out)
        # The faithfulness and attribution stages locate checkpoints through a
        # manifest, so publish one in the same shape Step 2 produced.
        manifest = json.loads((training_out / "checkpoint_manifest.json").read_text())
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        out["training"] = {
            "summary": training["summary"],
            "environment": training["environment"],
            "leakage_check": training["leakage_check"],
            "results": [
                {k: v for k, v in r.items() if k != "history"} for r in training["results"]
            ],
            "report_files": {k: str(v) for k, v in written.items()},
        }

    # ------------------------------------------------------------ attribute
    xai_cfg = dict(configs["xai"])
    attribution_summary = attribution_dir.parent / "xai_summary.json"
    if "attribute" in stages:
        if verbose:
            print(f"[step05:{benchmark}] attribution ...", flush=True)
        attribution = run_attribution(
            xai_cfg,
            device=device,
            manifest_path=manifest_path,
            array_dir=attribution_dir,
            data_dir=data_dir,
            verbose=verbose,
        )
        attribution_summary.write_text(
            json.dumps(
                {
                    "array_manifest": attribution["array_manifest"],
                    "sampling": attribution["sampling"],
                    "random_reference": attribution["random_reference"],
                    "method_availability": attribution["method_availability"],
                },
                indent=2,
                default=float,
            )
            + "\n"
        )
        out["attribution"] = {
            "localization": attribution["localization"],
            "consistency": attribution["consistency"],
            "sampling": attribution["sampling"],
            "random_reference": attribution["random_reference"],
            "method_availability": attribution["method_availability"],
            "array_manifest": attribution["array_manifest"],
        }

    # --------------------------------------------------------- faithfulness
    if "faithfulness" in stages:
        if verbose:
            print(f"[step05:{benchmark}] quality ladder + faithfulness ...", flush=True)
        faith_cfg = dict(configs["faithfulness"])
        extra_maps, ladder_rows = _quality_maps(
            benchmark, attribution_dir, records, faith_cfg
        )
        out["quality_ladder"] = ladder_rows
        faithfulness = run_faithfulness(
            faith_cfg,
            device=device,
            array_dir=work_dir / "faithfulness",
            manifest_path=manifest_path,
            attribution_dir=attribution_dir,
            attribution_summary_path=attribution_summary,
            data_dir=data_dir,
            extra_maps=extra_maps,
            verbose=verbose,
        )
        out["faithfulness"] = {
            "rows": faithfulness["faithfulness"],
            "validity": faithfulness["validity"],
            "interventions": faithfulness["interventions"],
            "curve_array": faithfulness["curve_array"],
            "environment": faithfulness["environment"],
        }

    out["artifacts"] = {
        "checkpoint_manifest": str(manifest_path),
        "attribution_dir": str(attribution_dir),
        "checksums": {
            p.name: _sha256(p)
            for p in sorted(attribution_dir.glob("*.npz"))
        },
    }
    out["runtime_seconds"] = round(time.time() - started, 1)
    return out
