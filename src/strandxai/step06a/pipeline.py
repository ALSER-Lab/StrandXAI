"""Step 6A: does receptive field explain V2-B, or do the evaluators?

Trains two new architectures on the *same* V2-B data and splits Step 5 used,
reuses Step 5's CNN results rather than retraining them, and re-runs the
Step 3–5 analysis stack on the result. Nothing from Steps 1–5 is modified.

The experimental contrast is deliberately narrow: B and C differ only in
dilation, so they carry identical parameter counts and any gap between them is
attributable to receptive field rather than capacity.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from strandxai.data.synthetic_v2 import motif_masks
from strandxai.nn.dataset import encode_one_hot, load_records
from strandxai.nn.dilated import DilatedCNNConfig, build_dilated_model
from strandxai.nn.experiment import REPO_ROOT
from strandxai.nn.experiment import run_experiment as run_training
from strandxai.nn.train import TrainConfig, resolve_device
from strandxai.step05.pipeline import data_dir_for
from strandxai.step06a.counterfactuals import (
    CONDITIONS,
    build_counterfactuals,
    factorial_effects,
)
from strandxai.xai.experiment import run_experiment as run_attribution
from strandxai.xai.models import load_manifest, load_model
from strandxai.xai.quality_controls import build_control_ladder, control_attributions
from strandxai.faithfulness.experiment import run_experiment as run_faithfulness

__all__ = ["ARCHITECTURES", "run_architecture", "run_counterfactuals", "work_dir_for"]

ARCHITECTURES = ("B_undilated", "C_dilated")


def _work_root() -> Path:
    work = os.environ.get("WORK")
    return Path(work) / "strandxai" if work else REPO_ROOT


def work_dir_for(architecture: str) -> Path:
    return _work_root() / "outputs" / "step_06a" / architecture


def _factory(config: DilatedCNNConfig):
    """Model builder that ignores the plain CNNConfig the trainer passes in."""

    def build(_ignored):
        return build_dilated_model(config)

    return build


def _responses(model, x: np.ndarray, device, batch_size: int = 512):
    out = []
    with torch.no_grad():
        tensor = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        for start in range(0, len(tensor), batch_size):
            logits = model(tensor[start : start + batch_size].to(device))
            out.append((logits.squeeze(-1) if logits.dim() > 1 else logits).cpu())
    logits = torch.cat(out).numpy().astype(np.float64)
    return logits, 1.0 / (1.0 + np.exp(-logits))


def run_counterfactuals(
    manifest_path: Path,
    architecture: str,
    config: dict[str, Any],
    *,
    device,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Section 6: the factorial motif-interaction intervention."""
    settings = config["counterfactuals"]
    records = load_records(data_dir_for(config["benchmark"]))
    by_length: dict[int, list] = {}
    for record in records:
        if record.split == "test" and record.label == 1:
            by_length.setdefault(record.length, []).append(record)
    for rows in by_length.values():
        rows.sort(key=lambda r: r.record_id)

    motif_a = records[0].generation["motif_a"]
    motif_b = records[0].generation["motif_b"]
    gap_range = tuple(records[0].generation["gap_range"])

    rows_out: list[dict[str, Any]] = []
    for entry in load_manifest(manifest_path):
        model = load_model(entry, device)
        subset = by_length[entry.length_bp][: int(settings["n_per_config"])]
        rng = np.random.default_rng([606, entry.length_bp, entry.seed])

        built = {r.record_id: build_counterfactuals(
            r, motif_a=motif_a, motif_b=motif_b, gap_range=gap_range, rng=rng
        ) for r in subset}

        # Score every condition in one batch per condition.
        per_condition: dict[str, dict[str, float]] = {}
        for condition in CONDITIONS:
            usable = [
                (rid, cf) for rid, cfs in built.items()
                for cf in cfs if cf.condition == condition and cf.valid
            ]
            if not usable:
                continue
            one_hot = encode_one_hot(
                [cf.sequence for _, cf in usable], entry.length_bp
            ).numpy()
            logits, probs = _responses(model, one_hot, device)
            for (rid, cf), logit, prob in zip(usable, logits, probs):
                per_condition.setdefault(rid, {})[condition] = float(logit)
                rows_out.append(
                    {
                        "architecture": architecture,
                        "length_bp": entry.length_bp,
                        "model": entry.model,
                        "seed": entry.seed,
                        "record_id": rid,
                        "condition": condition,
                        "logit": float(logit),
                        "probability": float(prob),
                        "predicted_positive": bool(prob >= 0.5),
                        "expected_label": cf.expected_label,
                        "motif_a_present": cf.motif_a_present,
                        "motif_b_present": cf.motif_b_present,
                        "gap": cf.gap,
                        "composition_preserved": cf.composition_preserved,
                    }
                )
        # Factorial decomposition, one row per sequence.
        for rid, responses in per_condition.items():
            if not all(c in responses for c in CONDITIONS):
                continue
            rows_out.append(
                {
                    "architecture": architecture,
                    "length_bp": entry.length_bp,
                    "model": entry.model,
                    "seed": entry.seed,
                    "record_id": rid,
                    "condition": "FACTORIAL",
                    **factorial_effects(responses),
                }
            )
        if verbose:
            print(f"[step06a] counterfactuals {entry.key}: {len(per_condition)} sequences")
    return rows_out


def negative_subtype_analysis(
    manifest_path: Path, architecture: str, config: dict[str, Any], *, device
) -> list[dict[str, Any]]:
    """Section 5: accuracy split by why a negative is negative.

    A model that merely detects motif presence should do well on ``a_only`` and
    ``b_only`` and badly on ``bad_spacing``, where both motifs are present and
    only the relationship is wrong. The subtype split makes that visible where
    aggregate accuracy hides it.
    """
    records = load_records(data_dir_for(config["benchmark"]))
    lookup = {r.record_id: r for r in records}
    rows: list[dict[str, Any]] = []
    for entry in load_manifest(manifest_path):
        model = load_model(entry, device)
        test = [
            r for r in records
            if r.split == "test" and r.length == entry.length_bp
        ]
        one_hot = encode_one_hot([r.sequence for r in test], entry.length_bp).numpy()
        _, probs = _responses(model, one_hot, device)
        groups: dict[str, list[tuple[int, float]]] = {}
        for record, prob in zip(test, probs):
            kind = (
                "positive" if record.label == 1
                else record.generation.get("negative_kind", "unknown")
            )
            groups.setdefault(kind, []).append((record.label, float(prob)))
        for kind, pairs in groups.items():
            labels = np.array([p[0] for p in pairs])
            predictions = np.array([p[1] >= 0.5 for p in pairs]).astype(int)
            rows.append(
                {
                    "architecture": architecture,
                    "length_bp": entry.length_bp,
                    "model": entry.model,
                    "seed": entry.seed,
                    "negative_kind": kind,
                    "n": len(pairs),
                    "accuracy": float((predictions == labels).mean()),
                    "mean_probability": float(np.mean([p[1] for p in pairs])),
                }
            )
    return rows


def run_architecture(
    architecture: str,
    config: dict[str, Any],
    *,
    device: str = "auto",
    stages: tuple[str, ...] = ("train", "counterfactuals", "attribute", "faithfulness"),
    verbose: bool = True,
    work_dir: Path | str | None = None,
) -> dict[str, Any]:
    """``work_dir`` scopes outputs per run.

    Without it the directory is keyed on the architecture alone, so a later
    step reusing the same architecture on different data would read the
    earlier step's stale attribution arrays.
    """
    started = time.time()
    device_obj = resolve_device(device) if isinstance(device, str) else device
    spec = config["architectures"][architecture]
    cnn_config = DilatedCNNConfig.from_dict(spec)
    work_dir = Path(work_dir) if work_dir else work_dir_for(architecture)
    checkpoint_dir = work_dir / "checkpoints"
    attribution_dir = work_dir / "attributions"
    for directory in (checkpoint_dir, attribution_dir):
        directory.mkdir(parents=True, exist_ok=True)
    manifest_path = work_dir / "checkpoint_manifest.json"
    data_dir = data_dir_for(config["benchmark"])

    out: dict[str, Any] = {
        "architecture": architecture,
        "receptive_field": cnn_config.receptive_field,
        "n_parameters": build_dilated_model(cnn_config).n_parameters(),
        "config": cnn_config.to_dict(),
    }

    if "train" in stages:
        if verbose:
            print(f"[step06a] training {architecture} (RF={cnn_config.receptive_field} bp) ...", flush=True)
        if device_obj.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        training = run_training(
            lengths=tuple(config["lengths"]),
            models=tuple(config["models"]),
            seeds=tuple(config["seeds"]),
            cnn_config=cnn_config,
            train_config=TrainConfig.from_dict(config["training"]),
            data_dir=data_dir,
            device_name=device,
            checkpoint_dir=checkpoint_dir,
            verbose=verbose,
            model_factory=_factory(cnn_config),
            architecture="dilated" if architecture.startswith("C") else "undilated_control",
        )
        from strandxai.nn.report import write_all as write_training_report

        written = write_training_report(training, work_dir / "training")
        manifest = json.loads((work_dir / "training" / "checkpoint_manifest.json").read_text())
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        out["training"] = {
            "results": [
                {k: v for k, v in r.items() if k != "history"} for r in training["results"]
            ],
            "environment": training["environment"],
            "leakage_check": training["leakage_check"],
        }
        out["peak_gpu_memory_bytes"] = (
            int(torch.cuda.max_memory_allocated()) if device_obj.type == "cuda" else None
        )
        out["training_seconds"] = round(time.time() - started, 1)

    if "counterfactuals" in stages:
        out["negative_subtypes"] = negative_subtype_analysis(
            manifest_path, architecture, config, device=device_obj
        )
        out["counterfactuals"] = run_counterfactuals(
            manifest_path, architecture, config, device=device_obj, verbose=verbose
        )

    attribution_summary = work_dir / "xai_summary.json"
    if "attribute" in stages:
        if verbose:
            print(f"[step06a] attribution {architecture} ...", flush=True)
        attribution = run_attribution(
            config["xai"], device=device, manifest_path=manifest_path,
            array_dir=attribution_dir, data_dir=data_dir, verbose=False,
        )
        attribution_summary.write_text(
            json.dumps(
                {"array_manifest": attribution["array_manifest"],
                 "sampling": attribution["sampling"],
                 "random_reference": attribution["random_reference"],
                 "method_availability": attribution["method_availability"]},
                indent=2, default=float,
            ) + "\n"
        )
        out["attribution"] = {
            "localization": attribution["localization"],
            "consistency": attribution["consistency"],
            "random_reference": attribution["random_reference"],
        }
        # Per-motif attribution mass, which the combined mask hides.
        out["per_motif"] = _per_motif_mass(attribution_dir, data_dir, architecture)

    if "faithfulness" in stages:
        if verbose:
            print(f"[step06a] faithfulness {architecture} ...", flush=True)
        faith_cfg = dict(config["faithfulness"])
        records = load_records(data_dir)
        extra_maps, ladder = _quality_maps(attribution_dir, records, faith_cfg)
        out["quality_ladder"] = ladder
        faithfulness = run_faithfulness(
            faith_cfg, device=device, array_dir=work_dir / "faithfulness",
            manifest_path=manifest_path, attribution_dir=attribution_dir,
            attribution_summary_path=attribution_summary, data_dir=data_dir,
            extra_maps=extra_maps, verbose=False,
        )
        out["faithfulness"] = {
            "rows": faithfulness["faithfulness"],
            "curve_array": faithfulness["curve_array"],
            "environment": faithfulness["environment"],
        }

    out["artifacts"] = {
        "checkpoint_manifest": str(manifest_path),
        "attribution_checksums": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(attribution_dir.glob("*.npz"))
        },
    }
    out["runtime_seconds"] = round(time.time() - started, 1)
    return out


def _per_motif_mass(attribution_dir: Path, data_dir: Path, architecture: str):
    """Attribution mass inside motif A, inside motif B, and combined.

    A high *combined* score can come from loading all the mass onto one motif.
    Splitting it is the only way to see whether an explanation represents the
    interaction or just one half of it.
    """
    records = {r.record_id: r for r in load_records(data_dir)}
    rows = []
    for path in sorted(attribution_dir.glob("*.npz")):
        arrays = np.load(path, allow_pickle=True)
        order = [str(r) for r in arrays["record_ids"]]
        methods = sorted({k.split("__")[0] for k in arrays.files if k.endswith("__forward")})
        for method in methods:
            index = arrays[f"{method}__index"]
            maps = arrays[f"{method}__forward"]
            for row, idx in enumerate(index):
                record = records[order[int(idx)]]
                if record.label != 1:
                    continue
                masks = motif_masks(record)
                magnitude = np.abs(maps[row])
                total = magnitude.sum()
                if total <= 0:
                    continue
                rows.append(
                    {
                        "architecture": architecture,
                        "checkpoint": path.stem,
                        "length_bp": record.length,
                        "method": method,
                        "record_id": record.record_id,
                        "mass_motif_a": float(magnitude[masks["motif_a"] > 0].sum() / total),
                        "mass_motif_b": float(magnitude[masks["motif_b"] > 0].sum() / total),
                        "mass_combined": float(magnitude[masks["combined"] > 0].sum() / total),
                    }
                )
    return rows


def _quality_maps(attribution_dir: Path, records, config):
    k = int(config["top_k"])
    seed = int(config.get("quality_control_seed", 505))
    lookup = {r.record_id: r for r in records}
    extra: dict[str, dict[str, np.ndarray]] = {}
    ladder_rows: list[dict[str, Any]] = []
    for path in sorted(attribution_dir.glob("*.npz")):
        arrays = np.load(path, allow_pickle=True)
        order = [str(r) for r in arrays["record_ids"]]
        masks = np.stack([motif_masks(lookup[rid])["combined"] for rid in order])
        length = masks.shape[1]
        positives = masks.sum(axis=1)
        n_evidence = int(np.median(positives[positives > 0])) if (positives > 0).any() else 16
        rungs = build_control_ladder(
            length=length, n_evidence=n_evidence, span_width=8, k=k
        )
        extra[path.stem] = control_attributions(rungs, masks, k=k, seed=seed)
        for rung in rungs:
            ladder_rows.append(
                {
                    "checkpoint": path.stem, "control": rung.name,
                    "mechanism": rung.mechanism,
                    "expected_precision_at_k": rung.expected_precision,
                    "expectation_is_exact": rung.exact, "n_evidence": n_evidence,
                }
            )
    return extra, ladder_rows
