"""GPU stage: attribute the Step 6A-FixedEpoch epoch-60 checkpoints.

Read-only consumer of the fixed-epoch experiment. For each replicate and
architecture it

1. builds an XAI checkpoint manifest from the fixed-epoch run records, after
   verifying each file's SHA-256 against the hash recorded at training time and
   checking architecture, dilations, receptive field, parameter count, epoch,
   length, augmentation and seed inside the checkpoint payload;
2. runs ``strandxai.xai.experiment.run_experiment`` **unchanged** with
   ``configs/xai_step05.json`` (corrected V2-B localization: combined A+B mask,
   k = 16), writing per-nucleotide arrays under ``$WORK``;
3. checks that the loaded models reproduce the fixed-epoch test predictions and
   accuracies before anything is scored.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from strandxai.nn.experiment import REPO_ROOT

ARCHS = ("B_undilated", "C_dilated")


def work_root() -> Path:
    work = os.environ.get("WORK")
    base = Path(work) / "strandxai" if work else REPO_ROOT
    return base / "outputs" / "step_06a_matched_xai"


def load_config(path: Path | str | None = None) -> dict[str, Any]:
    return json.loads(Path(path or REPO_ROOT / "configs" / "step06a_matched_xai.json").read_text())


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(config: dict[str, Any], replicate: str, architecture: str) -> tuple[list[dict], list[dict]]:
    """Manifest entries + per-checkpoint verification records."""
    import torch

    from strandxai.nn.dilated import DilatedCNNConfig

    fe_dir = REPO_ROOT / config["replicates"][replicate]["fixed_epoch_results"]
    fe_config = json.loads((REPO_ROOT / "configs" / "step06a_fixed_epoch.json").read_text())
    spec = fe_config["architectures"][architecture]
    epoch = str(config["checkpoint_epoch"])
    entries, checks = [], []
    for run_path in sorted((fe_dir / "runs").glob(f"{architecture}_L*_seed*.json")):
        run = json.loads(run_path.read_text())
        ck = run["checkpoints"][epoch]
        path = Path(ck["path"])
        actual = _sha256(path) if path.exists() else None
        payload = torch.load(path, map_location="cpu", weights_only=False)
        cfg = DilatedCNNConfig.from_dict(payload["cnn_config"])
        n_params = int(sum(v.numel() for k, v in payload["state_dict"].items()
                           if not k.endswith(("running_mean", "running_var", "num_batches_tracked"))))
        check = {
            "replicate": replicate, "run_id": run["run_id"], "path": str(path),
            "recorded_sha256": ck["sha256"], "actual_sha256": actual,
            "sha256_matches": actual == ck["sha256"],
            "architecture_tag": payload.get("architecture"),
            "architecture_matches": payload.get("architecture") == architecture,
            "epoch_matches": int(payload["epoch"]) == int(epoch),
            "dilations": list(cfg.dilations),
            "dilations_match": list(cfg.dilations) == list(spec["dilations"]),
            "receptive_field": cfg.receptive_field,
            "receptive_field_matches": cfg.receptive_field == spec["expected_receptive_field"],
            "n_parameters": n_params,
            "n_parameters_matches": n_params == spec["expected_n_parameters"],
            "identity_matches": (int(payload["length"]), payload["model"], int(payload["seed"]))
                == (run["length"], run["model"], run["seed"]),
        }
        check["all_ok"] = all(v for k, v in check.items() if k.endswith(("_matches",)))
        checks.append(check)
        entries.append({
            "length_bp": run["length"], "model": run["model"], "seed": run["seed"],
            "path": str(path), "sha256": ck["sha256"], "best_epoch": int(epoch),
            "n_parameters": n_params,
        })
    if len(entries) != 12 or not all(c["all_ok"] for c in checks):
        bad = [c["run_id"] for c in checks if not c["all_ok"]]
        raise RuntimeError(f"replicate {replicate} {architecture}: {len(entries)} checkpoints, failed: {bad}")
    return entries, checks


def classification_reproduction(config, replicate, architecture, array_dir: Path) -> list[dict]:
    """Do the loaded models reproduce the fixed-epoch test predictions?"""
    fe_dir = REPO_ROOT / config["replicates"][replicate]["fixed_epoch_results"]
    epoch = int(config["checkpoint_epoch"])
    rows = []
    for run_path in sorted((fe_dir / "runs").glob(f"{architecture}_L*_seed*.json")):
        run = json.loads(run_path.read_text())
        array_path = array_dir / f"L{run['length']}_{run['model']}_seed{run['seed']}.npz"
        if not array_path.exists():
            continue
        pred = np.load(fe_dir / "predictions" / f"{run['run_id']}.npz")
        ref = dict(zip(pred["test_record_ids"].tolist(), pred[f"test_prob_forward_ep{epoch:02d}"].astype(float)))
        kinds = dict(zip(pred["test_record_ids"].tolist(), pred["test_kinds"].tolist()))
        arrays = np.load(array_path, allow_pickle=True)
        ids = [str(r) for r in arrays["record_ids"]]
        p_new = np.asarray(arrays["prob_forward"], dtype=float)
        p_ref = np.array([ref[i] for i in ids])
        labels = np.asarray(arrays["labels"], dtype=int)
        bad = np.array([kinds[i] == "bad_spacing" for i in ids])
        acc = float(np.mean((p_new >= 0.5) == labels))
        acc_bad = float(np.mean((p_new[bad] >= 0.5) == 0))
        f = run["test"][str(epoch)]["forward"]
        rows.append({
            "replicate": replicate, "run_id": run["run_id"],
            "max_abs_prob_diff": float(np.max(np.abs(p_new - p_ref))),
            "decisions_identical": bool(np.all((p_new >= 0.5) == (p_ref >= 0.5))),
            "accuracy_recomputed": acc, "accuracy_recorded": f["accuracy"],
            "bad_spacing_recomputed": acc_bad, "bad_spacing_recorded": f["acc_bad_spacing"],
            "reproduces": bool(abs(acc - f["accuracy"]) < 1e-12 and abs(acc_bad - f["acc_bad_spacing"]) < 1e-12),
        })
    return rows


def run_attribution(config, replicates=("1", "2"), *, device="auto", out_dir: Path | None = None,
                    limit_models: int | None = None, verbose=True) -> dict[str, Any]:
    from strandxai.step05.pipeline import data_dir_for
    from strandxai.xai.experiment import run_experiment

    out_dir = Path(out_dir or work_root())
    xai_config = json.loads((REPO_ROOT / config["xai_config"]).read_text())
    summary: dict[str, Any] = {"runs": []}
    for rep in replicates:
        for arch in ARCHS:
            target = out_dir / f"replicate_{rep}" / arch
            target.mkdir(parents=True, exist_ok=True)
            entries, checks = build_manifest(config, rep, arch)
            if limit_models:
                entries = entries[:limit_models]
            manifest = target / "checkpoint_manifest.json"
            manifest.write_text(json.dumps(entries, indent=1) + "\n")
            if verbose:
                print(f"[6a-xai] replicate {rep} {arch}: {len(entries)} checkpoints verified", flush=True)
            out = run_experiment(
                xai_config, device=device, manifest_path=manifest, array_dir=target / "arrays",
                data_dir=data_dir_for(config["benchmark"]), verbose=False,
            )
            # The pipeline's own corrected-scoring means, to cross-check the
            # independent scorer used in the analysis.
            agg: dict[tuple, list[float]] = defaultdict(list)
            for r in out["localization"]:
                agg[(r["length_bp"], r["model"], r["seed"], r["method"], r["orientation"],
                     r["in_paired_subset"])].append(r["precision_at_k"])
            pipeline_loc = [
                {"replicate": rep, "architecture": arch, "length_bp": k[0], "model": k[1], "seed": k[2],
                 "method": k[3], "orientation": k[4], "in_paired_subset": k[5],
                 "n": len(v), "precision_at_k_mean": float(np.mean(v))}
                for k, v in sorted(agg.items(), key=lambda kv: str(kv[0]))
            ]
            repro = classification_reproduction(config, rep, arch, target / "arrays")
            record = {
                "replicate": rep, "architecture": arch,
                "checkpoint_checks": checks,
                "pipeline_checkpoint_verification": out["checkpoint_verification"],
                "method_availability": out["method_availability"],
                "sampling": out["sampling"],
                "random_reference": out["random_reference"],
                "array_manifest": out["array_manifest"],
                "randomization_check_EXCLUDED": out["randomization_check"],
                "environment": out["environment"],
                "runtime_seconds": out["runtime_seconds"],
                "classification_reproduction": repro,
                "pipeline_localization_means": pipeline_loc,
            }
            (target / "attribution_summary.json").write_text(json.dumps(record, indent=1, default=float) + "\n")
            summary["runs"].append({"replicate": rep, "architecture": arch, "n": len(entries),
                                    "runtime_seconds": out["runtime_seconds"],
                                    "classification_reproduced": all(r["reproduces"] for r in repro) if repro else None})
            if verbose:
                ok = all(r["reproduces"] for r in repro) if repro else "n/a"
                mx = max((r["max_abs_prob_diff"] for r in repro), default=float("nan"))
                print(f"[6a-xai]   done in {out['runtime_seconds']}s; classification reproduced: {ok}; "
                      f"max |dp| {mx:.2e}", flush=True)
    return summary
