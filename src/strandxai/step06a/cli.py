"""Step 6A entry point: ``python -m strandxai.step06a.cli run``."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from strandxai.nn.experiment import REPO_ROOT
from strandxai.nn.train import resolve_device
from strandxai.step05.pipeline import work_dir_for as step05_work_dir
from strandxai.step06a.pipeline import ARCHITECTURES, run_architecture
from strandxai.step06a.report import write_all

CONFIG = REPO_ROOT / "configs" / "architecture_step06a.json"


def _reference_from_step05(config, device, verbose=True) -> dict:
    """Model A's numbers, reused from Step 5 rather than retrained.

    Classification and localization come from Step 5's published files. The
    counterfactual and negative-subtype analyses did not exist in Step 5, so
    they are run here against Step 5's *existing* checkpoints — no retraining.
    """
    from strandxai.step06a.pipeline import negative_subtype_analysis, run_counterfactuals

    out: dict = {}
    manifest = step05_work_dir("v2b") / "checkpoint_manifest.json"
    if not manifest.exists():
        return out
    rows = []
    try:
        payload = json.loads(
            (step05_work_dir("v2b") / "training" / "classification_metrics.json").read_text()
        )
        for run in payload["runs"]:
            m = run["metrics_forward"]
            rows.append(
                {
                    "architecture": "A_step05_cnn", "length_bp": run["length"],
                    "model": run["model"], "seed": run["seed"],
                    "accuracy": m["accuracy"], "precision": m["precision"],
                    "recall": m["recall"], "macro_f1": m["macro_f1"],
                    "roc_auc": m["roc_auc"],
                    "tn": m["confusion_matrix"]["tn"], "fp": m["confusion_matrix"]["fp"],
                    "fn": m["confusion_matrix"]["fn"], "tp": m["confusion_matrix"]["tp"],
                    "rc_agreement_rate": run["rc_consistency"]["agreement_rate"],
                    "rc_mean_abs_prob_diff": run["rc_consistency"]["mean_abs_prob_diff"],
                }
            )
    except (FileNotFoundError, KeyError) as exc:
        print(f"[step06a] could not read Step 5 classification: {exc}")
    out["reference_classification"] = rows

    try:
        step5 = json.loads(
            (REPO_ROOT / "results" / "step_05" / "xai_localization.csv").read_text()
        )
    except Exception:
        pass
    import csv as _csv

    loc = []
    path = REPO_ROOT / "results" / "step_05" / "xai_localization.csv"
    if path.exists():
        for row in _csv.DictReader(path.open()):
            if row.get("benchmark") == "v2b":
                loc.append({"architecture": "A_step05_cnn", **row})
    out["reference_localization"] = loc

    if verbose:
        print("[step06a] running counterfactuals against Step 5 checkpoints (no retraining)")
    out["reference_subtypes"] = negative_subtype_analysis(
        manifest, "A_step05_cnn", config, device=device
    )
    out["reference_counterfactuals"] = run_counterfactuals(
        manifest, "A_step05_cnn", config, device=device, verbose=verbose
    )
    return out


def cmd_run(args: argparse.Namespace) -> int:
    config = json.loads(Path(args.config).read_text())
    config["xai"] = json.loads((REPO_ROOT / "configs" / "xai_step05.json").read_text())
    config["faithfulness"] = json.loads(
        (REPO_ROOT / "configs" / "faithfulness_step05.json").read_text()
    )
    if args.seeds:
        config["seeds"] = list(args.seeds)
    if args.lengths:
        config["lengths"] = list(args.lengths)
        config["xai"]["lengths"] = list(args.lengths)
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    if args.subset_size is not None:
        config["counterfactuals"]["n_per_config"] = args.subset_size
        config["xai"]["positive_subset"]["size"] = args.subset_size
        config["faithfulness"]["subset"]["size"] = args.subset_size
    if args.operators:
        config["faithfulness"]["curve_operators"] = list(args.operators)
    if args.bootstrap is not None:
        config["faithfulness"]["bootstrap"]["n_resamples"] = args.bootstrap
    if args.no_negatives:
        config["faithfulness"]["negatives"]["evaluate"] = False

    device = resolve_device(args.device)
    started = time.time()
    stages = tuple(args.stages) if args.stages else (
        "train", "counterfactuals", "attribute", "faithfulness"
    )
    architectures = tuple(args.architectures) if args.architectures else ARCHITECTURES

    results: dict = {"config": config, "architectures": {}}
    for architecture in architectures:
        print(f"\n[step06a] ===== {architecture} =====", flush=True)
        results["architectures"][architecture] = run_architecture(
            architecture, config, device=args.device, stages=stages,
            verbose=not args.quiet,
        )
    if not args.skip_reference:
        results.update(_reference_from_step05(config, device, verbose=not args.quiet))
    results["runtime_seconds"] = round(time.time() - started, 1)

    written = write_all(results, args.out_dir)
    for name, path in written.items():
        print(f"[step06a] wrote {name}: {path}")

    print("\n[step06a] architecture summary")
    for row in json.loads(
        (Path(args.out_dir) / "experiment_summary.json").read_text()
    )["architectures"]:
        print(f"[step06a]   {row['architecture']:<16} RF={row['receptive_field_bp']} bp  "
              f"params={row['n_parameters']:,}  covers 46 bp evidence: {row['covers_evidence_span']}")
    print(f"[step06a] total runtime {results['runtime_seconds']} s")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="strandxai.step06a.cli")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run the Step 6A architecture comparison")
    run.add_argument("--config", default=str(CONFIG))
    run.add_argument("--out-dir", default=str(REPO_ROOT / "results" / "step_06a"))
    run.add_argument("--device", default="auto")
    run.add_argument("--architectures", nargs="*", default=None)
    run.add_argument("--stages", nargs="*", default=None)
    run.add_argument("--seeds", nargs="*", type=int, default=None)
    run.add_argument("--lengths", nargs="*", type=int, default=None)
    run.add_argument("--epochs", type=int, default=None)
    run.add_argument("--subset-size", type=int, default=None)
    run.add_argument("--operators", nargs="*", default=None)
    run.add_argument("--bootstrap", type=int, default=None)
    run.add_argument("--no-negatives", action="store_true")
    run.add_argument("--skip-reference", action="store_true")
    run.add_argument("--quiet", action="store_true")
    run.set_defaults(func=cmd_run)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
