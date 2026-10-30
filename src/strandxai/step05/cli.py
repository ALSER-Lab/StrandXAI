"""Step 5 entry point: ``python -m strandxai.step05.cli run``."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from strandxai.nn.experiment import REPO_ROOT
from strandxai.step05.pipeline import BENCHMARKS, run_benchmark
from strandxai.step05.report import write_all

CONFIGS = {
    "cnn": REPO_ROOT / "configs" / "cnn_step05.json",
    "xai": REPO_ROOT / "configs" / "xai_step05.json",
    "faithfulness": REPO_ROOT / "configs" / "faithfulness_step05.json",
}


def _v1_reference() -> tuple[list[dict], list[dict]]:
    """Step 2/3 numbers for the same quantities, tagged ``v1``.

    Read from the published result files rather than recomputed, so the
    comparison cannot silently drift from what Steps 2–3 reported.
    """
    classification, localization = [], []
    try:
        payload = json.loads(
            (REPO_ROOT / "results" / "step_02" / "classification_metrics.json").read_text()
        )
        for run in payload["runs"]:
            m = run["metrics_forward"]
            classification.append(
                {
                    "benchmark": "v1", "length_bp": run["length"], "model": run["model"],
                    "seed": run["seed"], "accuracy": m["accuracy"],
                    "precision": m["precision"], "recall": m["recall"],
                    "macro_f1": m["macro_f1"], "roc_auc": m["roc_auc"],
                    "tn": m["confusion_matrix"]["tn"], "fp": m["confusion_matrix"]["fp"],
                    "fn": m["confusion_matrix"]["fn"], "tp": m["confusion_matrix"]["tp"],
                    "rc_agreement_rate": run["rc_consistency"]["agreement_rate"],
                    "rc_mean_abs_prob_diff": run["rc_consistency"]["mean_abs_prob_diff"],
                    "rc_max_abs_prob_diff": run["rc_consistency"]["max_abs_prob_diff"],
                }
            )
    except (FileNotFoundError, KeyError):
        pass
    try:
        payload = json.loads(
            (REPO_ROOT / "results" / "step_03" / "attribution_metrics.json").read_text()
        )
        for row in payload["localization_summary"]:
            if row["orientation"] == "forward":
                localization.append({"benchmark": "v1", **row})
    except (FileNotFoundError, KeyError):
        pass
    return classification, localization


def cmd_run(args: argparse.Namespace) -> int:
    configs = {name: json.loads(path.read_text()) for name, path in CONFIGS.items()}
    if args.subset_size is not None:
        configs["faithfulness"]["subset"]["size"] = args.subset_size
        configs["xai"]["positive_subset"]["size"] = args.subset_size
    if args.seeds:
        configs["cnn"]["seeds"] = list(args.seeds)
    if args.lengths:
        configs["cnn"]["lengths"] = list(args.lengths)
        configs["xai"]["lengths"] = list(args.lengths)
    if args.epochs is not None:
        configs["cnn"]["training"]["epochs"] = args.epochs
    if args.operators:
        configs["faithfulness"]["curve_operators"] = list(args.operators)
    if args.bootstrap is not None:
        configs["faithfulness"]["bootstrap"]["n_resamples"] = args.bootstrap
    if args.no_negatives:
        configs["faithfulness"]["negatives"]["evaluate"] = False

    started = time.time()
    benchmarks = tuple(args.benchmarks) if args.benchmarks else BENCHMARKS
    stages = tuple(args.stages) if args.stages else ("train", "attribute", "faithfulness")

    results = {"config": configs, "benchmarks": {}, "dataset_statistics": {}}
    for benchmark in benchmarks:
        print(f"\n[step05] ===== {benchmark} =====", flush=True)
        results["benchmarks"][benchmark] = run_benchmark(
            benchmark, configs, device=args.device, stages=stages,
            verbose=not args.quiet,
        )
        summary_path = Path(results["benchmarks"][benchmark]["data_dir"]) / "summary.json"
        if summary_path.exists():
            results["dataset_statistics"][benchmark] = json.loads(summary_path.read_text())

    classification, localization = _v1_reference()
    results["v1_classification"] = classification
    results["v1_localization"] = localization
    results["runtime_seconds"] = round(time.time() - started, 1)

    written = write_all(results, args.out_dir)
    for name, path in written.items():
        print(f"[step05] wrote {name}: {path}")
    print(f"[step05] total runtime {results['runtime_seconds']} s")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="strandxai.step05.cli")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run the Step 5 pipeline")
    run.add_argument("--out-dir", default=str(REPO_ROOT / "results" / "step_05"))
    run.add_argument("--device", default="auto")
    run.add_argument("--benchmarks", nargs="*", default=None)
    run.add_argument("--stages", nargs="*", default=None)
    run.add_argument("--seeds", nargs="*", type=int, default=None)
    run.add_argument("--lengths", nargs="*", type=int, default=None)
    run.add_argument("--epochs", type=int, default=None)
    run.add_argument("--subset-size", type=int, default=None)
    run.add_argument("--operators", nargs="*", default=None)
    run.add_argument("--bootstrap", type=int, default=None)
    run.add_argument("--no-negatives", action="store_true")
    run.add_argument("--quiet", action="store_true")
    run.set_defaults(func=cmd_run)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
