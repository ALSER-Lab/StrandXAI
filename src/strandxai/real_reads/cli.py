"""Step 7 entry point: ``python -m strandxai.real_reads.cli run``."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from strandxai.nn.experiment import REPO_ROOT
from strandxai.real_reads.prepare import work_root as _work_root
from strandxai.real_reads.pipeline import run_species_experiment

CONFIG = REPO_ROOT / "configs" / "real_reads_step07.json"


def _arm_config(config: dict, benchmark: str) -> dict:
    """Step 6A-shaped config pointed at one Step 7 dataset."""
    xai = json.loads((REPO_ROOT / "configs" / "xai_step05.json").read_text())
    xai["lengths"] = [config["read_length"]]
    xai["positive_subset"]["size"] = config["xai"]["subset_size"]
    faith = json.loads((REPO_ROOT / "configs" / "faithfulness_step05.json").read_text())
    faith["curve_operators"] = config["faithfulness"]["operators"]
    faith["subset"]["size"] = config["xai"]["subset_size"]
    faith["bootstrap"] = config["faithfulness"]["bootstrap"]
    faith["negatives"]["evaluate"] = False
    return {
        "architectures": {
            "C_dilated": {
                "conv_channels": [64, 64, 128, 128], "kernel_sizes": [11, 7, 5, 5],
                "dilations": [1, 2, 4, 8], "fc_hidden": 64, "dropout": 0.2,
                "batch_norm": True, "in_channels": 4,
            }
        },
        "benchmark": benchmark,
        "lengths": [config["read_length"]],
        "models": config["models"],
        "seeds": config["seeds"],
        "training": config["training"]["cnn"],
        "counterfactuals": {
            "n_per_config": config["xai"]["subset_size"],
            "rule": "first N positive test records by ascending record_id",
            "conditions": ["intact", "disrupt_a", "disrupt_b", "disrupt_both", "bad_spacing"],
        },
        "xai": xai,
        "faithfulness": faith,
    }


def cmd_run(args: argparse.Namespace) -> int:
    config = json.loads(Path(args.config).read_text())
    if args.seeds:
        config["seeds"] = list(args.seeds)
    if args.subset_size is not None:
        config["xai"]["subset_size"] = args.subset_size
    if args.epochs is not None:
        config["training"]["cnn"]["epochs"] = args.epochs
        config["species"]["epochs"] = args.epochs

    from strandxai.step06a.pipeline import run_architecture
    from strandxai.real_reads.report import write_all

    started = time.time()
    results: dict = {"config": config, "arms": {}}
    arms = tuple(args.arms) if args.arms else ("real_v1", "synth101")
    for benchmark in arms:
        print(f"\n[step07] ===== {benchmark} (dilated CNN) =====", flush=True)
        # Scope outputs per arm: Step 6A keys its work dir on the architecture
        # alone, and both arms here use C_dilated.
        results["arms"][benchmark] = run_architecture(
            "C_dilated", _arm_config(config, benchmark),
            device=args.device, verbose=not args.quiet,
            work_dir=_work_root() / "outputs" / "step_07" / benchmark,
        )
    if not args.skip_species:
        print("\n[step07] ===== Experiment B: species =====", flush=True)
        results["species"] = run_species_experiment(
            config, device=args.device, verbose=not args.quiet
        )
    results["runtime_seconds"] = round(time.time() - started, 1)

    written = write_all(results, args.out_dir)
    for name, path in written.items():
        print(f"[step07] wrote {name}: {path}")
    print(f"[step07] total runtime {results['runtime_seconds']} s")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="strandxai.real_reads.cli")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run the Step 7 experiments")
    run.add_argument("--config", default=str(CONFIG))
    run.add_argument("--out-dir", default=str(REPO_ROOT / "results" / "step_07"))
    run.add_argument("--device", default="auto")
    run.add_argument("--arms", nargs="*", default=None)
    run.add_argument("--seeds", nargs="*", type=int, default=None)
    run.add_argument("--subset-size", type=int, default=None)
    run.add_argument("--epochs", type=int, default=None)
    run.add_argument("--skip-species", action="store_true")
    run.add_argument("--quiet", action="store_true")
    run.set_defaults(func=cmd_run)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
