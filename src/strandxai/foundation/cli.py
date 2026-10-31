"""Step 6B entry point: ``python -m strandxai.foundation.cli run``."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import torch

from strandxai.foundation.pipeline import run_system
from strandxai.foundation.report import write_all
from strandxai.nn.experiment import REPO_ROOT

CONFIG = REPO_ROOT / "configs" / "foundation_step06b.json"


def cmd_run(args: argparse.Namespace) -> int:
    config = json.loads(Path(args.config).read_text())
    if args.seeds:
        config["seeds"] = list(args.seeds)
    if args.lengths:
        config["lengths"] = list(args.lengths)
    if args.subset_size is not None:
        config["xai"]["subset_size"] = args.subset_size
        config["counterfactuals"]["n_per_config"] = args.subset_size
    if args.epochs is not None:
        for mode in config["training"]:
            config["training"][mode]["epochs"] = args.epochs

    systems = tuple(args.systems) if args.systems else tuple(config["systems"])
    started = time.time()
    results = {"config": config, "systems": {}}
    for system in systems:
        print(f"\n[step06b] ===== {system} =====", flush=True)
        results["systems"][system] = run_system(
            system, config, device=args.device, verbose=not args.quiet
        )
    results["runtime_seconds"] = round(time.time() - started, 1)
    results["environment"] = {
        "python": platform.python_version(), "torch": torch.__version__,
        "hostname": platform.node(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "transformers": __import__("transformers").__version__,
        "slurm_job_id": __import__("os").environ.get("SLURM_JOB_ID"),
    }
    written = write_all(results, args.out_dir, REPO_ROOT)
    for name, path in written.items():
        print(f"[step06b] wrote {name}: {path}")
    print(f"[step06b] total runtime {results['runtime_seconds']} s")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="strandxai.foundation.cli")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run the Step 6B foundation-model experiments")
    run.add_argument("--config", default=str(CONFIG))
    run.add_argument("--out-dir", default=str(REPO_ROOT / "results" / "step_06b"))
    run.add_argument("--device", default="auto")
    run.add_argument("--systems", nargs="*", default=None)
    run.add_argument("--seeds", nargs="*", type=int, default=None)
    run.add_argument("--lengths", nargs="*", type=int, default=None)
    run.add_argument("--subset-size", type=int, default=None)
    run.add_argument("--epochs", type=int, default=None)
    run.add_argument("--quiet", action="store_true")
    run.set_defaults(func=cmd_run)
    return parser


def main(argv: list[str] | None = None) -> int:
    return build_parser().parse_args(argv).func(build_parser().parse_args(argv))


if __name__ == "__main__":
    args = build_parser().parse_args()
    sys.exit(args.func(args))
