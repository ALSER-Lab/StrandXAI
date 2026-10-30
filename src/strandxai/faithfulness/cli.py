"""Step 4 entry point: ``python -m strandxai.faithfulness.cli evaluate``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from strandxai.nn.experiment import REPO_ROOT
from strandxai.faithfulness.experiment import default_array_dir, run_experiment
from strandxai.faithfulness.report import PRIMARY, write_all

DEFAULT_CONFIG = REPO_ROOT / "configs" / "faithfulness_step04.json"


def cmd_evaluate(args: argparse.Namespace) -> int:
    config = json.loads(Path(args.config).read_text())
    if args.operators:
        config["curve_operators"] = list(args.operators)
    if args.methods:
        config["methods"] = [m for m in config["methods"] if m in set(args.methods)]
    if args.subset_size is not None:
        config["subset"]["size"] = args.subset_size
    if args.no_negatives:
        config["negatives"]["evaluate"] = False
    if args.bootstrap is not None:
        config["bootstrap"]["n_resamples"] = args.bootstrap

    print(f"[step04] operators: {config['curve_operators']}")
    print(f"[step04] methods:   {config['methods']} + controls {config['controls']}")
    experiment = run_experiment(
        config,
        device=args.device,
        array_dir=args.array_dir or default_array_dir(),
        limit_models=args.limit_models,
        verbose=not args.quiet,
    )
    written = write_all(experiment, args.out_dir)
    for name, path in written.items():
        print(f"[step04] wrote {name}: {path}")

    print(f"\n[step04] method ranking by {PRIMARY} (1 = most faithful)")
    summary = json.loads((Path(args.out_dir) / "experiment_summary.json").read_text())
    for operator, ranks in summary["rankings_by_operator"].items():
        ordered = sorted(ranks.items(), key=lambda kv: kv[1])
        print(f"[step04]   {operator:<24} " + "  ".join(f"{m}={r:.0f}" for m, r in ordered))
    print(f"[step04] runtime {experiment['runtime_seconds']} s")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="strandxai.faithfulness.cli")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("evaluate", help="run the Step 4 faithfulness experiments")
    run.add_argument("--config", default=str(DEFAULT_CONFIG))
    run.add_argument("--out-dir", default=str(REPO_ROOT / "results" / "step_04"))
    run.add_argument("--array-dir", default=None)
    run.add_argument("--device", default="auto")
    run.add_argument("--operators", nargs="*", default=None)
    run.add_argument("--methods", nargs="*", default=None)
    run.add_argument("--subset-size", type=int, default=None)
    run.add_argument("--bootstrap", type=int, default=None)
    run.add_argument("--limit-models", type=int, default=None)
    run.add_argument("--no-negatives", action="store_true")
    run.add_argument("--quiet", action="store_true")
    run.set_defaults(func=cmd_evaluate)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
