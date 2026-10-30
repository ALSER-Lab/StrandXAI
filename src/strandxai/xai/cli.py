"""Step 3 entry point: ``python -m strandxai.xai.cli attribute``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from strandxai.nn.experiment import REPO_ROOT
from strandxai.xai.experiment import default_array_dir, run_experiment
from strandxai.xai.report import write_all

DEFAULT_CONFIG = REPO_ROOT / "configs" / "xai_step03.json"


def cmd_attribute(args: argparse.Namespace) -> int:
    config = json.loads(Path(args.config).read_text())

    if args.methods:
        keep = set(args.methods)
        config["methods"] = [m for m in config["methods"] if m["name"] in keep]
        if not config["methods"]:
            raise SystemExit(f"no configured method matches {sorted(keep)}")
    if args.subset_size is not None:
        config["positive_subset"]["size"] = args.subset_size
    if args.ig_steps is not None:
        for spec in config["methods"]:
            if spec["kind"] == "integrated_gradients":
                spec["steps"] = args.ig_steps
    if args.randomization_subset is not None:
        config["randomization_check"]["subset_size"] = args.randomization_subset

    print(f"[step03] methods: {[m['name'] for m in config['methods']]}")
    experiment = run_experiment(
        config,
        device=args.device,
        array_dir=args.array_dir or default_array_dir(),
        limit_models=args.limit_models,
        verbose=not args.quiet,
    )
    written = write_all(experiment, args.out_dir)
    for name, path in written.items():
        print(f"[step03] wrote {name}: {path}")

    print("\n[step03] motif localization, forward strand (precision@8, mean over seeds)")
    for row in experiment_summary_rows(experiment):
        print(f"[step03]   {row}")
    print(f"[step03] runtime {experiment['runtime_seconds']} s")
    return 0


def experiment_summary_rows(experiment: dict) -> list[str]:
    from strandxai.xai.report import aggregate_by_seed

    summary = aggregate_by_seed(
        [r for r in experiment["localization"] if r["orientation"] == "forward"],
        group_keys=("length_bp", "model", "method"),
        value_keys=("precision_at_k",),
    )
    consistency = aggregate_by_seed(
        experiment["consistency"],
        group_keys=("length_bp", "model", "method"),
        value_keys=("spearman",),
    )
    lookup = {
        (c["length_bp"], c["model"], c["method"]): c["spearman_mean"]
        for c in consistency
    }
    rows = []
    for row in summary:
        key = (row["length_bp"], row["model"], row["method"])
        rows.append(
            f"L{row['length_bp']:<4} {row['model']:<13} {row['method']:<28} "
            f"prec@8 {row['precision_at_k_mean']:.4f}  RC-spearman {lookup.get(key, float('nan')):.4f}"
        )
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="strandxai.xai.cli")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("attribute", help="run the Step 3 XAI experiments")
    run.add_argument("--config", default=str(DEFAULT_CONFIG))
    run.add_argument("--out-dir", default=str(REPO_ROOT / "results" / "step_03"))
    run.add_argument("--array-dir", default=None)
    run.add_argument("--device", default="auto")
    run.add_argument("--methods", nargs="*", default=None)
    run.add_argument("--subset-size", type=int, default=None)
    run.add_argument("--ig-steps", type=int, default=None)
    run.add_argument("--randomization-subset", type=int, default=None)
    run.add_argument("--limit-models", type=int, default=None)
    run.add_argument("--quiet", action="store_true")
    run.set_defaults(func=cmd_attribute)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
