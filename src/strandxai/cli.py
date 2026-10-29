"""Command line entry point: ``python -m strandxai.cli generate``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from strandxai.data.io import (
    write_dataset,
    write_json,
    write_jsonl,
    write_markdown_summary,
)
from strandxai.data.synthetic import SyntheticConfig, generate_dataset
from strandxai.data.validation import summarize_dataset, validate_dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "synthetic_v1.json"


def default_out_dir(version: str) -> Path:
    """Large outputs belong on $WORK; fall back to the repo when it is unset."""
    work = os.environ.get("WORK")
    if work:
        return Path(work) / "strandxai" / "data" / version
    return REPO_ROOT / "data" / "generated" / version


def _example_records(records, per_group: int = 3):
    """A few records per (length, label) for the checked-in example file."""
    seen: dict[tuple[int, int], int] = {}
    chosen = []
    for record in records:
        key = (record.length, record.label)
        if seen.get(key, 0) >= per_group:
            continue
        seen[key] = seen.get(key, 0) + 1
        chosen.append(record)
    return chosen


def cmd_generate(args: argparse.Namespace) -> int:
    config = SyntheticConfig()
    if args.config:
        config = SyntheticConfig.from_dict(json.loads(Path(args.config).read_text()))
    if args.seed is not None:
        config = SyntheticConfig.from_dict({**config.to_dict(), "seed": args.seed})

    print(f"[strandxai] config: {json.dumps(config.to_dict(), sort_keys=True)}")
    records, metadata = generate_dataset(config)
    print(f"[strandxai] generated {len(records)} records")

    summary = summarize_dataset(records, config)
    validation = validate_dataset(
        records, config, include_reproducibility=not args.skip_reproducibility
    )
    metadata["validation_passed"] = validation["all_passed"]

    out_dir = Path(args.out_dir) if args.out_dir else default_out_dir(config.version)
    written = write_dataset(records, out_dir, metadata, summary, validation)
    for name, path in written.items():
        print(f"[strandxai] wrote {name}: {path}")

    examples_dir = Path(args.examples_dir or (REPO_ROOT / "data" / "examples"))
    example_path = write_jsonl(_example_records(records), examples_dir / "examples.jsonl")
    print(f"[strandxai] wrote examples: {example_path}")

    results_dir = Path(args.results_dir or (REPO_ROOT / "results"))
    report = {
        "config": config.to_dict(),
        "metadata": metadata,
        "summary": summary,
        "validation": validation,
        "output_dir": str(out_dir),
    }
    report_path = write_json(report, results_dir / "dataset_summary.json")
    print(f"[strandxai] wrote summary: {report_path}")
    md_path = write_markdown_summary(
        metadata, summary, validation, results_dir / "dataset_summary.md"
    )
    print(f"[strandxai] wrote summary: {md_path}")

    for check in validation["checks"]:
        status = "PASS" if check["passed"] else f"FAIL ({check['n_failures']})"
        print(f"[strandxai] {status:>12}  {check['check']}")
    print(
        f"[strandxai] validation: {validation['n_passed']}/{validation['n_checks']} "
        f"checks passed"
    )
    return 0 if validation["all_passed"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="strandxai", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="generate and validate the benchmark")
    gen.add_argument("--config", default=str(DEFAULT_CONFIG), help="JSON config path")
    gen.add_argument("--seed", type=int, default=None, help="override the config seed")
    gen.add_argument("--out-dir", default=None, help="dataset output directory")
    gen.add_argument("--examples-dir", default=None, help="small example output dir")
    gen.add_argument("--results-dir", default=None, help="summary output dir")
    gen.add_argument(
        "--skip-reproducibility",
        action="store_true",
        help="skip the regenerate-and-compare check",
    )
    gen.set_defaults(func=cmd_generate)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
