"""Generate the v2 benchmarks: ``python -m strandxai.data.cli_v2 generate``."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from strandxai.data.io import write_dataset, write_json
from strandxai.data.synthetic_v2 import SyntheticV2Config, generate_v2
from strandxai.data.validation_v2 import summarize_v2, validate_v2

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "synthetic_v2.json"


def default_output_dir(version: str) -> Path:
    work = os.environ.get("WORK")
    if work:
        return Path(work) / "strandxai" / "data" / version
    return REPO_ROOT / "data" / "generated" / version


def cmd_generate(args: argparse.Namespace) -> int:
    payload = json.loads(Path(args.config).read_text())
    wanted = set(args.benchmarks) if args.benchmarks else None
    reports = {}

    for spec in payload["benchmarks"]:
        if wanted and spec["benchmark"] not in wanted:
            continue
        if args.n_per_length:
            spec = {**spec, "n_per_length": args.n_per_length}
        config = SyntheticV2Config.from_dict(spec)
        print(f"[v2] generating {config.dataset_version} ...", flush=True)
        result = generate_v2(config)
        records = result["records"]

        out_dir = Path(args.out_dir) / config.dataset_version if args.out_dir else \
            default_output_dir(config.dataset_version)
        out_dir.mkdir(parents=True, exist_ok=True)
        validation = validate_v2(records, config.to_dict())
        summary = summarize_v2(records, config.to_dict())
        metadata = {
            "config": config.to_dict(),
            "generation_statistics": result["statistics"],
        }
        # Same layout as v1 (sequences.jsonl / dataset.npz / metadata / summary
        # / validation_report), so every downstream loader works unchanged.
        write_dataset(records, out_dir, metadata, summary, validation)

        # The manifest cannot contain its own digest, so it is excluded rather
        # than written as an entry that can never verify.
        checksums_path = out_dir / "checksums.json"
        digests = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(out_dir.iterdir())
            if p.is_file() and p != checksums_path
        }
        write_json(digests, checksums_path)

        status = "PASS" if validation["all_passed"] else "FAIL"
        print(f"[v2] {config.dataset_version}: {len(records)} records -> {out_dir}")
        print(f"[v2] validation {status} ({validation['n_passed']}/{validation['n_checks']} checks)")
        for check in validation["checks"]:
            if not check["passed"]:
                print(f"[v2]   FAILED {check['check']}: {check['examples']}")
        reports[config.dataset_version] = {
            "dir": str(out_dir), "validation": validation, "summary": summary,
            "generation_statistics": result["statistics"],
        }

    if args.report:
        write_json(reports, Path(args.report))
        print(f"[v2] wrote combined report: {args.report}")
    return 0 if all(r["validation"]["all_passed"] for r in reports.values()) else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="strandxai.data.cli_v2")
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate", help="generate the v2 benchmarks")
    gen.add_argument("--config", default=str(DEFAULT_CONFIG))
    gen.add_argument("--out-dir", default=None)
    gen.add_argument("--benchmarks", nargs="*", default=None)
    gen.add_argument("--n-per-length", type=int, default=None)
    gen.add_argument("--report", default=None)
    gen.set_defaults(func=cmd_generate)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
