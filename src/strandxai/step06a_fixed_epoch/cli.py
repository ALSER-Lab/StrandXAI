"""Entry point: ``python -m strandxai.step06a_fixed_epoch.cli {audit,train,analyze}``."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

from strandxai.nn.experiment import REPO_ROOT

DEFAULT_RESULTS = REPO_ROOT / "results" / "step_06a_fixed_epoch"


def _write_csv(rows, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def cmd_audit(args) -> None:
    from strandxai.nn.dataset import load_records
    from strandxai.step05.pipeline import data_dir_for
    from strandxai.step06a_fixed_epoch.audit import run_audit
    from strandxai.step06a_fixed_epoch.runner import _work_root, load_config

    config = load_config(args.config)
    records = load_records(data_dir_for(config["benchmark"]))
    n_train = Counter(r.length for r in records if r.split == "train")
    out = run_audit(
        _work_root(), n_train_per_length=dict(n_train),
        batch_size=int(config["training"]["batch_size"]),
        rescore_checkpoints=not args.no_rescore, device=args.device,
    )
    results = Path(args.results_dir)
    _write_csv(out["runs"], results / "original_audit.csv")
    _write_csv(out["curves"], results / "original_val_curves.csv")
    (results / "original_audit.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"[audit] {len(out['runs'])} original runs; B log/CSV disagreements: "
          f"{out['log_csv_disagreements_B']}")
    for r in out["runs"]:
        print(f"  {r['architecture']:12s} L{r['length_bp']} {r['model']:13s} s{r['seed']}  "
              f"epochs {r['epochs_completed']:2d}  best {r['best_val_epoch']}  "
              f"early_stop {r['early_stopped']}  updates {r['optimizer_updates_completed']}  "
              f"ckpt_ok {r['checkpoint_matches_committed']}")


def cmd_train(args) -> None:
    from strandxai.step06a_fixed_epoch.runner import default_work_dir, load_config, run_grid

    config = load_config(args.config)
    if args.epochs:  # smoke tests only; recorded in config_hash so it never mixes with the real grid
        config["training"]["epochs"] = args.epochs
        config["checkpoint_epochs"] = [e for e in config["checkpoint_epochs"] if e <= args.epochs] or [args.epochs]
        config["primary_epoch"] = args.epochs
    run_grid(
        config,
        results_dir=Path(args.results_dir),
        work_dir=Path(args.work_dir) if args.work_dir else default_work_dir(),
        device=args.device,
        only=args.only,
        force=args.force,
    )


def cmd_analyze(args) -> None:
    from strandxai.step06a_fixed_epoch.analysis import run_analysis

    run_analysis(Path(args.results_dir), config_path=args.config)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="strandxai.step06a_fixed_epoch")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("audit", "train", "analyze"):
        p = sub.add_parser(name)
        p.add_argument("--config", default=None)
        p.add_argument("--results-dir", default=str(DEFAULT_RESULTS))
        if name in ("audit", "train"):
            p.add_argument("--device", default="auto" if name == "train" else "cpu")
        if name == "audit":
            p.add_argument("--no-rescore", action="store_true")
        if name == "train":
            p.add_argument("--work-dir", default=None)
            p.add_argument("--only", nargs="*", default=None,
                           help="substrings of run ids, e.g. L150_standard_seed0")
            p.add_argument("--epochs", type=int, default=None, help="smoke tests only")
            p.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    {"audit": cmd_audit, "train": cmd_train, "analyze": cmd_analyze}[args.command](args)


if __name__ == "__main__":
    main()
