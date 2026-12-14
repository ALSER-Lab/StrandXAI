"""python -m strandxai.step06a_matched_xai.cli {attribute,analyze}"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="step06a_matched_xai")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("attribute", help="GPU: verify checkpoints, compute attributions (no training)")
    a.add_argument("--replicates", nargs="+", default=["1", "2"])
    a.add_argument("--device", default="auto")
    a.add_argument("--work-dir", type=Path)
    a.add_argument("--limit-models", type=int)
    a.add_argument("--config")
    b = sub.add_parser("analyze", help="CPU: scoring, paired statistics, tables, figures")
    b.add_argument("--results-dir", type=Path)
    b.add_argument("--work-dir", type=Path)
    b.add_argument("--n-boot", type=int)
    b.add_argument("--no-figures", action="store_true")
    b.add_argument("--config")
    g = sub.add_parser("figures", help="rebuild figures from saved CSVs")
    g.add_argument("--results-dir", type=Path)
    g.add_argument("--work-dir", type=Path)
    args = p.parse_args(argv)

    from strandxai.step06a_matched_xai.attribute import load_config, run_attribution

    if args.cmd == "figures":
        from strandxai.nn.experiment import REPO_ROOT
        from strandxai.step06a_matched_xai.attribute import work_root
        from strandxai.step06a_matched_xai.figures import make_from_csv

        make_from_csv(args.results_dir or REPO_ROOT / "results" / "step_06a_matched_xai",
                      args.work_dir or work_root(), load_config())
        return
    if args.cmd == "attribute":
        cfg = load_config(args.config)
        if args.replicates:
            cfg["replicates"] = {k: v for k, v in cfg["replicates"].items() if k in args.replicates}
        out = run_attribution(cfg, tuple(cfg["replicates"]), device=args.device, out_dir=args.work_dir,
                              limit_models=args.limit_models)
        print(json.dumps(out, indent=1))
    else:
        from strandxai.step06a_matched_xai.analysis import run_analysis

        run_analysis(args.results_dir, out_dir=args.work_dir, config_path=args.config,
                     n_boot=args.n_boot, make_figures=not args.no_figures)


if __name__ == "__main__":
    main()
