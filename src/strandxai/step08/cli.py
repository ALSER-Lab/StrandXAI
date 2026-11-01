"""Step 8 entry point: ``python -m strandxai.step08.cli run``."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from strandxai.nn.dataset import load_records
from strandxai.nn.experiment import REPO_ROOT
from strandxai.nn.train import resolve_device
from strandxai.real_reads.fastq import iter_fastq
from strandxai.real_reads.prepare import work_root
from strandxai.step08.leakage import audit_split_leakage, map_reads, regroup_by_locus
from strandxai.step08.validation import (
    matched_subsamples,
    strand_pipeline_falsification,
    stratified_rc_report,
)

REFS = {
    "Bacillus subtilis": "Bacillus_subtilis",
    "Escherichia coli": "Escherichia_coli",
    "Pseudomonas aeruginosa": "Pseudomonas_aeruginosa",
    "Enterococcus faecalis": "Enterococcus_faecalis",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def task3_leakage(out_dir: Path, verbose: bool = True) -> dict:
    """Genomic-window leakage audit over every real-read run."""
    records = load_records(work_root() / "data" / "real_v1")
    by_run = defaultdict(list)
    for record in records:
        by_run[record.generation["source_run_accession"]].append(record)

    rows, per_run = [], {}
    for accession, subset in sorted(by_run.items()):
        organism = subset[0].generation["source_organism"]
        reference = work_root() / "real_reads" / "refs" / f"{REFS[organism]}.fna"
        if not reference.exists():
            continue
        wanted = {r.generation["source_read_id"]: r for r in subset}
        reads = [
            (rd.read_id, rd.sequence)
            for rd in iter_fastq(
                work_root() / "real_reads" / "raw" / f"{accession}_1.subset.fastq",
                accession, limit=200000)
            if rd.read_id in wanted
        ]
        mapping = map_reads(reference, reads)
        split_of = {r.generation["source_read_id"]: r.split for r in subset}
        audit = audit_split_leakage(mapping["placement"], split_of)
        stats = mapping["stats"]
        placed = stats.get("mapped", 0)
        total = sum(stats.values()) or 1
        per_run[accession] = {
            "organism": organism, "reference": reference.name,
            "n_source_reads": len(reads), **stats,
            "fraction_confidently_placed": placed / total, **audit,
        }
        rows.append({"run": accession, "organism": organism, **stats,
                     "fraction_placed": placed / total,
                     "fraction_windows_spanning_splits": audit["fraction_windows_spanning_splits"],
                     "fraction_reads_in_spanning_windows": audit["fraction_reads_in_spanning_windows"]})
        if verbose:
            print(f"[step08] leakage {accession} ({organism}): "
                  f"{placed}/{total} placed, "
                  f"{audit['fraction_reads_in_spanning_windows']:.4f} of placed reads "
                  f"in split-spanning windows", flush=True)

    placed_overall = sum(r.get("mapped", 0) for r in per_run.values())
    total_overall = sum(sum(v for k, v in r.items()
                            if k in ("mapped", "low_mapq", "unmapped"))
                        for r in per_run.values())
    summary = {
        "per_run": per_run,
        "overall_fraction_placed": placed_overall / max(total_overall, 1),
        "interpretation": (
            "Mapping is specific but incomplete: reads map to their own species "
            "reference far more than to others, yet fewer than half are placed at "
            "MAPQ>=20. The audit therefore yields a LOWER BOUND on locus leakage "
            "and does not resolve the question. Reads that cannot be placed are "
            "kept as singleton groups rather than dropped or merged."
        ),
    }
    (out_dir / "leakage_audit.json").write_text(
        json.dumps(summary, indent=2, default=float) + "\n")
    return {"summary": summary, "rows": rows}


def task1_matched(config, out_dir: Path, device, args, verbose=True) -> dict:
    """Size-, balance- and split-matched real vs synthetic comparison."""
    from strandxai.nn.cnn import CNNConfig
    from strandxai.nn.dilated import DilatedCNNConfig, build_dilated_model
    from strandxai.nn.experiment import run_experiment as run_training
    from strandxai.nn.train import TrainConfig
    from strandxai.data.io import write_dataset
    from strandxai.data.validation_v2 import summarize_v2, validate_v2
    from strandxai.step06a.pipeline import run_architecture

    real = load_records(work_root() / "data" / "real_v1")
    synth = load_records(work_root() / "data" / "synth101")
    draws = matched_subsamples(real, synth, n_pairs=args.pairs, n_draws=args.draws)

    results = []
    for draw_index, (subset_real, subset_synth) in enumerate(draws):
        for name, subset in (("real", subset_real), ("synth", subset_synth)):
            tag = f"matched{draw_index}_{name}"
            directory = work_root() / "data" / f"step08_{tag}"
            cfg = {"benchmark": "v2b", "motif_a": "ACGTTGCA", "motif_b": "TGACCATG",
                   "gap_range": [10, 30], "source": name}
            write_dataset(subset, directory, {"config": cfg, "draw": draw_index},
                          summarize_v2(subset, cfg), validate_v2(subset, cfg))
            arm = _arm_config(config, f"step08_{tag}", args)
            payload = run_architecture(
                "C_dilated", arm, device=args.device, verbose=False,
                work_dir=work_root() / "outputs" / "step_08" / tag,
                stages=("train", "attribute", "faithfulness"),
            )
            payload["draw"] = draw_index
            payload["background"] = name
            payload["n_records"] = len(subset)
            results.append(payload)
            if verbose:
                accuracy = np.mean([r["metrics_forward"]["accuracy"]
                                    for r in payload["training"]["results"]])
                print(f"[step08] matched draw {draw_index} {name}: "
                      f"{len(subset)} records, accuracy {accuracy:.4f}", flush=True)
    return {"runs": results}


def _arm_config(config, benchmark, args):
    xai = json.loads((REPO_ROOT / "configs" / "xai_step05.json").read_text())
    xai["lengths"] = [101]
    xai["positive_subset"]["size"] = args.subset_size
    faith = json.loads((REPO_ROOT / "configs" / "faithfulness_step05.json").read_text())
    faith["curve_operators"] = ["random_substitution", "composition_matched", "all_a"]
    faith["subset"]["size"] = args.subset_size
    faith["negatives"]["evaluate"] = False
    faith["bootstrap"] = {"n_resamples": 2000, "seed": 808, "confidence": 0.95}
    return {
        "architectures": {"C_dilated": {
            "conv_channels": [64, 64, 128, 128], "kernel_sizes": [11, 7, 5, 5],
            "dilations": [1, 2, 4, 8], "fc_hidden": 64, "dropout": 0.2,
            "batch_norm": True, "in_channels": 4}},
        "benchmark": benchmark, "lengths": [101],
        "models": ["standard", "rc_augmented"], "seeds": args.seeds,
        "training": {"epochs": args.epochs, "batch_size": 64, "learning_rate": 0.001,
                     "weight_decay": 0.01, "patience": 10, "monitor": "roc_auc",
                     "threshold": 0.5},
        "counterfactuals": {"n_per_config": args.subset_size,
                            "rule": "first N positive test records by record_id",
                            "conditions": ["intact", "disrupt_a", "disrupt_b",
                                           "disrupt_both", "bad_spacing"]},
        "xai": xai, "faithfulness": faith,
    }


def cmd_run(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    config = json.loads((REPO_ROOT / "configs" / "real_reads_step07.json").read_text())
    started = time.time()
    results: dict = {}

    # ---- Task 2 first: the headline claim's falsification ----
    print("\n[step08] ===== Task 2: strand falsification =====", flush=True)
    real = load_records(work_root() / "data" / "real_v1")
    results["falsification"] = strand_pipeline_falsification(
        real, device=device, length=101)
    print(f"[step08] verdict: {results['falsification']['verdict']}", flush=True)
    (out_dir / "strand_falsification.json").write_text(
        json.dumps(results["falsification"], indent=2, default=float) + "\n")

    # ---- Task 3 ----
    if not args.skip_leakage:
        print("\n[step08] ===== Task 3: leakage audit =====", flush=True)
        results["leakage"] = task3_leakage(out_dir)

    # ---- Task 1 ----
    print("\n[step08] ===== Task 1: matched comparison =====", flush=True)
    results["matched"] = task1_matched(config, out_dir, device, args)

    results["runtime_seconds"] = round(time.time() - started, 1)
    from strandxai.step08.report import write_all

    written = write_all(results, out_dir)
    for name, path in written.items():
        print(f"[step08] wrote {name}: {path}")
    print(f"[step08] total runtime {results['runtime_seconds']} s")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="strandxai.step08.cli")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--out-dir", default=str(REPO_ROOT / "results" / "step_08"))
    run.add_argument("--device", default="auto")
    run.add_argument("--pairs", type=int, default=2000)
    run.add_argument("--draws", type=int, default=3)
    run.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    run.add_argument("--epochs", type=int, default=60)
    run.add_argument("--subset-size", type=int, default=60)
    run.add_argument("--skip-leakage", action="store_true")
    run.set_defaults(func=cmd_run)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
