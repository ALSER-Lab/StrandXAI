"""Build the Step 7 datasets from downloaded reads.

Writes three things, all under ``$WORK``:

``real_v1``   Experiment A — the V2-B rule on authentic read backgrounds, in
              the standard dataset layout so every Step 5/6 loader works on it
              unchanged.
``synth101``  A length-matched synthetic control at the real reads' 101 bp, so
              the real-vs-synthetic comparison varies background realism only
              rather than confounding it with sequence length.
``species``   Experiment B — native species labels with a run-independent test
              set, carrying no motif masks because no nucleotide-level ground
              truth exists for them.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from strandxai.data.io import write_dataset, write_json
from strandxai.data.synthetic_v2 import SyntheticV2Config, generate_v2
from strandxai.data.validation_v2 import summarize_v2, validate_v2
from strandxai.real_reads.datasets import (
    build_controlled_dataset,
    build_species_dataset,
    deduplicate_reads,
)
from strandxai.real_reads.fastq import iter_fastq, quality_statistics, read_passes_filters

__all__ = ["prepare_all", "raw_dir", "work_root"]


def work_root() -> Path:
    work = os.environ.get("WORK")
    return Path(work) / "strandxai" if work else Path.home() / "strandxai"


def raw_dir() -> Path:
    return work_root() / "real_reads" / "raw"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_run(accession: str, organism: str, config: dict[str, Any], limit: int):
    path = raw_dir() / f"{accession}_1.subset.fastq"
    if not path.exists():
        return [], {"missing": True, "path": str(path)}
    reads = list(iter_fastq(path, accession, organism, limit=limit))
    before = len(reads)
    filters = config["quality_filters"]
    kept, reasons = [], {}
    for read in reads:
        ok, reason = read_passes_filters(
            read,
            min_length=filters["min_length"],
            min_mean_quality=filters["min_mean_quality"],
            max_ambiguous=filters["max_ambiguous"],
        )
        if ok:
            kept.append(read)
        else:
            reasons[reason] = reasons.get(reason, 0) + 1
    deduped, dup = deduplicate_reads(kept)
    return deduped, {
        "accession": accession, "organism": organism,
        "read_subset_path": str(path),
        "read_subset_sha256": _sha256(path),
        "reads_read": before, "reads_after_filters": len(kept),
        "reads_after_dedup": len(deduped),
        "excluded_by_reason": reasons, "duplicates_removed": dup,
        "quality": quality_statistics(deduped[:5000]),
    }


def prepare_all(config: dict[str, Any], *, verbose: bool = True) -> dict[str, Any]:
    out: dict[str, Any] = {"runs": [], "datasets": {}}
    root = work_root() / "data"

    # ---------------- Experiment A: controlled motifs on real reads --------
    pairs_per_run = int(config["controlled"]["pairs_per_run"])
    all_records = []
    for spec in config["accessions"]["primary"]:
        reads, info = _load_run(
            spec["run"], spec["organism"], config, limit=pairs_per_run * 6
        )
        out["runs"].append(info)
        if not reads:
            continue
        built = build_controlled_dataset(
            reads,
            motif_a=config["controlled"]["motif_a"],
            motif_b=config["controlled"]["motif_b"],
            gap_range=tuple(config["controlled"]["gap_range"]),
            seed=int(config["controlled"]["seed"]),
            split_fractions=tuple(config["controlled"]["split_fractions"]),
            max_pairs=pairs_per_run,
        )
        info["controlled_pairs"] = built["n_pairs"]
        info["controlled_rejections"] = built["rejections"]
        all_records.extend(built["records"])
        if verbose:
            print(f"[step07] {spec['run']} ({spec['organism']}): "
                  f"{len(reads)} usable reads -> {built['n_pairs']} pairs", flush=True)

    real_dir = root / "real_v1"
    config_dict = {
        "benchmark": "v2b", "motif_a": config["controlled"]["motif_a"],
        "motif_b": config["controlled"]["motif_b"],
        "gap_range": config["controlled"]["gap_range"],
        "source": "real_reads", "read_length": config["read_length"],
    }
    validation = validate_v2(all_records, config_dict)
    summary = summarize_v2(all_records, config_dict)
    write_dataset(all_records, real_dir,
                  {"config": config_dict, "accessions": config["accessions"]},
                  summary, validation)
    write_json({p.name: _sha256(p) for p in sorted(real_dir.iterdir())
                if p.is_file() and p.name != "checksums.json"},
               real_dir / "checksums.json")
    out["datasets"]["real_v1"] = {
        "dir": str(real_dir), "n_records": len(all_records),
        "validation_passed": validation["all_passed"],
        "n_checks_passed": f"{validation['n_passed']}/{validation['n_checks']}",
        "failed_checks": [c["check"] for c in validation["checks"] if not c["passed"]],
        "summary": summary,
    }
    if verbose:
        print(f"[step07] real_v1: {len(all_records)} records, validation "
              f"{validation['n_passed']}/{validation['n_checks']}", flush=True)

    # ---------------- length-matched synthetic control ---------------------
    synth_cfg = SyntheticV2Config(
        benchmark="v2b", lengths=(int(config["read_length"]),),
        n_per_length=int(config["synthetic_control"]["n_per_length"]),
        seed=int(config["synthetic_control"]["seed"]),
    )
    synth = generate_v2(synth_cfg)
    synth_dir = root / "synth101"
    synth_validation = validate_v2(synth["records"], synth_cfg.to_dict())
    write_dataset(synth["records"], synth_dir,
                  {"config": synth_cfg.to_dict(),
                   "purpose": "length-matched synthetic control for Step 7"},
                  summarize_v2(synth["records"], synth_cfg.to_dict()), synth_validation)
    out["datasets"]["synth101"] = {
        "dir": str(synth_dir), "n_records": len(synth["records"]),
        "validation_passed": synth_validation["all_passed"],
        "n_checks_passed": f"{synth_validation['n_passed']}/{synth_validation['n_checks']}",
    }
    if verbose:
        print(f"[step07] synth101: {len(synth['records'])} records, validation "
              f"{synth_validation['n_passed']}/{synth_validation['n_checks']}", flush=True)

    # ---------------- Experiment B: native species -------------------------
    train_reads, heldout_reads = {}, {}
    for spec in config["accessions"]["primary"]:
        reads, _ = _load_run(spec["run"], spec["organism"], config,
                             limit=int(config["species"]["per_species"]) * 3)
        train_reads[spec["organism"]] = reads
    for spec in config["accessions"]["heldout"]:
        path = raw_dir() / f"{spec['run']}_1.subset.fastq"
        if not path.exists():
            continue
        reads = list(iter_fastq(path, spec["run"], spec["organism"], limit=20000))
        heldout_reads[spec["organism"]] = reads
        out["runs"].append({
            "accession": spec["run"], "organism": spec["organism"],
            "role": "heldout_test", "platform": spec["platform"],
            "read_subset_sha256": _sha256(path),
            "quality": quality_statistics(reads[:3000]),
        })
    species = build_species_dataset(
        train_reads, heldout_reads,
        read_length=int(config["species"]["read_length"]),
        seed=int(config["species"]["seed"]),
        per_species=int(config["species"]["per_species"]),
    )
    species_dir = root / "species101"
    species_dir.mkdir(parents=True, exist_ok=True)
    path = species_dir / "reads.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(species["rows"][0]))
        writer.writeheader(); writer.writerows(species["rows"])
    write_json({k: v for k, v in species.items() if k != "rows"},
               species_dir / "metadata.json")
    out["datasets"]["species101"] = {
        "dir": str(species_dir), "n_rows": len(species["rows"]),
        "counts": species["counts"], "species": species["species"],
        "sha256": _sha256(path),
    }
    if verbose:
        print(f"[step07] species101: {len(species['rows'])} reads, "
              f"{len(species['species'])} species", flush=True)
    return out
