"""Reading and writing the benchmark on disk.

Two representations of the same records are written side by side: a JSONL file
that is diffable and self-describing, and an NPZ file for fast array loading.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from strandxai.data.records import SequenceRecord

JSONL_NAME = "sequences.jsonl"
NPZ_NAME = "dataset.npz"
METADATA_NAME = "metadata.json"
SUMMARY_NAME = "summary.json"
VALIDATION_NAME = "validation_report.json"

_NO_COORD = -1


def write_jsonl(records: Iterable[SequenceRecord], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record.to_json_dict(), sort_keys=True) + "\n")
    return path


def read_jsonl(path: Path) -> list[SequenceRecord]:
    with Path(path).open() as handle:
        return [SequenceRecord.from_json_dict(json.loads(line)) for line in handle if line.strip()]


def write_json(payload: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return path


def _coord(value: int | None) -> int:
    """Encode an optional coordinate; ``-1`` marks 'no motif' in array form."""
    return _NO_COORD if value is None else int(value)


def write_npz(records: list[SequenceRecord], path: Path) -> Path:
    """Store records as parallel arrays. Sequences are fixed-width byte strings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        record_id=np.array([r.record_id for r in records]),
        pair_id=np.array([r.pair_id for r in records]),
        role=np.array([r.role for r in records]),
        split=np.array([r.split for r in records]),
        label=np.array([r.label for r in records], dtype=np.int8),
        length=np.array([r.length for r in records], dtype=np.int32),
        sequence=np.array([r.sequence for r in records]),
        rc_sequence=np.array([r.rc_sequence for r in records]),
        segment_start=np.array([r.segment_start for r in records], dtype=np.int32),
        segment_end=np.array([r.segment_end for r in records], dtype=np.int32),
        rc_segment_start=np.array([r.rc_segment_start for r in records], dtype=np.int32),
        rc_segment_end=np.array([r.rc_segment_end for r in records], dtype=np.int32),
        motif_start=np.array([_coord(r.motif_start) for r in records], dtype=np.int32),
        motif_end=np.array([_coord(r.motif_end) for r in records], dtype=np.int32),
        motif_strand=np.array([r.motif_strand or "" for r in records]),
        rc_motif_start=np.array([_coord(r.rc_motif_start) for r in records], dtype=np.int32),
        rc_motif_end=np.array([_coord(r.rc_motif_end) for r in records], dtype=np.int32),
        rc_motif_strand=np.array([r.rc_motif_strand or "" for r in records]),
    )
    return path


def write_dataset(
    records: list[SequenceRecord],
    out_dir: Path,
    metadata: dict[str, Any],
    summary: dict[str, Any],
    validation: dict[str, Any],
) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return {
        "jsonl": write_jsonl(records, out_dir / JSONL_NAME),
        "npz": write_npz(records, out_dir / NPZ_NAME),
        "metadata": write_json(metadata, out_dir / METADATA_NAME),
        "summary": write_json(summary, out_dir / SUMMARY_NAME),
        "validation": write_json(validation, out_dir / VALIDATION_NAME),
    }


def render_markdown_summary(
    metadata: dict[str, Any], summary: dict[str, Any], validation: dict[str, Any]
) -> str:
    """A compact human-readable companion to ``dataset_summary.json``."""
    config = metadata["config"]
    lines = [
        "# StrandXAI synthetic benchmark — dataset summary",
        "",
        f"- Generated (UTC): `{metadata['generated_utc']}`",
        f"- Generator: `{metadata['generator']}`, config version `{config['version']}`",
        f"- Motif: `{config['motif']}` (reverse complement `{config['motif_reverse_complement']}`)",
        f"- Seed: `{config['seed']}`",
        f"- Records: {summary['n_records']} in {summary['n_pairs']} matched pairs",
        f"- Dataset digest (SHA-256): `{summary['digest']}`",
        "",
        "## Splits",
        "",
        "| Split | Sequences | Positive | Negative | Fraction |",
        "|---|---|---|---|---|",
    ]
    for name, cell in summary["splits"].items():
        lines.append(
            f"| {name} | {cell['total']} | {cell['positive']} | "
            f"{cell['negative']} | {cell['fraction']:.2f} |"
        )

    lines += ["", "## Lengths", "", "| Length (bp) | Sequences |", "|---|---|"]
    for length, count in summary["lengths"].items():
        lines.append(f"| {length} | {count} |")

    lines += [
        "",
        "## Motif placement (positives only)",
        "",
        f"- Orientation counts: {summary['motif_strand_counts']}",
        "",
        "| Length (bp) | n | min start | median | max start |",
        "|---|---|---|---|---|",
    ]
    for length, stats in summary["motif_start_stats"].items():
        lines.append(
            f"| {length} | {stats['n']} | {stats['min']} | "
            f"{stats['median']} | {stats['max']} |"
        )

    lines += [
        "",
        "## GC content by label",
        "",
        "Matched construction makes these distributions identical, so GC content",
        "carries no label information.",
        "",
        "| Label | n | min | mean | max |",
        "|---|---|---|---|---|",
    ]
    for label, stats in summary["gc_content_by_label"].items():
        lines.append(
            f"| {label} | {stats['n']} | {stats['min']:.4f} | "
            f"{stats['mean']:.4f} | {stats['max']:.4f} |"
        )

    lines += [
        "",
        "## Generation statistics",
        "",
        "| Length | Pairs | Rejected backgrounds | Junction collisions | Rejected shuffles | Duplicates |",
        "|---|---|---|---|---|---|",
    ]
    for length, stats in metadata["per_length"].items():
        lines.append(
            f"| {length} | {stats['pairs']} | {stats['rejected_backgrounds']} | "
            f"{stats['rejected_junction_collisions']} | {stats['rejected_shuffles']} | "
            f"{stats['rejected_duplicates']} |"
        )

    lines += [
        "",
        "## Validation",
        "",
        f"**{validation['n_passed']}/{validation['n_checks']} checks passed.**",
        "",
        "| Check | Result | Failures |",
        "|---|---|---|",
    ]
    for check in validation["checks"]:
        status = "PASS" if check["passed"] else "**FAIL**"
        lines.append(f"| `{check['check']}` | {status} | {check['n_failures']} |")
    lines.append("")
    return "\n".join(lines)


def write_markdown_summary(
    metadata: dict[str, Any],
    summary: dict[str, Any],
    validation: dict[str, Any],
    path: Path,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_markdown_summary(metadata, summary, validation))
    return path
