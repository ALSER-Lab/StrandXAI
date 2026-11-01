"""FASTQ parsing and quality control for real sequencing reads.

Real reads differ from the synthetic benchmark in ways that matter for every
downstream claim: they carry per-base quality scores, non-uniform composition,
ambiguous bases, adapter remnants and duplicates. This module reads them,
measures those properties, and filters on stated criteria rather than silently.

**Quality scores are reversed with the sequence.** A read's quality string is
positionally aligned to its bases, so reverse-complementing the sequence
without reversing the qualities silently mispairs every base with another
base's score. The project's whole reverse-complement analysis would then rest
on corrupted metadata, so :func:`reverse_complement_read` does both and a test
asserts it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

#: Real reads contain ``N``; the synthetic pipeline's reverse_complement
#: validates strict ACGT and would reject them. Reads therefore use their own
#: N-tolerant table, which is itself a first concrete difference between the
#: synthetic benchmark and real sequencing data.
_READ_RC_TABLE = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def reverse_complement(sequence: str) -> str:
    """Reverse complement tolerating ``N`` (which maps to itself)."""
    return sequence.translate(_READ_RC_TABLE)[::-1]

__all__ = [
    "Read",
    "reverse_complement",
    "iter_fastq",
    "quality_statistics",
    "read_passes_filters",
    "reverse_complement_read",
]

VALID = set("ACGT")


@dataclass(frozen=True)
class Read:
    """One sequencing read, with provenance kept attached."""

    read_id: str
    sequence: str
    quality: str
    run_accession: str
    organism: str = ""

    @property
    def length(self) -> int:
        return len(self.sequence)

    @property
    def phred(self) -> np.ndarray:
        """Phred+33 scores. Illumina FASTQ has used this offset since 1.8."""
        return np.frombuffer(self.quality.encode(), dtype=np.uint8).astype(np.int16) - 33

    @property
    def gc_content(self) -> float:
        valid = [c for c in self.sequence if c in VALID]
        if not valid:
            return float("nan")
        return sum(1 for c in valid if c in "GC") / len(valid)

    @property
    def n_ambiguous(self) -> int:
        return sum(1 for c in self.sequence if c not in VALID)


def iter_fastq(
    path: Path | str, run_accession: str, organism: str = "", limit: int | None = None
) -> Iterator[Read]:
    """Stream a FASTQ file. Raises on a malformed record rather than skipping.

    A silently dropped malformed record would change the dataset without
    appearing in any count, so a truncated or mis-structured file is an error.
    """
    path = Path(path)
    opener = path.open
    with opener() as handle:
        emitted = 0
        while True:
            header = handle.readline()
            if not header:
                return
            sequence = handle.readline().rstrip("\n")
            plus = handle.readline()
            quality = handle.readline().rstrip("\n")
            if not plus.startswith("+"):
                raise ValueError(f"{path}: malformed record near {header[:60]!r}")
            if len(sequence) != len(quality):
                raise ValueError(
                    f"{path}: sequence/quality length mismatch in {header[:60]!r}"
                )
            yield Read(
                read_id=header[1:].split()[0] if header.startswith("@") else header.strip(),
                sequence=sequence.upper(),
                quality=quality,
                run_accession=run_accession,
                organism=organism,
            )
            emitted += 1
            if limit is not None and emitted >= limit:
                return


def reverse_complement_read(read: Read) -> Read:
    """Reverse-complement the sequence **and reverse the quality string**."""
    return Read(
        read_id=f"{read.read_id}:rc",
        sequence=reverse_complement(read.sequence),
        quality=read.quality[::-1],
        run_accession=read.run_accession,
        organism=read.organism,
    )


def read_passes_filters(
    read: Read,
    *,
    min_length: int,
    min_mean_quality: float,
    max_ambiguous: int,
    max_homopolymer: int = 0,
) -> tuple[bool, str]:
    """Filter decision plus the reason, so exclusions can be counted by cause."""
    if read.length < min_length:
        return False, "too_short"
    if read.n_ambiguous > max_ambiguous:
        return False, "ambiguous_bases"
    if float(read.phred.mean()) < min_mean_quality:
        return False, "low_mean_quality"
    if max_homopolymer:
        run = best = 1
        for a, b in zip(read.sequence, read.sequence[1:]):
            run = run + 1 if a == b else 1
            best = max(best, run)
        if best > max_homopolymer:
            return False, "homopolymer_run"
    return True, "pass"


def quality_statistics(reads: list[Read]) -> dict[str, object]:
    """Descriptive QC for a set of reads, for the dataset card."""
    if not reads:
        return {"n_reads": 0}
    lengths = np.array([r.length for r in reads])
    gc = np.array([r.gc_content for r in reads], dtype=float)
    means = np.array([float(r.phred.mean()) for r in reads])
    mins = np.array([int(r.phred.min()) for r in reads])
    ambiguous = np.array([r.n_ambiguous for r in reads])
    sequences = [r.sequence for r in reads]
    return {
        "n_reads": len(reads),
        "run_accessions": sorted({r.run_accession for r in reads}),
        "length_min": int(lengths.min()), "length_max": int(lengths.max()),
        "length_mean": float(lengths.mean()),
        "length_unique": sorted({int(v) for v in np.unique(lengths)})[:10],
        "gc_mean": float(np.nanmean(gc)), "gc_sd": float(np.nanstd(gc)),
        "phred_mean": float(means.mean()), "phred_mean_sd": float(means.std()),
        "phred_min_observed": int(mins.min()),
        "reads_with_ambiguous_bases": int((ambiguous > 0).sum()),
        "duplicate_sequences": len(sequences) - len(set(sequences)),
        "exact_rc_pairs": sum(
            1 for s in set(sequences) if reverse_complement(s) in set(sequences)
        ),
    }
