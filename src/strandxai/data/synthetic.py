"""Generator for the synthetic motif-detection benchmark.

Construction, per matched pair:

1. Draw an i.i.d. uniform background of the target length and reject it if it
   already contains the motif in either orientation.
2. Pick a uniform insertion offset and a uniform orientation, and write the
   motif over that span. Reject if the insertion created any occurrence other
   than the planted one (junctions can spawn accidental matches).
3. Build the matched negative from the *same* background by writing a random
   permutation of the planted span's bases over the same offsets, rejecting any
   permutation that reconstitutes the motif or its reverse complement anywhere.

Step 3 is what keeps the task about motif identity: the two members of a pair
differ only in the ordering of eight bases, so their nucleotide composition —
and hence GC content — is identical by construction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np

import strandxai
from strandxai.data.alphabet import random_sequence, reverse_complement
from strandxai.data.motifs import (
    flip_strand,
    motif_composition_is_balanced,
    motif_occurrences,
    rc_interval,
    shuffled_segment,
)
from strandxai.data.records import NEGATIVE_ROLE, POSITIVE_ROLE, SequenceRecord
from strandxai.data.splits import SPLIT_NAMES, assign_pair_splits

DEFAULT_MOTIF = "ACGTTGCA"


@dataclass(frozen=True)
class SyntheticConfig:
    """Everything that determines the dataset bit-for-bit."""

    motif: str = DEFAULT_MOTIF
    lengths: tuple[int, ...] = (150, 300)
    n_per_length: int = 2000
    seed: int = 42
    split_fractions: tuple[float, float, float] = (0.70, 0.15, 0.15)
    version: str = "v1"
    max_attempts_per_pair: int = 1000

    def __post_init__(self) -> None:
        if len(self.motif) < 2:
            raise ValueError(f"motif too short: {self.motif!r}")
        if reverse_complement(self.motif) == self.motif:
            raise ValueError(
                f"motif {self.motif!r} is its own reverse complement; the "
                "benchmark needs a non-palindromic motif so that orientation "
                "is a meaningful variable"
            )
        if self.n_per_length % 2 != 0:
            raise ValueError(f"n_per_length must be even, got {self.n_per_length}")
        for length in self.lengths:
            if length <= len(self.motif):
                raise ValueError(
                    f"length {length} is too short for motif of "
                    f"{len(self.motif)} bp"
                )

    @property
    def n_pairs_per_length(self) -> int:
        return self.n_per_length // 2

    def to_dict(self) -> dict[str, Any]:
        return {
            "motif": self.motif,
            "motif_reverse_complement": reverse_complement(self.motif),
            "lengths": list(self.lengths),
            "n_per_length": self.n_per_length,
            "seed": self.seed,
            "split_fractions": list(self.split_fractions),
            "version": self.version,
            "max_attempts_per_pair": self.max_attempts_per_pair,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "SyntheticConfig":
        known = {
            "motif",
            "lengths",
            "n_per_length",
            "seed",
            "split_fractions",
            "version",
            "max_attempts_per_pair",
        }
        kwargs = {k: v for k, v in payload.items() if k in known}
        if "lengths" in kwargs:
            kwargs["lengths"] = tuple(kwargs["lengths"])
        if "split_fractions" in kwargs:
            kwargs["split_fractions"] = tuple(kwargs["split_fractions"])
        return cls(**kwargs)


@dataclass
class _PairDraft:
    """A generated pair before splits and record ids are attached."""

    index: int
    length: int
    background: str
    positive: str
    negative: str
    start: int
    end: int
    strand: str
    attempts: int = 0
    rejections: dict[str, int] = field(default_factory=dict)


def _length_rng(seed: int, length: int) -> np.random.Generator:
    """A generator stream that depends on both the seed and the length.

    Spawning per length keeps each length's data independent of how many other
    lengths were requested, so regenerating a single length reproduces it.
    """
    return np.random.default_rng([seed, length])


def _draw_pair(
    rng: np.random.Generator, config: SyntheticConfig, length: int, index: int
) -> _PairDraft:
    motif = config.motif
    k = len(motif)
    rc_motif = reverse_complement(motif)
    rejections = {"background": 0, "junction": 0, "shuffle": 0}

    for attempt in range(1, config.max_attempts_per_pair + 1):
        background = random_sequence(rng, length)
        if motif_occurrences(background, motif):
            rejections["background"] += 1
            continue

        start = int(rng.integers(0, length - k + 1))
        strand = "+" if bool(rng.integers(0, 2)) else "-"
        planted = motif if strand == "+" else rc_motif
        positive = background[:start] + planted + background[start + k :]

        # The planted motif must be the only occurrence, otherwise the stored
        # coordinates would not be the complete ground truth.
        if motif_occurrences(positive, motif) != [(start, strand)]:
            rejections["junction"] += 1
            continue

        shuffled = shuffled_segment(rng, planted, motif)
        if shuffled is None:
            rejections["shuffle"] += 1
            continue
        negative = background[:start] + shuffled + background[start + k :]
        if motif_occurrences(negative, motif):
            rejections["shuffle"] += 1
            continue

        return _PairDraft(
            index=index,
            length=length,
            background=background,
            positive=positive,
            negative=negative,
            start=start,
            end=start + k,
            strand=strand,
            attempts=attempt,
            rejections=rejections,
        )

    raise RuntimeError(
        f"could not build pair {index} at length {length} within "
        f"{config.max_attempts_per_pair} attempts (rejections: {rejections})"
    )


def _make_records(
    draft: _PairDraft, config: SyntheticConfig, split: str
) -> list[SequenceRecord]:
    length = draft.length
    k = len(config.motif)
    pair_id = f"L{length}-p{draft.index:05d}"
    rc_seg_start, rc_seg_end = rc_interval(draft.start, k, length)
    generation = {
        "seed": config.seed,
        "version": config.version,
        "motif": config.motif,
        "background_model": "iid_uniform_acgt",
        "pair_attempts": draft.attempts,
        "generator": f"strandxai {strandxai.__version__}",
    }

    positive = SequenceRecord(
        record_id=f"{pair_id}-pos",
        pair_id=pair_id,
        role=POSITIVE_ROLE,
        split=split,
        label=1,
        length=length,
        sequence=draft.positive,
        rc_sequence=reverse_complement(draft.positive),
        segment_start=draft.start,
        segment_end=draft.end,
        rc_segment_start=rc_seg_start,
        rc_segment_end=rc_seg_end,
        motif_start=draft.start,
        motif_end=draft.end,
        motif_strand=draft.strand,
        rc_motif_start=rc_seg_start,
        rc_motif_end=rc_seg_end,
        rc_motif_strand=flip_strand(draft.strand),
        generation=dict(generation),
    )
    negative = SequenceRecord(
        record_id=f"{pair_id}-neg",
        pair_id=pair_id,
        role=NEGATIVE_ROLE,
        split=split,
        label=0,
        length=length,
        sequence=draft.negative,
        rc_sequence=reverse_complement(draft.negative),
        segment_start=draft.start,
        segment_end=draft.end,
        rc_segment_start=rc_seg_start,
        rc_segment_end=rc_seg_end,
        motif_start=None,
        motif_end=None,
        motif_strand=None,
        rc_motif_start=None,
        rc_motif_end=None,
        rc_motif_strand=None,
        generation=dict(generation),
    )
    return [positive, negative]


def generate_dataset(
    config: SyntheticConfig | None = None,
) -> tuple[list[SequenceRecord], dict[str, Any]]:
    """Generate the full benchmark.

    Returns the records (positives and matched negatives interleaved, ordered by
    length then pair index) and a metadata dictionary describing the run.
    """
    config = config or SyntheticConfig()
    records: list[SequenceRecord] = []
    seen_sequences: set[str] = set()
    per_length_stats: dict[str, Any] = {}

    for length in config.lengths:
        rng = _length_rng(config.seed, length)
        drafts: list[_PairDraft] = []
        totals = {"background": 0, "junction": 0, "shuffle": 0, "duplicate": 0}

        index = 0
        while len(drafts) < config.n_pairs_per_length:
            draft = _draw_pair(rng, config, length, index)
            for key, value in draft.rejections.items():
                totals[key] += value
            # Global uniqueness: a duplicate sequence could otherwise straddle a
            # split boundary and act as leakage.
            if draft.positive in seen_sequences or draft.negative in seen_sequences:
                totals["duplicate"] += 1
                continue
            seen_sequences.add(draft.positive)
            seen_sequences.add(draft.negative)
            drafts.append(draft)
            index += 1

        pair_ids = [f"L{length}-p{d.index:05d}" for d in drafts]
        split_rng = np.random.default_rng([config.seed, length, 1])  # distinct stream from the data draws
        assignment = assign_pair_splits(split_rng, pair_ids, config.split_fractions)

        for draft, pair_id in zip(drafts, pair_ids):
            records.extend(_make_records(draft, config, assignment[pair_id]))

        per_length_stats[str(length)] = {
            "pairs": len(drafts),
            "sequences": 2 * len(drafts),
            "rejected_backgrounds": totals["background"],
            "rejected_junction_collisions": totals["junction"],
            "rejected_shuffles": totals["shuffle"],
            "rejected_duplicates": totals["duplicate"],
            "split_pairs": {
                name: sum(1 for v in assignment.values() if v == name)
                for name in SPLIT_NAMES
            },
        }

    metadata = {
        "config": config.to_dict(),
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generator": f"strandxai {strandxai.__version__}",
        "n_records": len(records),
        "motif_composition_balanced": motif_composition_is_balanced(config.motif),
        "per_length": per_length_stats,
    }
    return records, metadata
