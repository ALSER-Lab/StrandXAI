"""Datasets built from real sequencing reads.

Two experiments that must not be conflated:

**Experiment A — controlled motifs on real backgrounds.** The V2-B interacting
motifs are inserted into authentic reads, so the ground-truth evidence
positions are exactly known while the background is real. This measures
explanation behaviour on realistic sequence composition. It does **not**
validate native biological motif function: the inserted motifs are
computational edits, not nucleotides observed during sequencing.

**Experiment B — native species classification.** Genuine read origins, no
nucleotide-level ground truth. Here motif-localization metrics are undefined
and are not computed.

Leakage control is stricter than in the synthetic benchmark because real reads
are not independent: a run contains duplicate reads, reverse-complement pairs
(the two mates of a fragment, or two fragments covering the same locus), and
many reads from the same genomic region. Exact duplicates and exact RC
duplicates are removed, and a positive and its matched negative always share a
split because they are built from the *same source read*.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

from strandxai.data.motifs import motif_occurrences
from strandxai.data.records import SequenceRecord
from strandxai.data.synthetic_v2 import (
    MOTIF_A,
    MOTIF_B,
    interval_gap,
    label_v2b,
    near_miss_variant,
)
from strandxai.real_reads.fastq import Read, reverse_complement

__all__ = [
    "NEGATIVE_KINDS",
    "build_controlled_dataset",
    "build_species_dataset",
    "deduplicate_reads",
]

NEGATIVE_KINDS = ("a_only", "b_only", "bad_spacing")


def deduplicate_reads(reads: Iterable[Read]) -> tuple[list[Read], dict[str, int]]:
    """Drop exact duplicates and exact reverse-complement duplicates.

    Both are real and common within a run, and either would put near-identical
    sequence on both sides of a split.
    """
    seen: set[str] = set()
    kept: list[Read] = []
    dropped = {"exact_duplicate": 0, "rc_duplicate": 0}
    for read in reads:
        if read.sequence in seen:
            dropped["exact_duplicate"] += 1
            continue
        if reverse_complement(read.sequence) in seen:
            dropped["rc_duplicate"] += 1
            continue
        seen.add(read.sequence)
        kept.append(read)
    return kept, dropped


def _plant(sequence: str, start: int, text: str) -> str:
    return sequence[:start] + text + sequence[start + len(text) :]


def _swap(sequence: str, first: tuple[int, int], second: tuple[int, int]) -> str | None:
    (a1, a2), (b1, b2) = sorted([first, second])
    if a2 - a1 != b2 - b1 or a2 > b1:
        return None
    return sequence[:a1] + sequence[b1:b2] + sequence[a2:b1] + sequence[a1:a2] + sequence[b2:]


def build_controlled_dataset(
    reads: list[Read],
    *,
    motif_a: str = MOTIF_A,
    motif_b: str = MOTIF_B,
    gap_range: tuple[int, int] = (10, 30),
    seed: int = 7,
    split_fractions: tuple[float, float, float] = (0.70, 0.15, 0.15),
    max_pairs: int | None = None,
) -> dict[str, Any]:
    """Experiment A: insert the V2-B rule into real read backgrounds.

    Each accepted read yields a matched pair sharing that background: a
    positive with both motifs at a valid gap, and a negative of one of the
    three kinds. Labels are re-derived from the finished strings, and a read
    whose background already contains either motif is rejected so the stored
    coordinates remain the complete ground truth.
    """
    rng = np.random.default_rng(seed)
    ka, kb = len(motif_a), len(motif_b)
    low, high = gap_range
    records: list[SequenceRecord] = []
    rejections = Counter()
    pair_index = 0

    for read in reads:
        if max_pairs is not None and pair_index >= max_pairs:
            break
        sequence = read.sequence
        length = len(sequence)
        if set(sequence) - set("ACGT"):
            rejections["ambiguous_background"] += 1
            continue
        if motif_occurrences(sequence, motif_a) or motif_occurrences(sequence, motif_b):
            rejections["background_already_contains_motif"] += 1
            continue

        gap = int(rng.integers(low, high + 1))
        span = ka + gap + kb
        if span > length:
            rejections["read_too_short"] += 1
            continue
        a_start = int(rng.integers(0, length - span + 1))
        b_start = a_start + ka + gap
        a_text = motif_a if bool(rng.integers(0, 2)) else reverse_complement(motif_a)
        b_text = motif_b if bool(rng.integers(0, 2)) else reverse_complement(motif_b)

        positive = _plant(_plant(sequence, a_start, a_text), b_start, b_text)
        if (len(motif_occurrences(positive, motif_a)),
                len(motif_occurrences(positive, motif_b))) != (1, 1):
            rejections["junction_created_extra_motif"] += 1
            continue
        if label_v2b(positive, motif_a, motif_b, gap_range) != 1:
            rejections["positive_label_failed"] += 1
            continue

        kind = NEGATIVE_KINDS[pair_index % len(NEGATIVE_KINDS)]
        if kind == "a_only":
            filler = near_miss_variant(rng, b_text)
            negative = None if filler is None else _plant(positive, b_start, filler)
            expected = (1, 0)
        elif kind == "b_only":
            filler = near_miss_variant(rng, a_text)
            negative = None if filler is None else _plant(positive, a_start, filler)
            expected = (0, 1)
        else:
            negative = None
            for extra in range(high + 1, high + 60):
                for candidate in (a_start + ka + extra, a_start - extra - kb):
                    if 0 <= candidate and candidate + kb <= length:
                        moved = _swap(positive, (b_start, b_start + kb),
                                      (candidate, candidate + kb))
                        if moved is not None:
                            negative = moved
                            break
                if negative is not None:
                    break
            expected = (1, 1)
        if negative is None:
            rejections["negative_construction_failed"] += 1
            continue
        if (len(motif_occurrences(negative, motif_a)),
                len(motif_occurrences(negative, motif_b))) != expected:
            rejections["negative_junction"] += 1
            continue
        if label_v2b(negative, motif_a, motif_b, gap_range) != 0:
            rejections["negative_label_failed"] += 1
            continue

        pair_id = f"RR-{read.run_accession}-{pair_index:06d}"
        shared = {
            "benchmark": "v2b", "source": "real_read",
            "motif_a": motif_a, "motif_b": motif_b,
            "gap_range": list(gap_range), "gap": gap,
            "negative_kind": kind,
            "source_read_id": read.read_id,
            "source_run_accession": read.run_accession,
            "source_organism": read.organism,
            "source_mean_phred": float(read.phred.mean()),
            "source_gc_content": float(read.gc_content),
            "edit_note": "motifs are computational edits, not sequenced nucleotides",
            "segment_start": min(a_start, b_start),
            "segment_end": max(a_start + ka, b_start + kb),
        }
        a_span, b_span = (a_start, a_start + ka), (b_start, b_start + kb)
        records.append(_make_record(pair_id, "positive", 1, positive, length,
                                    {**shared, "a_span": list(a_span), "b_span": list(b_span),
                                     "rc_a_span": _rc_span(a_span, length),
                                     "rc_b_span": _rc_span(b_span, length)}))
        # A negative carries no label-determining evidence, so its masks are
        # empty -- but it may legitimately still CONTAIN a motif (a_only and
        # bad_spacing do by construction). present_* records that, matching
        # synthetic_v2, so the validator can tell a by-design occurrence from
        # an accidental one.
        present_a = list(a_span) if kind in ("a_only", "bad_spacing") else None
        present_b = list(b_span) if kind == "b_only" else None
        if kind == "bad_spacing":
            hits = motif_occurrences(negative, motif_b)
            present_b = [hits[0][0], hits[0][0] + kb] if hits else None
        records.append(_make_record(pair_id, "negative", 0, negative, length,
                                    {**shared, "a_span": None, "b_span": None,
                                     "rc_a_span": None, "rc_b_span": None,
                                     "present_a_span": present_a,
                                     "present_b_span": present_b}))
        pair_index += 1

    # Split at the pair level: a positive and its negative share a source read,
    # so they must never straddle a split.
    pair_ids = sorted({r.pair_id for r in records})
    order = rng.permutation(len(pair_ids))
    n_train = int(round(split_fractions[0] * len(pair_ids)))
    n_val = int(round(split_fractions[1] * len(pair_ids)))
    assignment: dict[str, str] = {}
    for position, index in enumerate(order):
        name = "train" if position < n_train else ("val" if position < n_train + n_val else "test")
        assignment[pair_ids[int(index)]] = name
    records = [
        SequenceRecord(**{**r.to_json_dict(), "split": assignment[r.pair_id]})
        for r in records
    ]
    return {
        "records": records,
        "n_pairs": pair_index,
        "rejections": dict(rejections),
        "splits": dict(Counter(r.split for r in records)),
        "negative_kinds": dict(Counter(
            r.generation["negative_kind"] for r in records if r.label == 0)),
    }


def _rc_span(span: tuple[int, int], length: int) -> list[int]:
    from strandxai.data.motifs import rc_interval

    return list(rc_interval(span[0], span[1] - span[0], length))


def _make_record(pair_id, role, label, sequence, length, generation) -> SequenceRecord:
    a = generation.get("a_span")
    return SequenceRecord(
        record_id=f"{pair_id}-{role[:3]}", pair_id=pair_id, role=role, split="train",
        label=label, length=length, sequence=sequence,
        rc_sequence=reverse_complement(sequence),
        segment_start=generation["segment_start"], segment_end=generation["segment_end"],
        rc_segment_start=0, rc_segment_end=0,
        motif_start=a[0] if a else None, motif_end=a[1] if a else None,
        motif_strand="+" if a else None,
        rc_motif_start=None, rc_motif_end=None, rc_motif_strand=None,
        generation=generation,
    )


def build_species_dataset(
    train_reads: dict[str, list[Read]],
    heldout_reads: dict[str, list[Read]],
    *,
    read_length: int = 101,
    seed: int = 11,
    per_species: int | None = None,
) -> dict[str, Any]:
    """Experiment B: species classification with a run-independent test set.

    Training and validation come from one run per species; the **test set is a
    different run from a different study** for each species, so a model cannot
    pass by memorising run-specific artefacts. Held-out reads are truncated to
    ``read_length``, which also removes read length as a species cue — the
    held-out runs differ in native length.

    No nucleotide-level ground truth exists for species labels, so none is
    fabricated: this dataset carries no motif masks.
    """
    rng = np.random.default_rng(seed)
    species = sorted(train_reads)
    rows: list[dict[str, Any]] = []
    counts: dict[str, dict[str, int]] = {}

    def _emit(reads: list[Read], label: int, name: str, split: str) -> int:
        kept, _ = deduplicate_reads(reads)
        emitted = 0
        for read in kept:
            sequence = read.sequence[:read_length]
            if len(sequence) < read_length or set(sequence) - set("ACGT"):
                continue
            rows.append({
                "record_id": f"{read.run_accession}:{read.read_id}",
                "sequence": sequence, "label": label, "species": name,
                "run_accession": read.run_accession, "split": split,
                "mean_phred": float(read.phred[:read_length].mean()),
                "gc_content": float(sum(1 for c in sequence if c in "GC") / read_length),
            })
            emitted += 1
            if per_species and emitted >= per_species:
                break
        return emitted

    for label, name in enumerate(species):
        pool = list(train_reads[name])
        rng.shuffle(pool)
        cut = int(0.85 * len(pool))
        n_tr = _emit(pool[:cut], label, name, "train")
        n_va = _emit(pool[cut:], label, name, "val")
        n_te = _emit(heldout_reads.get(name, []), label, name, "test")
        counts[name] = {"train": n_tr, "val": n_va, "test_heldout_run": n_te}

    return {
        "rows": rows, "species": species, "counts": counts,
        "train_runs": {k: sorted({r.run_accession for r in v}) for k, v in train_reads.items()},
        "heldout_runs": {k: sorted({r.run_accession for r in v}) for k, v in heldout_reads.items()},
        "read_length": read_length,
    }
