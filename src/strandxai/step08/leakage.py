"""Task 3 — genomic-region leakage audit.

Steps 1–7 removed exact duplicates and exact reverse-complement duplicates, but
reads from one sequencing run are not independent in a deeper way: two reads
covering the same genomic locus share most of their sequence without being
identical. If such reads land in different splits, the held-out evaluation is
partly a memorisation test.

This module maps each source read to a reference genome with minimap2 (via its
official ``mappy`` binding), bins alignments into fixed genomic windows, and
asks whether a window is represented in more than one split.

**Mapping here is a diagnostic, not a ground truth.** The reads come from a
mock-community study and the references used are type strains, which may not be
the exact strains sequenced; unmapped and multi-mapping reads are counted and
reported rather than assumed away. Where mapping is ambiguous the audit says so
instead of declaring the issue resolved.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

__all__ = ["audit_split_leakage", "map_reads", "regroup_by_locus"]

#: Genomic window size for grouping. 1 kb comfortably exceeds the 101 bp read
#: length, so two reads overlapping a locus almost always share a window.
WINDOW = 1000


def map_reads(
    reference_fasta: Path | str,
    reads: Iterable[tuple[str, str]],
    *,
    preset: str = "sr",
    min_mapq: int = 20,
) -> dict[str, Any]:
    """Align ``(read_id, sequence)`` pairs and bin hits into genomic windows.

    ``preset="sr"`` is minimap2's short-read mode. Alignments below ``min_mapq``
    are treated as unplaced rather than trusted, because a low-confidence
    placement would create spurious window groups.
    """
    import mappy

    aligner = mappy.Aligner(str(reference_fasta), preset=preset)
    if not aligner:
        raise RuntimeError(f"could not index {reference_fasta}")

    placement: dict[str, tuple[str, int]] = {}
    stats = Counter()
    for read_id, sequence in reads:
        best = None
        for hit in aligner.map(sequence):
            if best is None or hit.mlen > best.mlen:
                best = hit
        if best is None:
            stats["unmapped"] += 1
            continue
        if best.mapq < min_mapq:
            stats["low_mapq"] += 1
            continue
        stats["mapped"] += 1
        placement[read_id] = (best.ctg, best.r_st // WINDOW)
    return {"placement": placement, "stats": dict(stats), "window": WINDOW}


def audit_split_leakage(
    placement: dict[str, tuple[str, int]], split_of: dict[str, str]
) -> dict[str, Any]:
    """Do reads in different splits come from the same genomic window?"""
    windows: dict[tuple[str, int], set[str]] = defaultdict(set)
    reads_in_window: dict[tuple[str, int], list[str]] = defaultdict(list)
    for read_id, window in placement.items():
        split = split_of.get(read_id)
        if split is None:
            continue
        windows[window].add(split)
        reads_in_window[window].append(read_id)

    shared = {w: s for w, s in windows.items() if len(s) > 1}
    affected_reads = sum(len(reads_in_window[w]) for w in shared)
    total_placed = sum(len(v) for v in reads_in_window.values())
    return {
        "n_windows": len(windows),
        "n_windows_spanning_splits": len(shared),
        "fraction_windows_spanning_splits": (
            len(shared) / len(windows) if windows else float("nan")
        ),
        "n_reads_in_spanning_windows": affected_reads,
        "n_reads_placed": total_placed,
        "fraction_reads_in_spanning_windows": (
            affected_reads / total_placed if total_placed else float("nan")
        ),
        "examples": [
            {"contig": w[0], "window": w[1], "splits": sorted(s)}
            for w, s in list(shared.items())[:5]
        ],
    }


def regroup_by_locus(
    placement: dict[str, tuple[str, int]],
    read_ids: list[str],
    *,
    fractions: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 808,
) -> dict[str, str]:
    """Assign splits so that a genomic window never spans two splits.

    Reads that could not be placed keep their own singleton group: excluding
    them would silently shrink the dataset, and merging them would invent a
    relationship the alignment did not support.
    """
    import numpy as np

    groups: dict[Any, list[str]] = defaultdict(list)
    for read_id in read_ids:
        key = placement.get(read_id, ("UNPLACED", read_id))
        groups[key].append(read_id)

    keys = sorted(groups, key=lambda k: (str(k[0]), str(k[1])))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(keys))
    total = sum(len(groups[k]) for k in keys)
    targets = [fractions[0] * total, (fractions[0] + fractions[1]) * total]

    assignment: dict[str, str] = {}
    running = 0
    for index in order:
        key = keys[int(index)]
        name = "train" if running < targets[0] else ("val" if running < targets[1] else "test")
        for read_id in groups[key]:
            assignment[read_id] = name
        running += len(groups[key])
    return assignment


# --------------------------------------------------------------------------
# Task 3/4 — genomic BLOCK splits with buffers, and explicit handling of
# reads that could not be placed.
# --------------------------------------------------------------------------

#: Blocks are much larger than a read, so overlapping reads share one block.
BLOCK = 10_000
#: Reads whose span touches a block edge are dropped. Two kept reads then lie
#: wholly inside block interiors, so any pair that overlaps is in the same
#: block and cannot straddle a split. A buffer of 200 bp comfortably exceeds
#: the 101 bp read length.
BUFFER = 200


def block_assignment(
    placement: dict[str, tuple[str, int]],
    positions: dict[str, tuple[str, int]],
    *,
    block: int = BLOCK,
    buffer: int = BUFFER,
    read_length: int = 101,
) -> tuple[dict[str, tuple[str, int]], dict[str, int]]:
    """Assign placed reads to genomic blocks, dropping boundary-adjacent reads.

    ``positions`` maps read id -> ``(contig, reference_start)``. A read is kept
    only if its whole span ``[start, start + read_length)`` sits at least
    ``buffer`` inside its block, which is what makes the block partition safe:
    no kept read can overlap a read in a neighbouring block.
    """
    kept: dict[str, tuple[str, int]] = {}
    stats = {"placed": 0, "dropped_at_boundary": 0}
    for read_id, (contig, start) in positions.items():
        stats["placed"] += 1
        index = start // block
        offset = start - index * block
        if offset < buffer or offset + read_length > block - buffer:
            stats["dropped_at_boundary"] += 1
            continue
        kept[read_id] = (contig, index)
    return kept, stats


def block_split(
    blocks: dict[str, tuple[str, int]],
    *,
    fractions: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 808,
) -> dict[str, str]:
    """Split at the BLOCK level so an entire genomic region lands in one split."""
    import numpy as np

    members: dict[tuple[str, int], list[str]] = defaultdict(list)
    for read_id, key in blocks.items():
        members[key].append(read_id)
    keys = sorted(members, key=lambda k: (str(k[0]), int(k[1])))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(keys))
    total = sum(len(members[k]) for k in keys)
    cut_train = fractions[0] * total
    cut_val = (fractions[0] + fractions[1]) * total

    assignment: dict[str, str] = {}
    running = 0
    for index in order:
        key = keys[int(index)]
        name = "train" if running < cut_train else ("val" if running < cut_val else "test")
        for read_id in members[key]:
            assignment[read_id] = name
        running += len(members[key])
    return assignment


def verify_block_split(
    blocks: dict[str, tuple[str, int]], split_of: dict[str, str]
) -> dict[str, Any]:
    """Confirm no genomic block spans two splits. Must be zero by construction."""
    spans: dict[tuple[str, int], set[str]] = defaultdict(set)
    for read_id, key in blocks.items():
        if read_id in split_of:
            spans[key].add(split_of[read_id])
    bad = {k: sorted(v) for k, v in spans.items() if len(v) > 1}
    return {
        "n_blocks": len(spans),
        "n_blocks_spanning_splits": len(bad),
        "clean": not bad,
        "examples": list(bad.items())[:3],
    }
