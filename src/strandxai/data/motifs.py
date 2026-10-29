"""Motif occurrence search, labelling, and coordinate algebra.

Labels are defined strand-symmetrically: a sequence is positive when it contains
the motif *or* its reverse complement. That definition is what makes the
reverse-complement transformation label-preserving by construction.
"""

from __future__ import annotations

import numpy as np

from strandxai.data.alphabet import ALPHABET, reverse_complement, validate_sequence

FORWARD = "+"
REVERSE = "-"


def flip_strand(strand: str) -> str:
    """Map ``+`` to ``-`` and vice versa."""
    if strand == FORWARD:
        return REVERSE
    if strand == REVERSE:
        return FORWARD
    raise ValueError(f"unknown strand {strand!r}")


def find_all(seq: str, pattern: str) -> list[int]:
    """Zero-based start offsets of every (possibly overlapping) match."""
    validate_sequence(seq)
    validate_sequence(pattern)
    starts: list[int] = []
    start = seq.find(pattern)
    while start != -1:
        starts.append(start)
        start = seq.find(pattern, start + 1)
    return starts


def motif_occurrences(seq: str, motif: str) -> list[tuple[int, str]]:
    """All occurrences of ``motif`` or its reverse complement in ``seq``.

    Returns ``(start, strand)`` pairs sorted by start, where ``+`` means the
    motif itself was found and ``-`` means its reverse complement was.
    """
    rc_motif = reverse_complement(motif)
    hits = [(s, FORWARD) for s in find_all(seq, motif)]
    if rc_motif != motif:
        hits += [(s, REVERSE) for s in find_all(seq, rc_motif)]
    return sorted(hits)


def contains_motif(seq: str, motif: str) -> bool:
    """True if ``seq`` contains the motif or its reverse complement."""
    return bool(motif_occurrences(seq, motif))


def label_sequence(seq: str, motif: str) -> int:
    """Ground-truth label: 1 if the motif (either orientation) is present."""
    return int(contains_motif(seq, motif))


def rc_interval(start: int, length: int, seq_length: int) -> tuple[int, int]:
    """Map a zero-based half-open interval onto the reverse complement.

    An interval ``[start, start + length)`` of a sequence of length
    ``seq_length`` maps to ``[seq_length - start - length, seq_length - start)``
    in the reverse complement. The mapping is its own inverse.
    """
    if length <= 0:
        raise ValueError(f"length must be positive, got {length}")
    if start < 0 or start + length > seq_length:
        raise ValueError(
            f"interval [{start}, {start + length}) is out of bounds for "
            f"sequence of length {seq_length}"
        )
    rc_start = seq_length - start - length
    return rc_start, rc_start + length


def strand_of(seq: str, start: int, motif: str) -> str:
    """Which orientation of ``motif`` sits at ``start``; raises if neither does."""
    segment = seq[start : start + len(motif)]
    if segment == motif:
        return FORWARD
    if segment == reverse_complement(motif):
        return REVERSE
    raise ValueError(f"no motif occurrence at offset {start}: found {segment!r}")


def shuffled_segment(
    rng: np.random.Generator, segment: str, motif: str, max_tries: int = 256
) -> str | None:
    """A permutation of ``segment`` that is neither the motif nor its RC.

    The permutation preserves the nucleotide multiset exactly, which is what
    makes the matched negative control composition-identical to its positive.
    Returns ``None`` if no admissible permutation was drawn in ``max_tries``.
    """
    validate_sequence(segment)
    rc_motif = reverse_complement(motif)
    bases = np.array(list(segment))
    for _ in range(max_tries):
        candidate = "".join(rng.permutation(bases))
        if candidate in (motif, rc_motif):
            continue
        return candidate
    return None


def motif_composition_is_balanced(motif: str) -> bool:
    """True if the motif uses every base of the alphabet equally often."""
    counts = [motif.count(base) for base in ALPHABET]
    return len(set(counts)) == 1
