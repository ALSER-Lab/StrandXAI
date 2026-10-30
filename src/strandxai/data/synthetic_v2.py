"""Harder benchmark conditions for StrandXAI (Step 5), version ``v2``.

Step 4 ended with a measurement problem rather than a finding: on ``v1`` every
attribution method localized the motif at 0.95–1.00 precision@8 and all their
faithfulness confidence intervals overlapped. A reordering of statistically
indistinguishable scores is not strong evidence about evaluators, so the
benchmark has to be able to separate good explanations from each other before
the evaluator question can be asked properly.

Two conditions, generated and reported separately. ``v1`` is untouched and
stays reproducible.

**V2-A — hard negatives.** The negative carries a *near-miss* of the motif at
the same span: two positions transposed. A transposition is the key choice —
it changes the sequence at exactly two positions (Hamming distance 2) while
leaving the nucleotide multiset **identical**, so the positive and its negative
partner have the same composition not only globally but inside the planted
segment itself. Nothing short of recognising the exact motif order separates
the classes.

**V2-B — interacting motifs.** A sequence is positive when motif A *and* motif
B are both present with a gap inside a defined interval. Negatives are A-only,
B-only, or both-with-wrong-spacing in equal proportion, so neither motif alone
carries the label and the rule is genuinely an interaction. The gap is defined
between genomic intervals, which makes it invariant under reverse
complementation, so the label is too.

Labels are always re-derived **from the sequence string**, never trusted from
generation metadata; :func:`label_v2a` and :func:`label_v2b` are the single
source of truth and the validation layer re-runs them on every record.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator

import numpy as np

from strandxai.data.alphabet import random_sequence, reverse_complement
from strandxai.data.motifs import motif_occurrences, rc_interval
from strandxai.data.records import SequenceRecord
from strandxai.data.splits import assign_pair_splits

__all__ = [
    "MOTIF_A",
    "MOTIF_B",
    "SyntheticV2Config",
    "evidence_mask",
    "generate_v2",
    "hamming",
    "interval_gap",
    "label_v2a",
    "label_v2b",
    "motif_masks",
    "near_miss_variant",
]

#: Reused from v1 so V2-A differences are attributable to the negatives alone.
MOTIF_A = "ACGTTGCA"
#: Second family for V2-B. Non-palindromic, and not a rotation of MOTIF_A.
MOTIF_B = "TGACCATG"


def hamming(a: str, b: str) -> int:
    if len(a) != len(b):
        raise ValueError(f"length mismatch: {len(a)} vs {len(b)}")
    return sum(1 for x, y in zip(a, b) if x != y)


def near_miss_variant(
    rng: np.random.Generator, motif: str, *, max_tries: int = 256
) -> str | None:
    """A two-position transposition of ``motif``.

    Swapping two positions that hold *different* bases changes the string at
    exactly those two positions, so the Hamming distance is exactly 2 while the
    nucleotide multiset is unchanged. The result must be neither the motif nor
    its reverse complement; ``None`` if no admissible swap was found.
    """
    rc_motif = reverse_complement(motif)
    k = len(motif)
    for _ in range(max_tries):
        i, j = rng.choice(k, size=2, replace=False)
        if motif[i] == motif[j]:
            continue  # a no-op swap
        chars = list(motif)
        chars[i], chars[j] = chars[j], chars[i]
        candidate = "".join(chars)
        if candidate in (motif, rc_motif):
            continue
        return candidate
    return None


def interval_gap(a: tuple[int, int], b: tuple[int, int]) -> int:
    """Gap between two half-open intervals, or ``-1`` if they overlap.

    Defined on genomic coordinates, so reverse complementation — which maps
    ``[s, s+k)`` to ``[L-s-k, L-s)`` and reverses their order — leaves it
    unchanged. That invariance is what makes the V2-B label strand-invariant,
    and it is asserted directly in the tests.
    """
    (a1, a2), (b1, b2) = a, b
    if a2 <= b1:
        return b1 - a2
    if b2 <= a1:
        return a1 - b2
    return -1


def label_v2a(sequence: str, motif: str) -> int:
    """Positive iff the exact motif occurs on either strand."""
    return int(bool(motif_occurrences(sequence, motif)))


def label_v2b(
    sequence: str, motif_a: str, motif_b: str, gap_range: tuple[int, int]
) -> int:
    """Positive iff some A-occurrence and B-occurrence sit at a valid gap.

    Derived from the string alone. Every occurrence of either motif on either
    strand is considered, so a sequence that happens to acquire a second copy
    during generation is labelled by what it actually contains.
    """
    low, high = gap_range
    a_spans = [(s, s + len(motif_a)) for s, _ in motif_occurrences(sequence, motif_a)]
    b_spans = [(s, s + len(motif_b)) for s, _ in motif_occurrences(sequence, motif_b)]
    for a in a_spans:
        for b in b_spans:
            gap = interval_gap(a, b)
            if gap >= 0 and low <= gap <= high:
                return 1
    return 0


@dataclass(frozen=True)
class SyntheticV2Config:
    """Everything that determines a v2 dataset bit-for-bit."""

    benchmark: str = "v2a"  # "v2a" or "v2b"
    motif_a: str = MOTIF_A
    motif_b: str = MOTIF_B
    gap_range: tuple[int, int] = (10, 30)
    lengths: tuple[int, ...] = (150, 300)
    n_per_length: int = 2000
    seed: int = 2026
    split_fractions: tuple[float, float, float] = (0.70, 0.15, 0.15)
    version: str = "v2"
    max_attempts_per_pair: int = 2000

    def __post_init__(self) -> None:
        if self.benchmark not in ("v2a", "v2b"):
            raise ValueError(f"unknown benchmark {self.benchmark!r}")
        for motif in (self.motif_a, self.motif_b):
            if reverse_complement(motif) == motif:
                raise ValueError(f"motif {motif!r} is its own reverse complement")
        if self.benchmark == "v2b":
            if self.motif_a == self.motif_b or self.motif_a == reverse_complement(
                self.motif_b
            ):
                raise ValueError("V2-B needs two distinguishable motif families")
            low, high = self.gap_range
            if low < 0 or high < low:
                raise ValueError(f"invalid gap range {self.gap_range}")
        if self.n_per_length % 2:
            raise ValueError("n_per_length must be even")

    @property
    def n_pairs_per_length(self) -> int:
        return self.n_per_length // 2

    @property
    def dataset_version(self) -> str:
        return f"{self.version}{self.benchmark[-1]}"  # v2a / v2b

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark": self.benchmark,
            "motif_a": self.motif_a,
            "motif_a_reverse_complement": reverse_complement(self.motif_a),
            "motif_b": self.motif_b if self.benchmark == "v2b" else None,
            "motif_b_reverse_complement": (
                reverse_complement(self.motif_b) if self.benchmark == "v2b" else None
            ),
            "gap_range": list(self.gap_range) if self.benchmark == "v2b" else None,
            "lengths": list(self.lengths),
            "n_per_length": self.n_per_length,
            "seed": self.seed,
            "split_fractions": list(self.split_fractions),
            "version": self.version,
            "max_attempts_per_pair": self.max_attempts_per_pair,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "SyntheticV2Config":
        known = {
            "benchmark", "motif_a", "motif_b", "gap_range", "lengths",
            "n_per_length", "seed", "split_fractions", "version",
            "max_attempts_per_pair",
        }
        kwargs = {k: v for k, v in payload.items() if k in known}
        for key in ("lengths", "split_fractions", "gap_range"):
            if key in kwargs and kwargs[key] is not None:
                kwargs[key] = tuple(kwargs[key])
        return cls(**kwargs)


def _length_rng(seed: int, length: int, benchmark: str) -> np.random.Generator:
    """Independent stream per (length, benchmark) so one cannot perturb another."""
    tag = sum(ord(c) for c in benchmark)
    return np.random.default_rng([seed, length, tag])


# --------------------------------------------------------------------- V2-A


def _draw_v2a_pair(
    rng: np.random.Generator, config: SyntheticV2Config, length: int, index: int
) -> dict[str, Any]:
    motif = config.motif_a
    k = len(motif)
    rc_motif = reverse_complement(motif)
    rejections = {"background": 0, "junction": 0, "near_miss": 0, "negative_motif": 0}

    for attempt in range(1, config.max_attempts_per_pair + 1):
        background = random_sequence(rng, length)
        if motif_occurrences(background, motif):
            rejections["background"] += 1
            continue

        start = int(rng.integers(0, length - k + 1))
        strand = "+" if bool(rng.integers(0, 2)) else "-"
        planted = motif if strand == "+" else rc_motif
        positive = background[:start] + planted + background[start + k :]
        if motif_occurrences(positive, motif) != [(start, strand)]:
            rejections["junction"] += 1
            continue

        near_miss = near_miss_variant(rng, planted)
        if near_miss is None:
            rejections["near_miss"] += 1
            continue
        negative = background[:start] + near_miss + background[start + k :]
        if label_v2a(negative, motif):
            # The swap, or its junction with the background, recreated the motif.
            rejections["negative_motif"] += 1
            continue

        return {
            "index": index,
            "length": length,
            "positive": positive,
            "negative": negative,
            "start": start,
            "end": start + k,
            "strand": strand,
            "planted": planted,
            "near_miss": near_miss,
            "hamming": hamming(planted, near_miss),
            "attempts": attempt,
            "rejections": rejections,
        }

    raise RuntimeError(
        f"V2-A pair {index} at length {length} failed after "
        f"{config.max_attempts_per_pair} attempts ({rejections})"
    )


# --------------------------------------------------------------------- V2-B

_NEGATIVE_KINDS = ("a_only", "b_only", "bad_spacing")


def _plant(sequence: str, span: tuple[int, int], text: str) -> str:
    return sequence[: span[0]] + text + sequence[span[1] :]


def _swap_segments(
    sequence: str, first: tuple[int, int], second: tuple[int, int]
) -> str | None:
    """Exchange two equal-length, non-overlapping segments.

    A swap rather than a rewrite: moving motif B by overwriting one region and
    restoring background at another changes the nucleotide multiset, which
    would let a classifier separate the classes on composition alone. Swapping
    the two segments preserves the multiset exactly.
    """
    (a1, a2), (b1, b2) = sorted([first, second])
    if a2 - a1 != b2 - b1 or a2 > b1:
        return None
    return sequence[:a1] + sequence[b1:b2] + sequence[a2:b1] + sequence[a1:a2] + sequence[b2:]


def _draw_v2b_pair(
    rng: np.random.Generator, config: SyntheticV2Config, length: int, index: int
) -> dict[str, Any]:
    motif_a, motif_b = config.motif_a, config.motif_b
    ka, kb = len(motif_a), len(motif_b)
    low, high = config.gap_range
    rejections = {
        "background": 0, "layout": 0, "junction": 0,
        "positive_label": 0, "negative_label": 0, "negative_junction": 0,
    }
    # Rotate the negative kind so all three appear in equal proportion.
    kind = _NEGATIVE_KINDS[index % len(_NEGATIVE_KINDS)]

    def _counts(sequence: str) -> tuple[int, int]:
        return (
            len(motif_occurrences(sequence, motif_a)),
            len(motif_occurrences(sequence, motif_b)),
        )

    for attempt in range(1, config.max_attempts_per_pair + 1):
        background = random_sequence(rng, length)
        if motif_occurrences(background, motif_a) or motif_occurrences(
            background, motif_b
        ):
            rejections["background"] += 1
            continue

        gap = int(rng.integers(low, high + 1))
        span = ka + gap + kb
        if span > length:
            rejections["layout"] += 1
            continue
        a_start = int(rng.integers(0, length - span + 1))
        b_start = a_start + ka + gap
        a_strand = "+" if bool(rng.integers(0, 2)) else "-"
        b_strand = "+" if bool(rng.integers(0, 2)) else "-"
        a_text = motif_a if a_strand == "+" else reverse_complement(motif_a)
        b_text = motif_b if b_strand == "+" else reverse_complement(motif_b)

        positive = _plant(
            _plant(background, (a_start, a_start + ka), a_text),
            (b_start, b_start + kb),
            b_text,
        )
        # Exactly one copy of each motif, or the stored spans would not be the
        # complete ground truth. Junctions with the background can create a
        # second occurrence, so this is checked rather than assumed.
        if _counts(positive) != (1, 1):
            rejections["junction"] += 1
            continue
        if label_v2b(positive, motif_a, motif_b, config.gap_range) != 1:
            rejections["positive_label"] += 1
            continue

        # --- the matched negative: same background, composition preserved ---
        if kind == "a_only":
            filler = near_miss_variant(rng, b_text)
            if filler is None:
                rejections["layout"] += 1
                continue
            negative = _plant(positive, (b_start, b_start + kb), filler)
            neg_a_span, neg_b_span = (a_start, a_start + ka), None
            expected = (1, 0)
        elif kind == "b_only":
            filler = near_miss_variant(rng, a_text)
            if filler is None:
                rejections["layout"] += 1
                continue
            negative = _plant(positive, (a_start, a_start + ka), filler)
            neg_a_span, neg_b_span = None, (b_start, b_start + kb)
            expected = (0, 1)
        else:  # bad_spacing: both motifs present, gap outside the valid window
            bad_gap = int(rng.integers(high + 1, high + 1 + max(high, 20)))
            new_b_start = a_start + ka + bad_gap
            if new_b_start + kb > length:
                new_b_start = a_start - bad_gap - kb
                if new_b_start < 0:
                    rejections["layout"] += 1
                    continue
            moved = _swap_segments(
                positive, (b_start, b_start + kb), (new_b_start, new_b_start + kb)
            )
            if moved is None:
                rejections["layout"] += 1
                continue
            negative = moved
            neg_a_span, neg_b_span = (a_start, a_start + ka), (new_b_start, new_b_start + kb)
            expected = (1, 1)

        if _counts(negative) != expected:
            rejections["negative_junction"] += 1
            continue
        if label_v2b(negative, motif_a, motif_b, config.gap_range) != 0:
            rejections["negative_label"] += 1
            continue

        return {
            "index": index,
            "length": length,
            "positive": positive,
            "negative": negative,
            "a_span": (a_start, a_start + ka),
            "b_span": (b_start, b_start + kb),
            "a_strand": a_strand,
            "b_strand": b_strand,
            "gap": gap,
            "negative_kind": kind,
            "negative_a_span": neg_a_span,
            "negative_b_span": neg_b_span,
            "attempts": attempt,
            "rejections": rejections,
        }

    raise RuntimeError(
        f"V2-B pair {index} at length {length} failed after "
        f"{config.max_attempts_per_pair} attempts ({rejections})"
    )


# ------------------------------------------------------------------ records


def _record(
    *,
    record_id: str,
    pair_id: str,
    role: str,
    split: str,
    label: int,
    length: int,
    sequence: str,
    primary_span: tuple[int, int] | None,
    strand: str | None,
    generation: dict[str, Any],
) -> SequenceRecord:
    rc_sequence = reverse_complement(sequence)
    if primary_span is not None:
        start, end = primary_span
        rc_start, rc_end = rc_interval(start, end - start, length)
        rc_strand = "-" if strand == "+" else "+"
    else:
        start = end = rc_start = rc_end = None
        rc_strand = None
    return SequenceRecord(
        record_id=record_id,
        pair_id=pair_id,
        role=role,
        split=split,
        label=label,
        length=length,
        sequence=sequence,
        rc_sequence=rc_sequence,
        segment_start=generation.get("segment_start", start if start is not None else 0),
        segment_end=generation.get("segment_end", end if end is not None else 0),
        rc_segment_start=rc_start if rc_start is not None else 0,
        rc_segment_end=rc_end if rc_end is not None else 0,
        motif_start=start,
        motif_end=end,
        motif_strand=strand,
        rc_motif_start=rc_start,
        rc_motif_end=rc_end,
        rc_motif_strand=rc_strand,
        generation=generation,
    )


def _rc_span(span: tuple[int, int] | None, length: int) -> list[int] | None:
    if span is None:
        return None
    start, end = span
    return list(rc_interval(start, end - start, length))


def motif_masks(record: SequenceRecord, *, reverse: bool = False) -> dict[str, np.ndarray]:
    """Per-motif and combined evidence masks for a v2 record.

    For V2-B the combined mask is the **union** of the two motif spans. It
    marks where the label-determining evidence sits, but the classification
    rule is an *interaction* between the two spans: neither span alone makes
    the sequence positive, so the positions are not independently causal.
    Treating the union as eight-plus-eight independent causal positions is the
    error this function's docstring exists to prevent.
    """
    generation = record.generation or {}
    length = record.length
    masks: dict[str, np.ndarray] = {}
    key = "rc_" if reverse else ""

    def _mask(span) -> np.ndarray:
        mask = np.zeros(length, dtype=np.int8)
        if span is not None:
            mask[span[0] : span[1]] = 1
        return mask

    if generation.get("benchmark") == "v2b":
        a = generation.get(f"{key}a_span")
        b = generation.get(f"{key}b_span")
        masks["motif_a"] = _mask(a)
        masks["motif_b"] = _mask(b)
        masks["combined"] = np.clip(masks["motif_a"] + masks["motif_b"], 0, 1)
    else:
        span = generation.get(f"{key}motif_span")
        masks["motif_a"] = _mask(span)
        masks["combined"] = masks["motif_a"].copy()
    return masks


def evidence_mask(record: SequenceRecord, *, reverse: bool = False) -> np.ndarray:
    """The combined ground-truth evidence mask (zeros for negatives)."""
    return motif_masks(record, reverse=reverse)["combined"]


def generate_v2(config: SyntheticV2Config) -> dict[str, Any]:
    """Generate one v2 benchmark condition. Pure function of the config."""
    records: list[SequenceRecord] = []
    stats: dict[str, Any] = {"per_length": {}}

    for length in config.lengths:
        rng = _length_rng(config.seed, length, config.benchmark)
        drafts = []
        for index in range(config.n_pairs_per_length):
            if config.benchmark == "v2a":
                drafts.append(_draw_v2a_pair(rng, config, length, index))
            else:
                drafts.append(_draw_v2b_pair(rng, config, length, index))

        # Splits are assigned at the *pair* level, so a positive and its
        # matched negative never land on opposite sides of the split.
        pair_ids = [
            f"L{length}-{config.benchmark}-p{d['index']:05d}" for d in drafts
        ]
        split_of = assign_pair_splits(rng, pair_ids, config.split_fractions)

        for draft, pair_id in zip(drafts, pair_ids):
            split = split_of[pair_id]
            if config.benchmark == "v2a":
                span = (draft["start"], draft["end"])
                shared = {
                    "benchmark": "v2a",
                    "motif": config.motif_a,
                    "near_miss": draft["near_miss"],
                    "hamming_distance": draft["hamming"],
                    "attempts": draft["attempts"],
                    "segment_start": draft["start"],
                    "segment_end": draft["end"],
                }
                records.append(
                    _record(
                        record_id=f"{pair_id}-pos", pair_id=pair_id, role="positive",
                        split=split, label=1, length=length,
                        sequence=draft["positive"], primary_span=span,
                        strand=draft["strand"],
                        generation={
                            **shared, "motif_span": list(span),
                            "rc_motif_span": _rc_span(span, length),
                        },
                    )
                )
                records.append(
                    _record(
                        record_id=f"{pair_id}-neg", pair_id=pair_id, role="negative",
                        split=split, label=0, length=length,
                        sequence=draft["negative"], primary_span=None, strand=None,
                        generation={
                            **shared, "motif_span": None, "rc_motif_span": None,
                            "near_miss_span": list(span),
                            "rc_near_miss_span": _rc_span(span, length),
                        },
                    )
                )
            else:
                a, b = draft["a_span"], draft["b_span"]
                shared = {
                    "benchmark": "v2b",
                    "motif_a": config.motif_a,
                    "motif_b": config.motif_b,
                    "gap_range": list(config.gap_range),
                    "gap": draft["gap"],
                    "negative_kind": draft["negative_kind"],
                    "attempts": draft["attempts"],
                }
                records.append(
                    _record(
                        record_id=f"{pair_id}-pos", pair_id=pair_id, role="positive",
                        split=split, label=1, length=length,
                        sequence=draft["positive"], primary_span=a,
                        strand=draft["a_strand"],
                        generation={
                            **shared,
                            "a_span": list(a), "b_span": list(b),
                            "rc_a_span": _rc_span(a, length),
                            "rc_b_span": _rc_span(b, length),
                            "a_strand": draft["a_strand"], "b_strand": draft["b_strand"],
                            "segment_start": min(a[0], b[0]),
                            "segment_end": max(a[1], b[1]),
                        },
                    )
                )
                na, nb = draft["negative_a_span"], draft["negative_b_span"]
                records.append(
                    _record(
                        record_id=f"{pair_id}-neg", pair_id=pair_id, role="negative",
                        split=split, label=0, length=length,
                        sequence=draft["negative"], primary_span=None, strand=None,
                        generation={
                            **shared,
                            # A negative carries no label-determining evidence,
                            # so its masks are empty even where a motif is
                            # present: the label follows from the *absence* of
                            # a valid A-B pairing, not from any one position.
                            "a_span": None, "b_span": None,
                            "rc_a_span": None, "rc_b_span": None,
                            "present_a_span": list(na) if na else None,
                            "present_b_span": list(nb) if nb else None,
                            "segment_start": min(a[0], b[0]),
                            "segment_end": max(a[1], b[1]),
                        },
                    )
                )

        stats["per_length"][str(length)] = {
            "pairs": len(drafts),
            "mean_attempts": float(np.mean([d["attempts"] for d in drafts])),
            "max_attempts": int(max(d["attempts"] for d in drafts)),
        }
        if config.benchmark == "v2a":
            stats["per_length"][str(length)]["mean_hamming"] = float(
                np.mean([d["hamming"] for d in drafts])
            )
        else:
            stats["per_length"][str(length)]["gap_mean"] = float(
                np.mean([d["gap"] for d in drafts])
            )
            kinds: dict[str, int] = {}
            for d in drafts:
                kinds[d["negative_kind"]] = kinds.get(d["negative_kind"], 0) + 1
            stats["per_length"][str(length)]["negative_kinds"] = kinds

    return {"config": config.to_dict(), "records": records, "statistics": stats}
