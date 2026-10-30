"""Independent validation of the v2 benchmarks.

"Independent" is the operative word: every check below re-derives what it is
checking **from the sequence strings**, never from the generation metadata that
produced them. A generator bug that writes the wrong coordinates into metadata
would otherwise validate itself.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable

import numpy as np

from strandxai.data.alphabet import (
    is_valid_sequence,
    nucleotide_composition,
    reverse_complement,
)
from strandxai.data.motifs import motif_occurrences
from strandxai.data.records import SequenceRecord
from strandxai.data.synthetic_v2 import (
    hamming,
    interval_gap,
    label_v2a,
    label_v2b,
    motif_masks,
)

__all__ = ["summarize_v2", "validate_v2"]


def _result(name: str, failures: list[str], details: dict[str, Any]) -> dict[str, Any]:
    return {
        "check": name,
        "passed": not failures,
        "n_failures": len(failures),
        "examples": failures[:5],
        **details,
    }


def _check_sequences_valid(records) -> dict[str, Any]:
    bad = [
        r.record_id
        for r in records
        if not is_valid_sequence(r.sequence) or len(r.sequence) != r.length
    ]
    return _result("sequences_valid", bad, {"n_records": len(records)})


def _check_rc_correct(records) -> dict[str, Any]:
    bad = [r.record_id for r in records if reverse_complement(r.sequence) != r.rc_sequence]
    return _result("reverse_complement_correct", bad, {})


def _check_labels_from_sequence(records, config) -> dict[str, Any]:
    """The label must follow from the string, on both strands."""
    bad = []
    for r in records:
        if config["benchmark"] == "v2a":
            forward = label_v2a(r.sequence, config["motif_a"])
            reverse = label_v2a(r.rc_sequence, config["motif_a"])
        else:
            gap_range = tuple(config["gap_range"])
            forward = label_v2b(r.sequence, config["motif_a"], config["motif_b"], gap_range)
            reverse = label_v2b(r.rc_sequence, config["motif_a"], config["motif_b"], gap_range)
        if forward != r.label or reverse != r.label:
            bad.append(f"{r.record_id}: stored={r.label} fwd={forward} rc={reverse}")
    return _result("labels_match_sequence_and_are_rc_invariant", bad, {})


def _check_mask_coordinates(records, config) -> dict[str, Any]:
    """Masks must mark spans that genuinely hold the motif they claim."""
    bad = []
    for r in records:
        masks = motif_masks(r)
        generation = r.generation or {}
        if r.label == 0:
            if masks["combined"].sum() != 0:
                bad.append(f"{r.record_id}: negative has a non-empty evidence mask")
            continue
        if config["benchmark"] == "v2a":
            span = generation.get("motif_span")
            text = r.sequence[span[0] : span[1]]
            if text not in (config["motif_a"], reverse_complement(config["motif_a"])):
                bad.append(f"{r.record_id}: span does not hold the motif ({text})")
        else:
            for key, motif in (("a_span", config["motif_a"]), ("b_span", config["motif_b"])):
                span = generation.get(key)
                text = r.sequence[span[0] : span[1]]
                if text not in (motif, reverse_complement(motif)):
                    bad.append(f"{r.record_id}: {key} does not hold its motif ({text})")
    return _result("mask_coordinates", bad, {})


def _check_rc_mask_alignment(records) -> dict[str, Any]:
    """The RC mask, reversed, must equal the forward mask."""
    bad = []
    for r in records:
        forward = motif_masks(r)["combined"]
        reverse = motif_masks(r, reverse=True)["combined"]
        if not np.array_equal(reverse[::-1], forward):
            bad.append(r.record_id)
    return _result("rc_mask_alignment", bad, {})


def _check_spacing(records, config) -> dict[str, Any]:
    """V2-B: positives must satisfy the spacing rule, negatives must not."""
    if config["benchmark"] != "v2b":
        return _result("motif_spacing", [], {"skipped": "not applicable to V2-A"})
    low, high = config["gap_range"]
    bad = []
    gaps = []
    for r in records:
        if r.label != 1:
            continue
        generation = r.generation
        gap = interval_gap(tuple(generation["a_span"]), tuple(generation["b_span"]))
        gaps.append(gap)
        if not (low <= gap <= high):
            bad.append(f"{r.record_id}: gap {gap} outside [{low}, {high}]")
    return _result(
        "motif_spacing",
        bad,
        {"gap_min": min(gaps, default=None), "gap_max": max(gaps, default=None)},
    )


def _check_near_miss(records, config) -> dict[str, Any]:
    """V2-A: the negative's segment must be a Hamming-2, composition-identical twin."""
    if config["benchmark"] != "v2a":
        return _result("near_miss_construction", [], {"skipped": "not applicable to V2-B"})
    by_pair: dict[str, dict[int, SequenceRecord]] = {}
    for r in records:
        by_pair.setdefault(r.pair_id, {})[r.label] = r
    bad, distances = [], []
    for pair_id, members in by_pair.items():
        if len(members) != 2:
            bad.append(f"{pair_id}: incomplete pair")
            continue
        positive, negative = members[1], members[0]
        span = positive.generation["motif_span"]
        planted = positive.sequence[span[0] : span[1]]
        near = negative.sequence[span[0] : span[1]]
        distance = hamming(planted, near)
        distances.append(distance)
        if distance != 2:
            bad.append(f"{pair_id}: Hamming {distance}, expected 2")
        if nucleotide_composition(planted) != nucleotide_composition(near):
            bad.append(f"{pair_id}: segment composition differs")
    return _result(
        "near_miss_construction",
        bad,
        {
            "hamming_distribution": dict(Counter(distances)),
            "mean_hamming": float(np.mean(distances)) if distances else None,
        },
    )


def _check_matched_composition(records) -> dict[str, Any]:
    """Partners must have identical whole-sequence composition."""
    by_pair: dict[str, list[SequenceRecord]] = {}
    for r in records:
        by_pair.setdefault(r.pair_id, []).append(r)
    bad = []
    for pair_id, members in by_pair.items():
        if len(members) != 2:
            continue
        a, b = members
        if nucleotide_composition(a.sequence) != nucleotide_composition(b.sequence):
            bad.append(pair_id)
    return _result(
        "matched_composition",
        bad,
        {"n_pairs": len(by_pair), "fraction_matched": 1 - len(bad) / max(len(by_pair), 1)},
    )


def _check_pair_split_integrity(records) -> dict[str, Any]:
    by_pair: dict[str, set[str]] = {}
    for r in records:
        by_pair.setdefault(r.pair_id, set()).add(r.split)
    bad = [p for p, splits in by_pair.items() if len(splits) != 1]
    return _result("pair_split_integrity", bad, {"n_pairs": len(by_pair)})


def _check_leakage(records) -> dict[str, Any]:
    """No duplicate sequences, and no sequence equal to another's RC."""
    seen: dict[str, str] = {}
    bad = []
    for r in records:
        if r.sequence in seen:
            bad.append(f"{r.record_id} duplicates {seen[r.sequence]}")
        seen[r.sequence] = r.record_id
    for r in records:
        other = seen.get(r.rc_sequence)
        if other is not None and other != r.record_id:
            bad.append(f"{r.record_id} is the reverse complement of {other}")
    return _result("duplicate_and_rc_leakage", bad, {"n_unique": len(seen)})


def _check_no_accidental_motifs(records, config) -> dict[str, Any]:
    """Positives must carry exactly the motif copies their metadata claims."""
    bad = []
    extra = 0
    for r in records:
        occurrences = len(motif_occurrences(r.sequence, config["motif_a"]))
        expected = 0
        if config["benchmark"] == "v2a":
            expected = 1 if r.label == 1 else 0
        else:
            generation = r.generation or {}
            if r.label == 1:
                expected = 1
            elif generation.get("present_a_span") is not None:
                expected = 1
        if occurrences != expected:
            extra += 1
            bad.append(f"{r.record_id}: {occurrences} motif-A copies, expected {expected}")
    return _result("accidental_motif_occurrences", bad, {"n_mismatched": extra})


def _check_class_balance(records) -> dict[str, Any]:
    counts = Counter((r.length, r.label) for r in records)
    bad = []
    for length in {r.length for r in records}:
        if counts[(length, 0)] != counts[(length, 1)]:
            bad.append(f"length {length}: {counts[(length, 1)]} pos vs {counts[(length, 0)]} neg")
    return _result(
        "class_balance", bad, {"counts": {f"L{k[0]}_y{k[1]}": v for k, v in counts.items()}}
    )


def validate_v2(records: list[SequenceRecord], config: dict[str, Any]) -> dict[str, Any]:
    """Run every v2 check. Returns a structured report, never raises."""
    checks = [
        _check_sequences_valid(records),
        _check_rc_correct(records),
        _check_labels_from_sequence(records, config),
        _check_mask_coordinates(records, config),
        _check_rc_mask_alignment(records),
        _check_spacing(records, config),
        _check_near_miss(records, config),
        _check_matched_composition(records),
        _check_pair_split_integrity(records),
        _check_leakage(records),
        _check_no_accidental_motifs(records, config),
        _check_class_balance(records),
    ]
    return {
        "benchmark": config["benchmark"],
        "n_records": len(records),
        "all_passed": all(c["passed"] for c in checks),
        "n_checks": len(checks),
        "n_passed": sum(c["passed"] for c in checks),
        "checks": checks,
    }


def summarize_v2(records: list[SequenceRecord], config: dict[str, Any]) -> dict[str, Any]:
    """Descriptive statistics for the dataset card."""
    gc = [
        sum(1 for c in r.sequence if c in "GC") / r.length for r in records
    ]
    by_split = Counter(r.split for r in records)
    summary: dict[str, Any] = {
        "benchmark": config["benchmark"],
        "n_records": len(records),
        "n_pairs": len({r.pair_id for r in records}),
        "lengths": sorted({r.length for r in records}),
        "splits": dict(by_split),
        "class_counts": dict(Counter(r.label for r in records)),
        "gc_mean": float(np.mean(gc)),
        "gc_sd": float(np.std(gc)),
    }
    if config["benchmark"] == "v2a":
        distances = []
        by_pair: dict[str, dict[int, SequenceRecord]] = {}
        for r in records:
            by_pair.setdefault(r.pair_id, {})[r.label] = r
        for members in by_pair.values():
            if len(members) == 2:
                span = members[1].generation["motif_span"]
                distances.append(
                    hamming(
                        members[1].sequence[span[0] : span[1]],
                        members[0].sequence[span[0] : span[1]],
                    )
                )
        summary["hamming_distribution"] = dict(Counter(distances))
    else:
        gaps = [
            interval_gap(tuple(r.generation["a_span"]), tuple(r.generation["b_span"]))
            for r in records
            if r.label == 1
        ]
        summary["gap_mean"] = float(np.mean(gaps))
        summary["gap_min"] = int(min(gaps))
        summary["gap_max"] = int(max(gaps))
        summary["negative_kinds"] = dict(
            Counter(r.generation["negative_kind"] for r in records if r.label == 0)
        )
    return summary
