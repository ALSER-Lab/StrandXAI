"""Programmatic validation of a generated dataset.

Every check re-derives its expectation from the sequences themselves rather
than trusting the generator's bookkeeping, so a bug in the generator shows up
here instead of propagating into model training and XAI evaluation.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from typing import Any, Callable, Iterable

from strandxai.data.alphabet import (
    nucleotide_composition,
    reverse_complement,
    validate_sequence,
)
from strandxai.data.motifs import label_sequence, motif_occurrences, rc_interval
from strandxai.data.records import NEGATIVE_ROLE, POSITIVE_ROLE, SequenceRecord
from strandxai.data.splits import SPLIT_NAMES
from strandxai.data.synthetic import SyntheticConfig

MAX_REPORTED_FAILURES = 5


def _result(name: str, failures: list[str], details: dict[str, Any]) -> dict[str, Any]:
    return {
        "check": name,
        "passed": not failures,
        "n_failures": len(failures),
        "examples": failures[:MAX_REPORTED_FAILURES],
        "details": details,
    }


def check_reverse_complement(
    records: list[SequenceRecord], config: SyntheticConfig
) -> dict[str, Any]:
    """1. Stored RC matches a recomputed RC, and RC is an involution."""
    failures = []
    for rec in records:
        validate_sequence(rec.sequence)
        expected = reverse_complement(rec.sequence)
        if rec.rc_sequence != expected:
            failures.append(f"{rec.record_id}: stored rc_sequence != reverse_complement")
        elif reverse_complement(rec.rc_sequence) != rec.sequence:
            failures.append(f"{rec.record_id}: reverse complement is not an involution")
    return _result("reverse_complement_correct_and_involutive", failures, {})


def check_lengths(
    records: list[SequenceRecord], config: SyntheticConfig
) -> dict[str, Any]:
    """2. Sequence, RC and the stored length field all agree with the config."""
    allowed = set(config.lengths)
    failures = []
    for rec in records:
        if rec.length not in allowed:
            failures.append(f"{rec.record_id}: length {rec.length} not in {sorted(allowed)}")
        elif not (len(rec.sequence) == len(rec.rc_sequence) == rec.length):
            failures.append(
                f"{rec.record_id}: len(seq)={len(rec.sequence)} "
                f"len(rc)={len(rec.rc_sequence)} field={rec.length}"
            )
    return _result("exact_sequence_lengths", failures, {"allowed": sorted(allowed)})


def check_labels(
    records: list[SequenceRecord], config: SyntheticConfig
) -> dict[str, Any]:
    """3. Labels recomputed from the sequence match, and the RC keeps the label."""
    failures = []
    for rec in records:
        recomputed = label_sequence(rec.sequence, config.motif)
        if recomputed != rec.label:
            failures.append(
                f"{rec.record_id}: stored label {rec.label} != recomputed {recomputed}"
            )
            continue
        rc_label = label_sequence(rec.rc_sequence, config.motif)
        if rc_label != rec.label:
            failures.append(
                f"{rec.record_id}: reverse complement label {rc_label} != {rec.label}"
            )
        expected_role = POSITIVE_ROLE if rec.label == 1 else NEGATIVE_ROLE
        if rec.role != expected_role:
            failures.append(f"{rec.record_id}: role {rec.role} inconsistent with label")
    return _result("labels_correct_and_rc_invariant", failures, {})


def check_class_balance(
    records: list[SequenceRecord], config: SyntheticConfig
) -> dict[str, Any]:
    """4. Positives and negatives are balanced overall and within every cell."""
    cells: dict[tuple[int, str], Counter] = defaultdict(Counter)
    overall: Counter = Counter()
    for rec in records:
        cells[(rec.length, rec.split)][rec.label] += 1
        overall[rec.label] += 1
    failures = []
    if overall[0] != overall[1]:
        failures.append(f"overall imbalance: {dict(overall)}")
    for (length, split), counter in sorted(cells.items()):
        if counter[0] != counter[1]:
            failures.append(f"length {length} split {split}: {dict(counter)}")
    details = {
        "overall": {str(k): v for k, v in sorted(overall.items())},
        "per_cell": {
            f"L{length}/{split}": {str(k): v for k, v in sorted(counter.items())}
            for (length, split), counter in sorted(cells.items())
        },
    }
    return _result("class_balance", failures, details)


def check_motif_coordinates(
    records: list[SequenceRecord], config: SyntheticConfig
) -> dict[str, Any]:
    """5. Coordinates locate the motif, and the RC mapping is exact."""
    motif = config.motif
    k = len(motif)
    rc_motif = reverse_complement(motif)
    failures = []
    for rec in records:
        occurrences = motif_occurrences(rec.sequence, motif)
        if rec.label == 0:
            if occurrences:
                failures.append(f"{rec.record_id}: negative contains {occurrences}")
            if rec.motif_start is not None or rec.rc_motif_start is not None:
                failures.append(f"{rec.record_id}: negative carries motif coordinates")
            continue

        if len(occurrences) != 1:
            failures.append(
                f"{rec.record_id}: expected exactly one occurrence, got {occurrences}"
            )
            continue
        start, strand = occurrences[0]
        if (rec.motif_start, rec.motif_strand) != (start, strand):
            failures.append(
                f"{rec.record_id}: stored ({rec.motif_start}, {rec.motif_strand}) "
                f"!= found ({start}, {strand})"
            )
            continue
        if rec.motif_end != start + k:
            failures.append(f"{rec.record_id}: motif_end {rec.motif_end} != {start + k}")
            continue

        expected_segment = motif if strand == "+" else rc_motif
        if rec.sequence[rec.motif_start : rec.motif_end] != expected_segment:
            failures.append(f"{rec.record_id}: sequence slice is not the motif")
            continue

        # The RC coordinates must be the analytic image of the forward ones and
        # must slice the reverse-complemented motif out of the RC sequence.
        expected_rc = rc_interval(start, k, rec.length)
        if (rec.rc_motif_start, rec.rc_motif_end) != expected_rc:
            failures.append(
                f"{rec.record_id}: rc interval {(rec.rc_motif_start, rec.rc_motif_end)} "
                f"!= analytic {expected_rc}"
            )
            continue
        rc_slice = rec.rc_sequence[rec.rc_motif_start : rec.rc_motif_end]
        if rc_slice != reverse_complement(expected_segment):
            failures.append(f"{rec.record_id}: rc slice {rc_slice} is not rc(motif)")
            continue
        if rec.rc_motif_strand == rec.motif_strand:
            failures.append(f"{rec.record_id}: rc strand was not flipped")
            continue
        # Round trip: mapping the rc interval back must restore the original.
        if rc_interval(rec.rc_motif_start, k, rec.length) != (start, start + k):
            failures.append(f"{rec.record_id}: rc coordinate mapping is not involutive")
    return _result("motif_coordinates_and_rc_mapping", failures, {"motif_length": k})


def check_pair_integrity(
    records: list[SequenceRecord], config: SyntheticConfig
) -> dict[str, Any]:
    """6. Each matched pair is complete and sits entirely in one split."""
    pairs: dict[str, list[SequenceRecord]] = defaultdict(list)
    for rec in records:
        pairs[rec.pair_id].append(rec)
    failures = []
    for pair_id, members in sorted(pairs.items()):
        if len(members) != 2:
            failures.append(f"{pair_id}: {len(members)} members, expected 2")
            continue
        if len({m.split for m in members}) != 1:
            failures.append(
                f"{pair_id}: split leakage {sorted(m.split for m in members)}"
            )
        if sorted(m.label for m in members) != [0, 1]:
            failures.append(f"{pair_id}: labels {sorted(m.label for m in members)}")
        if len({m.length for m in members}) != 1:
            failures.append(f"{pair_id}: members differ in length")
    return _result("no_matched_pair_leakage", failures, {"n_pairs": len(pairs)})


def check_duplicates(
    records: list[SequenceRecord], config: SyntheticConfig
) -> dict[str, Any]:
    """7. No sequence is duplicated, in either orientation, anywhere."""
    forward: dict[str, list[str]] = defaultdict(list)
    for rec in records:
        forward[rec.sequence].append(rec.record_id)
    failures = [
        f"duplicate sequence shared by {ids}" for ids in forward.values() if len(ids) > 1
    ]

    # A forward sequence equal to another record's RC would also leak content
    # across splits once reverse-complement augmentation is applied.
    rc_index: dict[str, list[str]] = defaultdict(list)
    for rec in records:
        rc_index[rec.rc_sequence].append(rec.record_id)
    cross = [seq for seq in forward if seq in rc_index and forward[seq] != rc_index[seq]]
    failures += [f"sequence of {forward[seq]} equals rc of {rc_index[seq]}" for seq in cross]

    splits_of: dict[str, set[str]] = defaultdict(set)
    for rec in records:
        splits_of[rec.sequence].add(rec.split)
    failures += [
        f"sequence appears in splits {sorted(s)}" for s in splits_of.values() if len(s) > 1
    ]
    return _result(
        "no_duplicate_sequences_across_splits",
        failures,
        {"n_unique_sequences": len(forward), "n_records": len(records)},
    )


def check_matched_composition(
    records: list[SequenceRecord], config: SyntheticConfig
) -> dict[str, Any]:
    """8. Matched pairs have byte-identical nucleotide composition."""
    pairs: dict[str, dict[str, SequenceRecord]] = defaultdict(dict)
    for rec in records:
        pairs[rec.pair_id][rec.role] = rec
    failures = []
    gc_deltas = []
    for pair_id, members in sorted(pairs.items()):
        pos = members.get(POSITIVE_ROLE)
        neg = members.get(NEGATIVE_ROLE)
        if pos is None or neg is None:
            failures.append(f"{pair_id}: incomplete pair")
            continue
        pos_comp = nucleotide_composition(pos.sequence)
        neg_comp = nucleotide_composition(neg.sequence)
        if pos_comp != neg_comp:
            failures.append(f"{pair_id}: {pos_comp} != {neg_comp}")
            continue
        gc_deltas.append(
            abs(
                (pos_comp["G"] + pos_comp["C"]) - (neg_comp["G"] + neg_comp["C"])
            )
        )
        # Outside the planted span the pair must be the identical background.
        if (
            pos.sequence[: pos.segment_start] != neg.sequence[: neg.segment_start]
            or pos.sequence[pos.segment_end :] != neg.sequence[neg.segment_end :]
        ):
            failures.append(f"{pair_id}: flanking background differs")
    return _result(
        "matched_pair_identical_composition",
        failures,
        {"max_gc_count_delta": max(gc_deltas, default=0), "n_pairs": len(pairs)},
    )


def dataset_digest(records: Iterable[SequenceRecord]) -> str:
    """Order-sensitive SHA-256 over the content that defines the dataset."""
    digest = hashlib.sha256()
    for rec in records:
        digest.update(
            "|".join(
                [
                    rec.record_id,
                    rec.pair_id,
                    rec.split,
                    str(rec.label),
                    rec.sequence,
                    rec.rc_sequence,
                    str(rec.motif_start),
                    str(rec.motif_strand),
                    str(rec.rc_motif_start),
                ]
            ).encode()
        )
        digest.update(b"\n")
    return digest.hexdigest()


def check_reproducibility(
    records: list[SequenceRecord], config: SyntheticConfig
) -> dict[str, Any]:
    """9. Regenerating with the same seed reproduces the dataset exactly."""
    from strandxai.data.synthetic import generate_dataset

    replay, _ = generate_dataset(config)
    observed = dataset_digest(records)
    replayed = dataset_digest(replay)
    failures = []
    if observed != replayed:
        failures.append(f"digest {observed[:16]} != replay {replayed[:16]}")
    return _result(
        "reproducible_with_same_seed",
        failures,
        {"digest": observed, "replay_digest": replayed},
    )


CHECKS: tuple[Callable[[list[SequenceRecord], SyntheticConfig], dict[str, Any]], ...] = (
    check_reverse_complement,
    check_lengths,
    check_labels,
    check_class_balance,
    check_motif_coordinates,
    check_pair_integrity,
    check_duplicates,
    check_matched_composition,
    check_reproducibility,
)


def validate_dataset(
    records: list[SequenceRecord],
    config: SyntheticConfig,
    *,
    include_reproducibility: bool = True,
) -> dict[str, Any]:
    """Run every check and return a structured report.

    ``include_reproducibility`` regenerates the whole dataset, so it is the
    expensive check; skip it when validating inside a tight loop.
    """
    checks = CHECKS if include_reproducibility else CHECKS[:-1]
    results = [check(records, config) for check in checks]
    return {
        "all_passed": all(r["passed"] for r in results),
        "n_checks": len(results),
        "n_passed": sum(1 for r in results if r["passed"]),
        "checks": results,
    }


def summarize_dataset(
    records: list[SequenceRecord], config: SyntheticConfig
) -> dict[str, Any]:
    """Compact dataset statistics for the summary artifact."""
    by_split: dict[str, Counter] = defaultdict(Counter)
    by_length: Counter = Counter()
    strands: Counter = Counter()
    positions: dict[int, list[int]] = defaultdict(list)
    gc: dict[str, list[float]] = defaultdict(list)

    for rec in records:
        by_split[rec.split][rec.label] += 1
        by_length[rec.length] += 1
        if rec.label == 1:
            strands[rec.motif_strand] += 1
            positions[rec.length].append(rec.motif_start)
        comp = nucleotide_composition(rec.sequence)
        gc[str(rec.label)].append((comp["G"] + comp["C"]) / rec.length)

    def _stats(values: list[float]) -> dict[str, float]:
        if not values:
            return {}
        ordered = sorted(values)
        n = len(ordered)
        return {
            "n": n,
            "min": round(ordered[0], 6),
            "median": round(ordered[n // 2], 6),
            "max": round(ordered[-1], 6),
            "mean": round(sum(ordered) / n, 6),
        }

    return {
        "n_records": len(records),
        "n_pairs": len({r.pair_id for r in records}),
        "lengths": {str(k): v for k, v in sorted(by_length.items())},
        "splits": {
            name: {
                "total": sum(by_split[name].values()),
                "positive": by_split[name][1],
                "negative": by_split[name][0],
                "fraction": round(sum(by_split[name].values()) / len(records), 6),
            }
            for name in SPLIT_NAMES
        },
        "motif_strand_counts": dict(sorted(strands.items())),
        "motif_start_stats": {str(k): _stats(v) for k, v in sorted(positions.items())},
        "gc_content_by_label": {k: _stats(v) for k, v in sorted(gc.items())},
        "digest": dataset_digest(records),
    }
