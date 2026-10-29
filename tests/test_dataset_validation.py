"""The nine required dataset guarantees, each asserted against the real data."""

from collections import Counter, defaultdict

import pytest

from strandxai.data.alphabet import nucleotide_composition, reverse_complement
from strandxai.data.motifs import label_sequence, motif_occurrences, rc_interval
from strandxai.data.records import attribution_mask
from strandxai.data.validation import (
    check_class_balance,
    check_duplicates,
    check_labels,
    check_lengths,
    check_matched_composition,
    check_motif_coordinates,
    check_pair_integrity,
    check_reverse_complement,
    validate_dataset,
)


def _assert_check(result):
    assert result["passed"], f"{result['check']} failed: {result['examples']}"


# 1. Reverse-complement correctness and involution.
def test_reverse_complement_correct_and_involutive(records, config):
    _assert_check(check_reverse_complement(records, config))
    for rec in records[:200]:
        assert rec.rc_sequence == reverse_complement(rec.sequence)
        assert reverse_complement(rec.rc_sequence) == rec.sequence


# 2. Exact sequence lengths.
def test_exact_sequence_lengths(records, config):
    _assert_check(check_lengths(records, config))
    assert {r.length for r in records} == set(config.lengths)
    assert all(len(r.sequence) == r.length for r in records)


# 3. Correct class labels.
def test_labels_match_recomputed_ground_truth(records, config):
    _assert_check(check_labels(records, config))
    for rec in records:
        assert rec.label == label_sequence(rec.sequence, config.motif)
        # A reverse complement must not change the label, by construction.
        assert rec.label == label_sequence(rec.rc_sequence, config.motif)


# 4. Balanced class distributions.
def test_class_balance_overall_and_per_cell(records, config):
    _assert_check(check_class_balance(records, config))
    counts = Counter(r.label for r in records)
    assert counts[0] == counts[1] == len(records) // 2
    for length in config.lengths:
        subset = [r for r in records if r.length == length]
        assert len(subset) == config.n_per_length
        assert Counter(r.label for r in subset)[1] == config.n_per_length // 2


# 5. Correct motif coordinates and their reverse-complement mapping.
def test_motif_coordinates_and_rc_mapping(records, config):
    _assert_check(check_motif_coordinates(records, config))
    k = len(config.motif)
    for rec in records:
        if rec.label == 0:
            assert rec.motif_start is None
            assert not motif_occurrences(rec.sequence, config.motif)
            continue
        expected = config.motif if rec.motif_strand == "+" else reverse_complement(config.motif)
        assert rec.sequence[rec.motif_start : rec.motif_end] == expected
        assert (rec.rc_motif_start, rec.rc_motif_end) == rc_interval(
            rec.motif_start, k, rec.length
        )
        assert rec.rc_sequence[rec.rc_motif_start : rec.rc_motif_end] == reverse_complement(
            expected
        )
        assert rec.rc_motif_strand != rec.motif_strand


def test_attribution_masks_mark_exactly_the_motif(records):
    for rec in records:
        mask = attribution_mask(rec)
        rc_mask = attribution_mask(rec, reverse=True)
        assert mask.shape == (rec.length,) and rc_mask.shape == (rec.length,)
        assert int(mask.sum()) == int(rc_mask.sum()) == (8 if rec.label else 0)
        if rec.label:
            assert mask[rec.motif_start : rec.motif_end].all()
            # The forward mask reversed is the reverse-complement mask.
            assert (mask[::-1] == rc_mask).all()


# 6. No matched-pair leakage across splits.
def test_no_matched_pair_leakage(records, config):
    _assert_check(check_pair_integrity(records, config))
    splits_by_pair = defaultdict(set)
    for rec in records:
        splits_by_pair[rec.pair_id].add(rec.split)
    assert all(len(s) == 1 for s in splits_by_pair.values())
    assert len(splits_by_pair) == len(config.lengths) * config.n_pairs_per_length


# 7. No duplicate sequences shared across splits.
def test_no_duplicate_sequences(records, config):
    _assert_check(check_duplicates(records, config))
    sequences = [r.sequence for r in records]
    assert len(set(sequences)) == len(sequences)
    # No forward sequence may equal another record's reverse complement either.
    assert not (set(sequences) & {r.rc_sequence for r in records})


# 8. Identical nucleotide composition for matched positive/negative pairs.
def test_matched_pairs_have_identical_composition(records, config):
    _assert_check(check_matched_composition(records, config))
    pairs = defaultdict(dict)
    for rec in records:
        pairs[rec.pair_id][rec.role] = rec
    for pair_id, members in pairs.items():
        pos, neg = members["positive"], members["matched_negative"]
        assert nucleotide_composition(pos.sequence) == nucleotide_composition(neg.sequence)
        # They differ only inside the planted span.
        assert pos.sequence[: pos.segment_start] == neg.sequence[: neg.segment_start]
        assert pos.sequence[pos.segment_end :] == neg.sequence[neg.segment_end :]
        assert pos.sequence[pos.segment_start : pos.segment_end] != neg.sequence[
            neg.segment_start : neg.segment_end
        ]


def test_gc_content_cannot_separate_the_classes(records):
    """The matched design makes per-pair GC content identical, so GC alone is uninformative."""
    pairs = defaultdict(dict)
    for rec in records:
        pairs[rec.pair_id][rec.label] = rec
    for members in pairs.values():
        pos_gc = nucleotide_composition(members[1].sequence)
        neg_gc = nucleotide_composition(members[0].sequence)
        assert pos_gc["G"] + pos_gc["C"] == neg_gc["G"] + neg_gc["C"]


# 9. Reproducible outputs with the same seed (see test_reproducibility.py too).
def test_full_validation_report_passes(records, config):
    report = validate_dataset(records, config)
    failed = [c["check"] for c in report["checks"] if not c["passed"]]
    assert report["all_passed"], f"failed checks: {failed}"
    assert report["n_checks"] == 9
