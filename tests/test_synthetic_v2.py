"""The v2 benchmarks must be correct by construction, and v1 must be untouched.

Every check derives what it checks from the sequence strings. A generator that
writes wrong coordinates into its own metadata would pass a metadata-based test.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from strandxai.data.alphabet import nucleotide_composition, reverse_complement
from strandxai.data.motifs import motif_occurrences
from strandxai.data.synthetic_v2 import (
    MOTIF_A,
    MOTIF_B,
    SyntheticV2Config,
    evidence_mask,
    generate_v2,
    hamming,
    interval_gap,
    label_v2a,
    label_v2b,
    motif_masks,
    near_miss_variant,
)
from strandxai.data.validation_v2 import validate_v2


@pytest.fixture(scope="module")
def v2a():
    config = SyntheticV2Config(benchmark="v2a", lengths=(150,), n_per_length=60, seed=5)
    return config, generate_v2(config)


@pytest.fixture(scope="module")
def v2b():
    config = SyntheticV2Config(benchmark="v2b", lengths=(150,), n_per_length=60, seed=5)
    return config, generate_v2(config)


# ----------------------------------------------------------------- primitives


def test_near_miss_is_hamming_two_and_composition_preserving():
    rng = np.random.default_rng(0)
    for _ in range(50):
        variant = near_miss_variant(rng, MOTIF_A)
        assert variant is not None
        assert hamming(MOTIF_A, variant) == 2
        assert nucleotide_composition(variant) == nucleotide_composition(MOTIF_A)
        assert variant not in (MOTIF_A, reverse_complement(MOTIF_A))


def test_interval_gap_is_symmetric_and_detects_overlap():
    assert interval_gap((0, 8), (18, 26)) == 10
    assert interval_gap((18, 26), (0, 8)) == 10
    assert interval_gap((0, 8), (4, 12)) == -1


def test_interval_gap_is_invariant_under_reverse_complement():
    """The property that makes the V2-B label strand-invariant."""
    from strandxai.data.motifs import rc_interval

    length = 150
    for a_start, gap in ((10, 12), (40, 25), (0, 30)):
        a = (a_start, a_start + 8)
        b = (a[1] + gap, a[1] + gap + 8)
        rc_a = rc_interval(a[0], 8, length)
        rc_b = rc_interval(b[0], 8, length)
        assert interval_gap(a, b) == interval_gap(rc_a, rc_b)


# ------------------------------------------------------------------- V2-A


def test_v2a_labels_follow_from_the_sequence(v2a):
    _, result = v2a
    for record in result["records"]:
        assert label_v2a(record.sequence, MOTIF_A) == record.label


def test_v2a_labels_are_reverse_complement_invariant(v2a):
    _, result = v2a
    for record in result["records"]:
        assert label_v2a(record.rc_sequence, MOTIF_A) == record.label


def test_v2a_negatives_are_hamming_two_from_their_partner(v2a):
    _, result = v2a
    by_pair: dict[str, dict[int, object]] = {}
    for record in result["records"]:
        by_pair.setdefault(record.pair_id, {})[record.label] = record
    assert by_pair
    for members in by_pair.values():
        positive, negative = members[1], members[0]
        span = positive.generation["motif_span"]
        planted = positive.sequence[span[0] : span[1]]
        near = negative.sequence[span[0] : span[1]]
        assert hamming(planted, near) == 2


def test_v2a_pairs_have_identical_composition(v2a):
    """Composition must not be a usable shortcut to the label."""
    _, result = v2a
    by_pair: dict[str, list] = {}
    for record in result["records"]:
        by_pair.setdefault(record.pair_id, []).append(record)
    for members in by_pair.values():
        a, b = members
        assert nucleotide_composition(a.sequence) == nucleotide_composition(b.sequence)


def test_v2a_positive_has_exactly_one_motif_copy(v2a):
    _, result = v2a
    for record in result["records"]:
        occurrences = motif_occurrences(record.sequence, MOTIF_A)
        assert len(occurrences) == (1 if record.label == 1 else 0)


def test_v2a_mask_marks_the_real_motif_span(v2a):
    _, result = v2a
    for record in result["records"]:
        mask = evidence_mask(record)
        if record.label == 0:
            assert mask.sum() == 0, "a negative carries no label-determining evidence"
            continue
        positions = np.where(mask > 0)[0]
        text = record.sequence[positions.min() : positions.max() + 1]
        assert text in (MOTIF_A, reverse_complement(MOTIF_A))


# ------------------------------------------------------------------- V2-B


def test_v2b_labels_follow_from_the_sequence(v2b):
    config, result = v2b
    for record in result["records"]:
        assert (
            label_v2b(record.sequence, MOTIF_A, MOTIF_B, config.gap_range)
            == record.label
        )


def test_v2b_labels_are_reverse_complement_invariant(v2b):
    config, result = v2b
    for record in result["records"]:
        assert (
            label_v2b(record.rc_sequence, MOTIF_A, MOTIF_B, config.gap_range)
            == record.label
        )


def test_v2b_positives_satisfy_the_spacing_rule(v2b):
    config, result = v2b
    low, high = config.gap_range
    for record in result["records"]:
        if record.label != 1:
            continue
        gap = interval_gap(
            tuple(record.generation["a_span"]), tuple(record.generation["b_span"])
        )
        assert low <= gap <= high


def test_v2b_negative_kinds_are_balanced(v2b):
    _, result = v2b
    kinds = Counter(
        r.generation["negative_kind"] for r in result["records"] if r.label == 0
    )
    assert set(kinds) == {"a_only", "b_only", "bad_spacing"}
    assert max(kinds.values()) - min(kinds.values()) <= 1


def test_v2b_bad_spacing_negatives_contain_both_motifs(v2b):
    """Otherwise the 'wrong spacing' class would be trivially separable."""
    config, result = v2b
    checked = 0
    for record in result["records"]:
        if record.label != 0 or record.generation["negative_kind"] != "bad_spacing":
            continue
        assert motif_occurrences(record.sequence, MOTIF_A)
        assert motif_occurrences(record.sequence, MOTIF_B)
        checked += 1
    assert checked > 0


def test_v2b_pairs_have_identical_composition(v2b):
    _, result = v2b
    by_pair: dict[str, list] = {}
    for record in result["records"]:
        by_pair.setdefault(record.pair_id, []).append(record)
    for members in by_pair.values():
        a, b = members
        assert nucleotide_composition(a.sequence) == nucleotide_composition(b.sequence)


def test_v2b_masks_cover_both_motifs_and_their_union(v2b):
    _, result = v2b
    for record in result["records"]:
        masks = motif_masks(record)
        if record.label == 0:
            assert masks["combined"].sum() == 0
            continue
        assert masks["motif_a"].sum() == len(MOTIF_A)
        assert masks["motif_b"].sum() == len(MOTIF_B)
        assert masks["combined"].sum() == len(MOTIF_A) + len(MOTIF_B)
        assert np.array_equal(
            masks["combined"], np.clip(masks["motif_a"] + masks["motif_b"], 0, 1)
        )


def test_v2b_overlapping_spans_are_rejected_by_the_gap_rule():
    """Boundary case: overlapping motifs must never count as valid spacing."""
    assert interval_gap((10, 18), (12, 20)) == -1
    assert label_v2b("A" * 150, MOTIF_A, MOTIF_B, (10, 30)) == 0


# ---------------------------------------------------------------- shared


@pytest.mark.parametrize("benchmark", ["v2a", "v2b"])
def test_rc_masks_align_with_forward_masks(benchmark):
    config = SyntheticV2Config(benchmark=benchmark, lengths=(150,), n_per_length=20, seed=3)
    for record in generate_v2(config)["records"]:
        forward = evidence_mask(record)
        reverse = evidence_mask(record, reverse=True)
        assert np.array_equal(reverse[::-1], forward)


@pytest.mark.parametrize("benchmark", ["v2a", "v2b"])
def test_generation_is_reproducible(benchmark):
    config = SyntheticV2Config(benchmark=benchmark, lengths=(150,), n_per_length=20, seed=11)
    first = [r.sequence for r in generate_v2(config)["records"]]
    second = [r.sequence for r in generate_v2(config)["records"]]
    assert first == second


@pytest.mark.parametrize("benchmark", ["v2a", "v2b"])
def test_different_seeds_give_different_data(benchmark):
    a = generate_v2(SyntheticV2Config(benchmark=benchmark, lengths=(150,), n_per_length=20, seed=1))
    b = generate_v2(SyntheticV2Config(benchmark=benchmark, lengths=(150,), n_per_length=20, seed=2))
    assert [r.sequence for r in a["records"]] != [r.sequence for r in b["records"]]


@pytest.mark.parametrize("benchmark", ["v2a", "v2b"])
def test_pairs_never_straddle_a_split(benchmark):
    config = SyntheticV2Config(benchmark=benchmark, lengths=(150,), n_per_length=40, seed=4)
    by_pair: dict[str, set[str]] = {}
    for record in generate_v2(config)["records"]:
        by_pair.setdefault(record.pair_id, set()).add(record.split)
    assert all(len(splits) == 1 for splits in by_pair.values())


@pytest.mark.parametrize("benchmark", ["v2a", "v2b"])
def test_no_duplicate_or_reverse_complement_leakage(benchmark):
    config = SyntheticV2Config(benchmark=benchmark, lengths=(150,), n_per_length=40, seed=6)
    records = generate_v2(config)["records"]
    sequences = [r.sequence for r in records]
    assert len(set(sequences)) == len(sequences)
    assert not (set(sequences) & {r.rc_sequence for r in records})


@pytest.mark.parametrize("benchmark", ["v2a", "v2b"])
def test_full_validation_suite_passes(benchmark):
    config = SyntheticV2Config(benchmark=benchmark, lengths=(150,), n_per_length=40, seed=8)
    result = generate_v2(config)
    report = validate_v2(result["records"], config.to_dict())
    failures = [c["check"] for c in report["checks"] if not c["passed"]]
    assert report["all_passed"], f"failed: {failures}"


def test_a_palindromic_motif_is_rejected():
    with pytest.raises(ValueError, match="own reverse complement"):
        SyntheticV2Config(benchmark="v2a", motif_a="ACGCGT")


def test_v2b_requires_two_distinguishable_motifs():
    with pytest.raises(ValueError, match="distinguishable"):
        SyntheticV2Config(benchmark="v2b", motif_a=MOTIF_A, motif_b=MOTIF_A)


def test_v1_dataset_is_untouched():
    """Step 1 must stay byte-identical: its report cites these digests."""
    import json
    from pathlib import Path

    from strandxai.nn.dataset import default_data_dir

    v1 = default_data_dir("v1")
    if not (v1 / "summary.json").exists():
        pytest.skip("v1 dataset not present")
    summary = json.loads((v1 / "summary.json").read_text())
    assert summary["digest"] == (
        "e5c47604ed1b04b388ef4516d2b6c7f76300c41578ec1989f473a313946cc21a"
    )
