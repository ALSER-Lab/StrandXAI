import numpy as np
import pytest

from strandxai.data.alphabet import reverse_complement
from strandxai.data.motifs import (
    contains_motif,
    find_all,
    flip_strand,
    label_sequence,
    motif_occurrences,
    rc_interval,
    shuffled_segment,
    strand_of,
)

MOTIF = "ACGTTGCA"


def test_motif_is_not_its_own_reverse_complement():
    assert reverse_complement(MOTIF) == "TGCAACGT" != MOTIF


def test_find_all_reports_overlapping_matches():
    assert find_all("AAAA", "AA") == [0, 1, 2]
    assert find_all("ACGT", "TT") == []


def test_motif_occurrences_finds_both_orientations():
    seq = "AAAA" + MOTIF + "CC" + reverse_complement(MOTIF) + "TTT"
    assert motif_occurrences(seq, MOTIF) == [(4, "+"), (14, "-")]
    assert contains_motif(seq, MOTIF)
    assert label_sequence(seq, MOTIF) == 1


def test_label_is_zero_without_the_motif():
    assert label_sequence("A" * 50, MOTIF) == 0


def test_label_is_invariant_under_reverse_complement():
    rng = np.random.default_rng(3)
    for _ in range(50):
        filler = "".join(rng.choice(list("ACGT"), size=40))
        for seq in (filler, filler + MOTIF, filler + reverse_complement(MOTIF)):
            assert label_sequence(seq, MOTIF) == label_sequence(
                reverse_complement(seq), MOTIF
            )


@pytest.mark.parametrize(
    "start,length,seq_length,expected",
    [
        (0, 8, 150, (142, 150)),
        (142, 8, 150, (0, 8)),
        (71, 8, 150, (71, 79)),
        (0, 1, 1, (0, 1)),
    ],
)
def test_rc_interval_known_values(start, length, seq_length, expected):
    assert rc_interval(start, length, seq_length) == expected


def test_rc_interval_is_involutive_and_matches_the_actual_slice():
    rng = np.random.default_rng(4)
    for _ in range(300):
        seq_length = int(rng.integers(10, 400))
        length = int(rng.integers(1, min(20, seq_length) + 1))
        start = int(rng.integers(0, seq_length - length + 1))
        rc_start, rc_end = rc_interval(start, length, seq_length)
        # Involution: mapping twice returns the original interval.
        assert rc_interval(rc_start, length, seq_length) == (start, start + length)
        # And the algebra agrees with slicing the real sequence.
        seq = "".join(rng.choice(list("ACGT"), size=seq_length))
        assert reverse_complement(seq)[rc_start:rc_end] == reverse_complement(
            seq[start : start + length]
        )


def test_rc_interval_rejects_out_of_bounds():
    with pytest.raises(ValueError):
        rc_interval(145, 8, 150)


def test_strand_of_identifies_orientation():
    seq = "TT" + MOTIF + "TT"
    assert strand_of(seq, 2, MOTIF) == "+"
    assert strand_of("TT" + reverse_complement(MOTIF), 2, MOTIF) == "-"
    with pytest.raises(ValueError):
        strand_of("A" * 20, 0, MOTIF)


def test_flip_strand():
    assert flip_strand("+") == "-" and flip_strand("-") == "+"
    with pytest.raises(ValueError):
        flip_strand("?")


def test_shuffled_segment_preserves_composition_and_avoids_the_motif():
    rng = np.random.default_rng(5)
    for _ in range(200):
        out = shuffled_segment(rng, MOTIF, MOTIF)
        assert out is not None
        assert sorted(out) == sorted(MOTIF)
        assert out not in (MOTIF, reverse_complement(MOTIF))
