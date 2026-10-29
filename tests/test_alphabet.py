import numpy as np
import pytest

from strandxai.data.alphabet import (
    gc_content,
    nucleotide_composition,
    one_hot,
    random_sequence,
    reverse_complement,
    validate_sequence,
)


def test_reverse_complement_known_values():
    assert reverse_complement("ACGTTGCA") == "TGCAACGT"
    assert reverse_complement("AAAA") == "TTTT"
    assert reverse_complement("ACGT") == "ACGT"


def test_reverse_complement_is_an_involution():
    rng = np.random.default_rng(0)
    for _ in range(200):
        seq = random_sequence(rng, int(rng.integers(1, 200)))
        assert reverse_complement(reverse_complement(seq)) == seq


def test_reverse_complement_preserves_length_and_swaps_gc_symmetrically():
    rng = np.random.default_rng(1)
    seq = random_sequence(rng, 300)
    rc = reverse_complement(seq)
    assert len(rc) == len(seq)
    # G<->C and A<->T, so GC content is invariant under reverse complement.
    assert gc_content(rc) == pytest.approx(gc_content(seq))
    comp, rc_comp = nucleotide_composition(seq), nucleotide_composition(rc)
    assert comp["A"] == rc_comp["T"] and comp["C"] == rc_comp["G"]


@pytest.mark.parametrize("bad", ["", "ACGN", "acgt", "ACG T"])
def test_validate_sequence_rejects_non_dna(bad):
    with pytest.raises(ValueError):
        validate_sequence(bad)


def test_one_hot_is_a_permutation_of_identity_rows():
    encoded = one_hot("ACGT")
    assert encoded.shape == (4, 4)
    np.testing.assert_array_equal(encoded, np.eye(4, dtype=np.float32))


def test_random_sequence_is_deterministic_given_a_seed():
    a = random_sequence(np.random.default_rng(42), 100)
    b = random_sequence(np.random.default_rng(42), 100)
    assert a == b and len(a) == 100
