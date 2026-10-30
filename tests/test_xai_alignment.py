"""Reverse-complement alignment is the load-bearing assumption of Step 3.

If the mapping between a sequence's coordinates and its reverse complement's
is wrong, every "explanations disagree across strands" number is an artefact of
the bug rather than a property of the model. These tests check the algebra
against the real dataset, not only against itself.
"""

from __future__ import annotations

import numpy as np
import pytest

from strandxai.data.records import attribution_mask
from strandxai.nn.dataset import encode_one_hot, load_records
from strandxai.xai.alignment import (
    COMPLEMENT_CHANNEL_ORDER,
    align_channel_attribution,
    align_nucleotide_attribution,
    complement_one_hot,
)


@pytest.fixture(scope="module")
def test_records():
    return [r for r in load_records() if r.split == "test"][:120]


def test_complement_order_is_acgt_to_tgca():
    assert COMPLEMENT_CHANNEL_ORDER == (3, 2, 1, 0)


def test_nucleotide_alignment_reverses_positions():
    attribution = np.arange(10, dtype=float)
    aligned = align_nucleotide_attribution(attribution)
    assert aligned[0] == 9 and aligned[-1] == 0


@pytest.mark.parametrize("shape", [(4, 7), (3, 4, 7), (2, 3, 4, 7)])
def test_channel_alignment_is_an_involution(shape):
    rng = np.random.default_rng(0)
    attribution = rng.normal(size=shape)
    assert np.allclose(
        align_channel_attribution(align_channel_attribution(attribution)), attribution
    )


def test_nucleotide_alignment_is_an_involution():
    rng = np.random.default_rng(1)
    attribution = rng.normal(size=(5, 30))
    assert np.allclose(
        align_nucleotide_attribution(align_nucleotide_attribution(attribution)),
        attribution,
    )


def test_channel_alignment_maps_position_and_complements_base():
    attribution = np.zeros((4, 9))
    attribution[0, 2] = 1.0  # channel A at position 2
    aligned = align_channel_attribution(attribution)
    # A at position 2 must land on T (channel 3) at position 9 - 1 - 2 = 6
    assert aligned[3, 6] == 1.0
    assert aligned.sum() == 1.0


def test_encoding_the_stored_rc_equals_complementing_the_forward_encoding(test_records):
    """The strongest check: our algebra must agree with Step 1's stored strings."""
    length = test_records[0].length
    forward = encode_one_hot([r.sequence for r in test_records], length).numpy()
    reverse = encode_one_hot([r.rc_sequence for r in test_records], length).numpy()
    assert np.array_equal(reverse, complement_one_hot(forward))


def test_ground_truth_masks_align_across_strands(test_records):
    for record in test_records:
        forward = attribution_mask(record)
        reverse = attribution_mask(record, reverse=True)
        assert np.array_equal(align_nucleotide_attribution(reverse), forward)


def test_channel_alignment_rejects_a_non_channel_array():
    with pytest.raises(ValueError):
        align_channel_attribution(np.zeros((3, 7)))
