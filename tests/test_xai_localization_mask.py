"""Localization on V2-B is scored against both motifs; single-motif data is unchanged."""

from __future__ import annotations

import numpy as np
import pytest

from strandxai.data.records import attribution_mask
from strandxai.data.synthetic import SyntheticConfig, generate_dataset
from strandxai.data.synthetic_v2 import SyntheticV2Config, generate_v2, motif_masks
from strandxai.xai.experiment import (
    _reference_width_and_k,
    localization_k,
    localization_mask,
)


@pytest.fixture(scope="module")
def v2b_records():
    config = SyntheticV2Config(benchmark="v2b", lengths=(150,), n_per_length=40, seed=5)
    return generate_v2(config)["records"]


def test_v2b_positive_mask_covers_both_motifs(v2b_records):
    positives = [r for r in v2b_records if r.label == 1]
    assert positives
    for record in positives:
        mask = localization_mask(record)
        masks = motif_masks(record)
        assert mask.sum() == 16
        assert (mask >= masks["motif_a"]).all() and (mask >= masks["motif_b"]).all()
        # The old scoring used the primary span only: motif A.
        assert attribution_mask(record).sum() == 8
        assert localization_k(record, mask, top_k=8) == 16


def test_v2b_negative_mask_is_empty_and_keeps_top_k(v2b_records):
    for record in (r for r in v2b_records if r.label == 0):
        mask = localization_mask(record)
        assert mask.sum() == 0
        assert localization_k(record, mask, top_k=8) == 8


def test_v2b_random_reference_uses_sixteen_positions(v2b_records):
    assert _reference_width_and_k(v2b_records, motif_width=8, top_k=8) == (16, 16)


def test_single_motif_data_is_unchanged():
    records, _ = generate_dataset(SyntheticConfig(lengths=(150,), n_per_length=40, seed=3))
    for record in records:
        mask = localization_mask(record)
        assert np.array_equal(mask, attribution_mask(record))
        assert localization_k(record, mask, top_k=8) == 8
    assert _reference_width_and_k(records, motif_width=8, top_k=8) == (8, 8)
