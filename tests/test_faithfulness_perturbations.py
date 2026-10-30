"""Perturbation operators: reproducibility, validity, and RC coupling.

A faithfulness result is only as trustworthy as the operator underneath it, so
these tests check the properties the report will rely on: that replacements are
reproducible, that "substitution" really substitutes, that the zero mask is
flagged as not-DNA, and that forward and RC perturbations are coupled.
"""

from __future__ import annotations

import numpy as np
import pytest

from strandxai.faithfulness.perturbations import (
    OPERATORS,
    apply_replacement,
    build_replacement,
)
from strandxai.faithfulness.validity import (
    count_motif_occurrences,
    decode,
    validity_metrics,
)
from strandxai.xai.alignment import align_channel_attribution


def _one_hot(sequences: list[str]) -> np.ndarray:
    index = {b: i for i, b in enumerate("ACGT")}
    out = np.zeros((len(sequences), 4, len(sequences[0])), dtype=np.float32)
    for b, seq in enumerate(sequences):
        for i, base in enumerate(seq):
            out[b, index[base], i] = 1.0
    return out


@pytest.fixture
def batch():
    rng = np.random.default_rng(0)
    seqs = ["".join(rng.choice(list("ACGT"), size=40)) for _ in range(5)]
    return _one_hot(seqs)


ALL = [name for name in OPERATORS if name != "matched_negative"]


@pytest.mark.parametrize("operator", ALL)
def test_replacement_is_reproducible(operator, batch):
    first = build_replacement(operator, batch, seed=7)
    second = build_replacement(operator, batch, seed=7)
    assert np.array_equal(first, second)


@pytest.mark.parametrize("operator", ["random_substitution", "composition_matched"])
def test_different_seeds_give_different_draws(operator, batch):
    assert not np.array_equal(
        build_replacement(operator, batch, seed=1),
        build_replacement(operator, batch, seed=2),
    )


def test_random_substitution_never_keeps_the_original_base(batch):
    replacement = build_replacement("random_substitution", batch, seed=3)
    assert not np.any((replacement.argmax(1) == batch.argmax(1)) & (replacement.sum(1) > 0))


def test_random_substitution_stays_valid_one_hot(batch):
    replacement = build_replacement("random_substitution", batch, seed=3)
    assert np.all(replacement.sum(axis=1) == 1)


def test_all_a_sets_channel_zero_everywhere(batch):
    replacement = build_replacement("all_a", batch, seed=0)
    assert np.all(replacement[:, 0, :] == 1.0)
    assert np.all(replacement[:, 1:, :] == 0.0)


def test_zero_mask_is_not_valid_dna(batch):
    replacement = build_replacement("zero_mask", batch, seed=0)
    assert np.all(replacement == 0)
    perturbed = apply_replacement(batch, replacement, np.ones(batch.shape[::2], dtype=bool))
    rows = validity_metrics(batch, perturbed, operator="zero_mask")
    assert all(not r["valid_one_hot_dna"] for r in rows)
    assert OPERATORS["zero_mask"].valid_dna is False


def test_zero_mask_decodes_to_a_placeholder_not_a_base(batch):
    """A zero column must not silently decode as 'A' via argmax."""
    zeros = np.zeros_like(batch)
    assert set(decode(zeros)[0]) == {"-"}


def test_composition_matched_preserves_composition_better_than_all_a(batch):
    full = np.ones(batch.shape[::2], dtype=bool)
    comp = apply_replacement(
        batch, build_replacement("composition_matched", batch, seed=5), full
    )
    all_a = apply_replacement(batch, build_replacement("all_a", batch, seed=5), full)
    comp_l1 = np.mean([r["composition_l1"] for r in validity_metrics(batch, comp, operator="c")])
    all_a_l1 = np.mean([r["composition_l1"] for r in validity_metrics(batch, all_a, operator="a")])
    assert comp_l1 < all_a_l1


def test_apply_replacement_only_touches_selected_positions(batch):
    replacement = build_replacement("all_a", batch, seed=0)
    selected = np.zeros(batch.shape[::2], dtype=bool)
    selected[:, 3:6] = True
    perturbed = apply_replacement(batch, replacement, selected)
    assert np.array_equal(perturbed[:, :, :3], batch[:, :, :3])
    assert np.array_equal(perturbed[:, :, 6:], batch[:, :, 6:])
    assert np.all(perturbed[:, 0, 3:6] == 1.0)


def test_apply_replacement_rejects_a_mis_shaped_mask(batch):
    replacement = build_replacement("all_a", batch, seed=0)
    with pytest.raises(ValueError, match="does not match"):
        apply_replacement(batch, replacement, np.zeros((2, 2), dtype=bool))


def test_rc_coupling_is_exact(batch):
    """A biological position gets complementary replacements in both strands."""
    forward = build_replacement("random_substitution", batch, seed=11)
    rc = align_channel_attribution(forward)
    # Position i forward corresponds to L-1-i in RC, with the base complemented.
    length = batch.shape[2]
    for b in range(batch.shape[0]):
        for i in (0, 7, length - 1):
            forward_base = int(forward[b, :, i].argmax())
            rc_base = int(rc[b, :, length - 1 - i].argmax())
            assert rc_base == 3 - forward_base


def test_matched_negative_requires_a_partner(batch):
    with pytest.raises(ValueError, match="requires the partner"):
        build_replacement("matched_negative", batch, seed=0)


def test_matched_negative_copies_the_partner_bases(batch):
    partner = build_replacement("all_a", batch, seed=0)
    replacement = build_replacement("matched_negative", batch, seed=0, partner=partner)
    assert np.array_equal(replacement, partner)


def test_motif_counter_finds_both_orientations():
    assert count_motif_occurrences("TTACGTTGCATT") == 1
    assert count_motif_occurrences("TTTGCAACGTTT") == 1  # reverse complement
    assert count_motif_occurrences("TTTTTTTT") == 0


def test_validity_detects_a_created_motif():
    """An operator that introduces the motif is a silent confound."""
    before = _one_hot(["TTTTTTTTTTTTTTTT"])
    after = _one_hot(["TTTTACGTTGCATTTT"])
    rows = validity_metrics(before, after, operator="synthetic")
    assert rows[0]["motif_created"] is True
    assert rows[0]["motif_occurrences_after"] == 1


def test_validity_detects_a_destroyed_motif():
    before = _one_hot(["TTTTACGTTGCATTTT"])
    after = _one_hot(["TTTTTTTTTTTTTTTT"])
    rows = validity_metrics(before, after, operator="synthetic")
    assert rows[0]["motif_destroyed"] is True


def test_validity_counts_unchanged_replacements():
    """all_a leaves positions that were already A untouched."""
    before = _one_hot(["AAAACCCC"])
    full = np.ones((1, 8), dtype=bool)
    after = apply_replacement(before, build_replacement("all_a", before, seed=0), full)
    row = validity_metrics(before, after, operator="all_a", selected=full)[0]
    assert row["n_changed"] == 4
    assert row["fraction_unchanged_replacements"] == pytest.approx(0.5)
