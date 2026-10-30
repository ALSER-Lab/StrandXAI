"""Counterfactual conditions must mean exactly what their names claim.

If ``disrupt_a`` leaves motif A intact, or shifts composition, the factorial
decomposition built on it is measuring something else entirely.
"""

from __future__ import annotations

import numpy as np
import pytest

from strandxai.data.alphabet import nucleotide_composition
from strandxai.data.motifs import motif_occurrences
from strandxai.data.synthetic_v2 import MOTIF_A, MOTIF_B, interval_gap, label_v2b
from strandxai.nn.dataset import load_records
from strandxai.step05.pipeline import data_dir_for
from strandxai.step06a.counterfactuals import (
    CONDITIONS,
    build_counterfactuals,
    factorial_effects,
)

GAP_RANGE = (10, 30)


@pytest.fixture(scope="module")
def positives():
    directory = data_dir_for("v2b")
    if not (directory / "sequences.jsonl").exists():
        pytest.skip("v2b dataset not present")
    return [r for r in load_records(directory) if r.split == "test" and r.label == 1][:40]


@pytest.fixture(scope="module")
def built(positives):
    rng = np.random.default_rng(0)
    return {
        r.record_id: build_counterfactuals(
            r, motif_a=MOTIF_A, motif_b=MOTIF_B, gap_range=GAP_RANGE, rng=rng
        )
        for r in positives
    }


def test_every_condition_is_produced(built):
    for cfs in built.values():
        assert {c.condition for c in cfs} == set(CONDITIONS)


def test_counterfactual_labels_match_their_intent(built):
    """Re-derived from the sequence, not taken on trust."""
    expected = {"intact": 1, "disrupt_a": 0, "disrupt_b": 0,
                "disrupt_both": 0, "bad_spacing": 0}
    for cfs in built.values():
        for cf in cfs:
            if not cf.valid:
                continue
            assert label_v2b(cf.sequence, MOTIF_A, MOTIF_B, GAP_RANGE) == expected[cf.condition]


def test_all_edits_preserve_composition(built):
    for cfs in built.values():
        for cf in cfs:
            if cf.valid:
                assert cf.composition_preserved


def test_disrupting_a_removes_only_motif_a(built):
    for cfs in built.values():
        for cf in cfs:
            if cf.condition == "disrupt_a" and cf.valid:
                assert not cf.motif_a_present
                assert cf.motif_b_present


def test_disrupting_b_removes_only_motif_b(built):
    for cfs in built.values():
        for cf in cfs:
            if cf.condition == "disrupt_b" and cf.valid:
                assert cf.motif_a_present
                assert not cf.motif_b_present


def test_disrupting_both_removes_both(built):
    for cfs in built.values():
        for cf in cfs:
            if cf.condition == "disrupt_both" and cf.valid:
                assert not cf.motif_a_present and not cf.motif_b_present


def test_bad_spacing_keeps_both_motifs_but_breaks_the_gap(built):
    """The decisive condition: presence unchanged, only the relation broken."""
    checked = 0
    for cfs in built.values():
        for cf in cfs:
            if cf.condition == "bad_spacing" and cf.valid:
                assert cf.motif_a_present and cf.motif_b_present
                assert not (GAP_RANGE[0] <= cf.gap <= GAP_RANGE[1])
                checked += 1
    assert checked > 0


def test_no_condition_creates_a_spurious_extra_motif_copy(built):
    for cfs in built.values():
        for cf in cfs:
            if not cf.valid:
                continue
            assert len(motif_occurrences(cf.sequence, MOTIF_A)) <= 1
            assert len(motif_occurrences(cf.sequence, MOTIF_B)) <= 1


def test_intact_condition_is_the_original_sequence(positives, built):
    for record in positives:
        intact = next(c for c in built[record.record_id] if c.condition == "intact")
        assert intact.sequence == record.sequence


def test_construction_is_reproducible(positives):
    a = build_counterfactuals(positives[0], motif_a=MOTIF_A, motif_b=MOTIF_B,
                              gap_range=GAP_RANGE, rng=np.random.default_rng(3))
    b = build_counterfactuals(positives[0], motif_a=MOTIF_A, motif_b=MOTIF_B,
                              gap_range=GAP_RANGE, rng=np.random.default_rng(3))
    assert [c.sequence for c in a] == [c.sequence for c in b]


def test_negatives_produce_no_counterfactuals():
    directory = data_dir_for("v2b")
    if not (directory / "sequences.jsonl").exists():
        pytest.skip("v2b dataset not present")
    negative = next(r for r in load_records(directory) if r.label == 0)
    assert build_counterfactuals(
        negative, motif_a=MOTIF_A, motif_b=MOTIF_B, gap_range=GAP_RANGE,
        rng=np.random.default_rng(0)
    ) == []


# ------------------------------------------------- factorial decomposition


def test_factorial_detects_a_purely_additive_model():
    """A motif counter has zero interaction by construction."""
    responses = {"disrupt_both": 0.0, "disrupt_a": 2.0, "disrupt_b": 3.0,
                 "intact": 5.0, "bad_spacing": 5.0}
    effects = factorial_effects(responses)
    assert effects["effect_a"] == pytest.approx(3.0)
    assert effects["effect_b"] == pytest.approx(2.0)
    assert effects["interaction"] == pytest.approx(0.0)
    assert effects["additivity_gap"] == pytest.approx(0.0)
    assert effects["spacing_effect"] == pytest.approx(0.0)


def test_factorial_detects_a_pure_interaction_model():
    """A model needing both motifs: each alone is worthless."""
    responses = {"disrupt_both": 0.0, "disrupt_a": 0.0, "disrupt_b": 0.0,
                 "intact": 6.0, "bad_spacing": 0.0}
    effects = factorial_effects(responses)
    assert effects["interaction"] == pytest.approx(6.0)
    assert effects["spacing_effect"] == pytest.approx(6.0)


def test_factorial_requires_every_condition():
    with pytest.raises(ValueError, match="missing conditions"):
        factorial_effects({"intact": 1.0})
