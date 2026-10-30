"""Controlled motif-interaction counterfactuals for V2-B.

V2-B's label is an interaction: a sequence is positive only when motif A *and*
motif B are present at a valid distance. A model can score well on that task
in two very different ways — by learning the interaction, or by learning "some
motif is present" and getting most cases right. Classification accuracy cannot
tell these apart. A factorial intervention can.

Five conditions per positive sequence, each a composition-preserving edit:

``intact``        the original positive
``disrupt_a``     motif A replaced by a two-position transposition of itself
``disrupt_b``     motif B likewise
``disrupt_both``  both disrupted
``bad_spacing``   both motifs intact, but B relocated so the gap is invalid

Every edit is a **transposition or a segment swap**, so the nucleotide multiset
of the whole sequence is unchanged in every condition. A logit change therefore
cannot be attributed to composition drift.

The factorial design is what separates the two stories. With ``a`` and ``b``
indicating that each motif survives, a model that merely counts motifs is
additive in ``a`` and ``b``; a model that learned the rule has a large
**interaction** term. ``bad_spacing`` is the direct test: both motifs present,
only the relationship broken.

Every counterfactual is re-labelled from its own sequence and rejected if it
accidentally creates a motif copy, so the conditions mean what they say.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from strandxai.data.alphabet import nucleotide_composition, reverse_complement
from strandxai.data.motifs import motif_occurrences
from strandxai.data.records import SequenceRecord
from strandxai.data.synthetic_v2 import interval_gap, label_v2b, near_miss_variant

__all__ = ["CONDITIONS", "Counterfactual", "build_counterfactuals", "factorial_effects"]

CONDITIONS = ("intact", "disrupt_a", "disrupt_b", "disrupt_both", "bad_spacing")


@dataclass(frozen=True)
class Counterfactual:
    record_id: str
    condition: str
    sequence: str
    expected_label: int
    motif_a_present: bool
    motif_b_present: bool
    gap: int
    composition_preserved: bool
    valid: bool
    note: str = ""


def _swap(sequence: str, first: tuple[int, int], second: tuple[int, int]) -> str | None:
    """Exchange two equal-length, non-overlapping segments (composition-neutral)."""
    (a1, a2), (b1, b2) = sorted([first, second])
    if a2 - a1 != b2 - b1 or a2 > b1:
        return None
    return sequence[:a1] + sequence[b1:b2] + sequence[a2:b1] + sequence[a1:a2] + sequence[b2:]


def build_counterfactuals(
    record: SequenceRecord,
    *,
    motif_a: str,
    motif_b: str,
    gap_range: tuple[int, int],
    rng: np.random.Generator,
) -> list[Counterfactual]:
    """All five conditions for one positive V2-B record.

    A condition whose edit could not be constructed, or which fails its own
    label check, is returned with ``valid=False`` and excluded downstream
    rather than silently dropped.
    """
    generation = record.generation or {}
    if generation.get("benchmark") != "v2b" or record.label != 1:
        return []
    a_span = tuple(generation["a_span"])
    b_span = tuple(generation["b_span"])
    sequence = record.sequence
    length = record.length
    original_composition = nucleotide_composition(sequence)

    a_text = sequence[a_span[0] : a_span[1]]
    b_text = sequence[b_span[0] : b_span[1]]
    low, high = gap_range

    def _finish(condition: str, candidate: str | None, note: str = "") -> Counterfactual:
        if candidate is None:
            return Counterfactual(
                record.record_id, condition, sequence, -1, False, False, -1,
                False, False, note or "construction failed",
            )
        label = label_v2b(candidate, motif_a, motif_b, gap_range)
        a_hits = motif_occurrences(candidate, motif_a)
        b_hits = motif_occurrences(candidate, motif_b)
        gap = -1
        if a_hits and b_hits:
            gap = interval_gap(
                (a_hits[0][0], a_hits[0][0] + len(motif_a)),
                (b_hits[0][0], b_hits[0][0] + len(motif_b)),
            )
        composition_ok = nucleotide_composition(candidate) == original_composition
        # Exactly one copy of each surviving motif, or the condition is
        # ambiguous about what was actually disrupted.
        clean = len(a_hits) <= 1 and len(b_hits) <= 1
        expected = {
            "intact": 1, "disrupt_a": 0, "disrupt_b": 0,
            "disrupt_both": 0, "bad_spacing": 0,
        }[condition]
        return Counterfactual(
            record.record_id, condition, candidate, label,
            bool(a_hits), bool(b_hits), gap, composition_ok,
            valid=bool(composition_ok and clean and label == expected),
            note=note,
        )

    out = [_finish("intact", sequence)]

    broken_a = near_miss_variant(rng, a_text)
    broken_b = near_miss_variant(rng, b_text)

    out.append(
        _finish(
            "disrupt_a",
            None if broken_a is None
            else sequence[: a_span[0]] + broken_a + sequence[a_span[1] :],
            "motif A replaced by a Hamming-2 transposition of itself",
        )
    )
    out.append(
        _finish(
            "disrupt_b",
            None if broken_b is None
            else sequence[: b_span[0]] + broken_b + sequence[b_span[1] :],
            "motif B replaced by a Hamming-2 transposition of itself",
        )
    )
    if broken_a is not None and broken_b is not None:
        both = sequence[: a_span[0]] + broken_a + sequence[a_span[1] : b_span[0]] + broken_b + sequence[b_span[1] :]
    else:
        both = None
    out.append(_finish("disrupt_both", both, "both motifs transposed"))

    # bad_spacing: relocate B far enough that the gap leaves the valid window,
    # by swapping it with an equal-length segment so composition is preserved.
    moved = None
    for extra in range(high + 1, high + 60):
        candidate_start = a_span[1] + extra
        if candidate_start + len(motif_b) <= length:
            moved = _swap(sequence, b_span, (candidate_start, candidate_start + len(motif_b)))
            if moved is not None:
                break
        candidate_start = a_span[0] - extra - len(motif_b)
        if candidate_start >= 0:
            moved = _swap(sequence, (candidate_start, candidate_start + len(motif_b)), b_span)
            if moved is not None:
                break
    out.append(
        _finish("bad_spacing", moved, "both motifs intact, B relocated outside the gap window")
    )
    return out


def factorial_effects(responses: dict[str, float]) -> dict[str, float]:
    """Decompose logits over the 2x2 motif-presence factorial.

    With ``f`` the logit under each condition:

    ``effect_a``
        Loss from removing A while B survives: ``f(intact) - f(disrupt_a)``.
    ``effect_b``
        Likewise for B.
    ``interaction``
        ``[f(intact) - f(disrupt_a)] - [f(disrupt_b) - f(disrupt_both)]``.
        This is the standard 2x2 interaction contrast: how much more A matters
        when B is present than when it is absent. Near zero means the model is
        additive in the two motifs — it counts them. Large and positive means
        the motifs are only valuable together, which is the rule.
    ``spacing_effect``
        ``f(intact) - f(bad_spacing)``, with both motifs intact in both terms.
        The cleanest single test of whether spacing is used at all.
    """
    required = ("intact", "disrupt_a", "disrupt_b", "disrupt_both", "bad_spacing")
    if any(k not in responses for k in required):
        missing = [k for k in required if k not in responses]
        raise ValueError(f"missing conditions: {missing}")
    intact = responses["intact"]
    effect_a = intact - responses["disrupt_a"]
    effect_b = intact - responses["disrupt_b"]
    interaction = effect_a - (responses["disrupt_b"] - responses["disrupt_both"])
    return {
        "logit_intact": intact,
        "effect_a": effect_a,
        "effect_b": effect_b,
        "interaction": interaction,
        "spacing_effect": intact - responses["bad_spacing"],
        "additive_prediction": responses["disrupt_both"] + effect_a + effect_b,
        "additivity_gap": intact - (responses["disrupt_both"] + effect_a + effect_b),
    }
