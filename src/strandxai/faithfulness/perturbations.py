"""Perturbation operators for faithfulness evaluation.

Every operator is expressed the same way: given a one-hot batch it returns a
**replacement tensor** of the same shape saying what each position *would*
become if it were perturbed. The actual perturbation is then

    perturbed = where(selected, replacement, original)

Separating "what to replace with" (the operator) from "which positions to
replace" (the attribution ranking and the step schedule) buys three things
that matter for this experiment:

- the operator becomes the single experimental variable, with position
  selection held fixed across operators;
- reverse-complement coupling is exact rather than approximate. Complementing
  and reversing the forward replacement table gives the RC replacement table,
  so a biological position receives corresponding complemented replacements in
  both orientations whatever randomness the operator used;
- replacements are drawn once per sequence, so a deletion curve's successive
  steps are nested rather than independently resampled.

**These operators are not interchangeable and not all of them are DNA.**
``zero_mask`` produces a vector that is not a nucleotide at all, ``all_a``
produces a homopolymer no sampling process would generate, and even the
composition-matched operator only matches first-order frequencies. None is
claimed to be distribution-preserving; :mod:`strandxai.faithfulness.validity`
measures what each one actually does to the sequence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

__all__ = [
    "OPERATORS",
    "PerturbationOperator",
    "all_a_replacement",
    "apply_replacement",
    "build_replacement",
    "composition_matched_replacement",
    "matched_negative_replacement",
    "random_substitution_replacement",
    "zero_mask_replacement",
]

BASES = "ACGT"


@dataclass(frozen=True)
class PerturbationOperator:
    """One operator, with its scientific status attached to it.

    ``valid_dna`` records whether the result is still a one-hot nucleotide
    sequence. ``in_distribution`` records whether the result is plausibly a
    draw from the benchmark's generative process — ``False`` marks a
    deliberate out-of-distribution control, which is a different thing from a
    broken operator.
    """

    name: str
    description: str
    valid_dna: bool
    in_distribution: bool
    needs_pair: bool = False


OPERATORS: dict[str, PerturbationOperator] = {
    "random_substitution": PerturbationOperator(
        "random_substitution",
        "Each position replaced by one of the three other bases, uniformly.",
        valid_dna=True,
        in_distribution=False,  # uniform != the benchmark's background
    ),
    "composition_matched": PerturbationOperator(
        "composition_matched",
        "Replacement sampled from the sequence's own base frequencies.",
        valid_dna=True,
        in_distribution=True,  # first-order composition only; see validity
    ),
    "all_a": PerturbationOperator(
        "all_a",
        "Every perturbed position set to A. Deliberately simplistic control.",
        valid_dna=True,
        in_distribution=False,
    ),
    "zero_mask": PerturbationOperator(
        "zero_mask",
        "One-hot vector set to zeros. Not a nucleotide; numerical control.",
        valid_dna=False,
        in_distribution=False,
    ),
    "matched_negative": PerturbationOperator(
        "matched_negative",
        "Positions taken from the Step 1 composition-matched negative partner.",
        valid_dna=True,
        in_distribution=True,
        needs_pair=True,
    ),
}


def _one_hot_from_indices(indices: np.ndarray) -> np.ndarray:
    """``(B, L)`` base indices -> ``(B, 4, L)`` one-hot."""
    batch, length = indices.shape
    out = np.zeros((batch, 4, length), dtype=np.float32)
    rows = np.arange(batch)[:, None]
    cols = np.arange(length)[None, :]
    out[rows, indices, cols] = 1.0
    return out


def random_substitution_replacement(
    one_hot: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Uniform over the three bases that are *not* the observed one.

    Guaranteeing a different base is what makes this a substitution rather
    than a coin flip that sometimes does nothing: the offset trick below picks
    one of the three alternatives by construction.
    """
    observed = one_hot.argmax(axis=1)  # (B, L)
    offset = rng.integers(1, 4, size=observed.shape)
    return _one_hot_from_indices((observed + offset) % 4)


def composition_matched_replacement(
    one_hot: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Sampled from each sequence's own base frequencies.

    Unlike :func:`random_substitution_replacement` this may redraw the base
    already present — that is the point, since forcing a change would itself
    distort composition. The resulting fraction of no-op replacements is
    measured and reported rather than hidden.
    """
    batch, _, length = one_hot.shape
    observed = one_hot.argmax(axis=1)
    out = np.empty_like(observed)
    for b in range(batch):
        counts = np.bincount(observed[b], minlength=4).astype(np.float64)
        probabilities = counts / counts.sum()
        out[b] = rng.choice(4, size=length, p=probabilities)
    return _one_hot_from_indices(out)


def all_a_replacement(one_hot: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Everything becomes A. Positions already A are unchanged by construction."""
    observed = one_hot.argmax(axis=1)
    return _one_hot_from_indices(np.zeros_like(observed))


def zero_mask_replacement(one_hot: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """All-zero vectors.

    This is **not** the nucleotide N — N would be 0.25 everywhere, or a
    four-way ambiguity. A zero vector is an input the encoder can never
    produce, so the model is being queried off its input manifold entirely.
    """
    return np.zeros_like(one_hot, dtype=np.float32)


def matched_negative_replacement(
    one_hot: np.ndarray, rng: np.random.Generator, *, partner: np.ndarray
) -> np.ndarray:
    """Take the replacement bases from the matched-negative partner sequence.

    Step 1 built each negative by substituting a composition-matched segment
    at exactly the span the positive's motif occupies, so restricting this
    operator to the motif span yields a controlled intervention that changes
    the label-generating content while holding composition and everything
    outside the span fixed.
    """
    if partner.shape != one_hot.shape:
        raise ValueError(
            f"partner shape {partner.shape} != input {one_hot.shape}"
        )
    return partner.astype(np.float32)


_BUILDERS: dict[str, Callable[..., np.ndarray]] = {
    "random_substitution": random_substitution_replacement,
    "composition_matched": composition_matched_replacement,
    "all_a": all_a_replacement,
    "zero_mask": zero_mask_replacement,
    "matched_negative": matched_negative_replacement,
}


def build_replacement(
    operator: str,
    one_hot: np.ndarray,
    *,
    seed: int,
    partner: np.ndarray | None = None,
) -> np.ndarray:
    """Replacement table for ``operator``, drawn once per call.

    ``seed`` makes the draw reproducible: the same operator, inputs and seed
    always produce the same table, which is what lets a deletion curve's steps
    be nested and lets forward and RC evaluations be coupled.
    """
    if operator not in _BUILDERS:
        raise ValueError(f"unknown operator {operator!r}; expected one of {sorted(_BUILDERS)}")
    rng = np.random.default_rng(seed)
    if operator == "matched_negative":
        if partner is None:
            raise ValueError("matched_negative requires the partner sequence")
        return matched_negative_replacement(one_hot, rng, partner=partner)
    return _BUILDERS[operator](one_hot, rng)


def apply_replacement(
    one_hot: np.ndarray, replacement: np.ndarray, selected: np.ndarray
) -> np.ndarray:
    """``selected`` is ``(B, L)`` boolean: True where the replacement applies."""
    if selected.shape != (one_hot.shape[0], one_hot.shape[2]):
        raise ValueError(
            f"selected {selected.shape} does not match (B, L) of {one_hot.shape}"
        )
    mask = selected[:, None, :]
    return np.where(mask, replacement, one_hot).astype(np.float32)
