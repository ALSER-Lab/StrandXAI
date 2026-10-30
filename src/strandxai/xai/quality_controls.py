"""Synthetic explanations of mathematically known localization quality.

Step 4 could not tell whether evaluator ranking instability meant anything,
because every real attribution method localized the motif almost perfectly and
their faithfulness intervals overlapped. Reordering near-ties is not evidence
about evaluators.

This module removes that ambiguity by constructing explanations whose
ground-truth localization quality is *known in advance*, spanning the full
range from perfect to worthless. A faithfulness evaluator that cannot order
*these* is not failing on a subtle distinction — it is failing on a ladder
built to be easy.

**Three independent degradation mechanisms**, so a result cannot be an artifact
of one particular way of making an explanation worse. Each is parameterised to
hit the same nominal precision@k levels, which is what makes them comparable:

``shift(s)``
    Move the evidence mask ``s`` positions along the sequence. For a mask made
    of contiguous spans of width ``w``, the overlap with truth is
    ``max(0, w - s)`` per span, so

        precision@k = max(0, w - s) / w          (exact)

``partial(j)``
    Attribute only ``j`` of the ``m`` true evidence positions; the remaining
    top-k slots fill with background. Exactly

        precision@k = j / m                      (exact)

``contaminated(p)``
    Give every true position weight 1 and every background position
    ``lambda * U(0, 1)``. A background position outranks a true one with
    probability ``max(0, 1 - 1/lambda)``, so the expected number of intruders
    into the top ``k`` is ``(L - m)(1 - 1/lambda)`` and

        E[precision@k] = max(0, k - (L - m)(1 - 1/lambda)) / k

    Inverting for a target ``p`` gives the lambda actually used:

        lambda = 1 / (1 - k(1 - p) / (L - m))

    This one is an *expectation* rather than an identity, and it depends on
    sequence length through ``L - m``; both facts are reported rather than
    glossed.

Plus ``random`` (E[precision@k] = m/L) and ``reversed`` (the least-attributed
positions rank first, so precision@k is ~0 by construction).

**Localization quality is not faithfulness.** These controls have known
agreement with the *label-generating rule*. Whether a model actually relies on
that rule is a separate question, and the two are analysed separately
throughout — a model may legitimately use evidence the oracle ignores.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "QualityControl",
    "build_control_ladder",
    "contamination_lambda",
    "expected_precision",
]


@dataclass(frozen=True)
class QualityControl:
    """One rung of the ladder."""

    name: str
    mechanism: str
    parameter: float
    expected_precision: float
    exact: bool  # True when the expectation is an identity, not an average


def contamination_lambda(target_precision: float, length: int, n_evidence: int, k: int) -> float:
    """Lambda giving ``target_precision`` in expectation. See module docstring."""
    background = length - n_evidence
    if background <= 0:
        return 1.0
    excess = k * (1.0 - target_precision) / background
    if excess >= 1.0:
        return float("inf")
    return 1.0 / (1.0 - excess)


def expected_precision(
    mechanism: str, parameter: float, *, length: int, n_evidence: int, span_width: int, k: int
) -> float:
    """Closed-form expected precision@k for a mechanism and parameter."""
    if mechanism == "oracle":
        return 1.0
    if mechanism == "shift":
        return max(0.0, span_width - parameter) / span_width
    if mechanism == "partial":
        return parameter / n_evidence
    if mechanism == "contaminated":
        return float(parameter)  # parameterised directly by its target
    if mechanism == "random":
        return n_evidence / length
    if mechanism == "reversed":
        return 0.0
    raise ValueError(f"unknown mechanism {mechanism!r}")


def _shifted(mask: np.ndarray, shift: int) -> np.ndarray:
    out = np.zeros_like(mask, dtype=np.float64)
    length = mask.size
    positions = np.where(mask > 0)[0]
    moved = positions + shift
    moved = moved[(moved >= 0) & (moved < length)]
    out[moved] = 1.0
    return out


def _control_map(
    control: QualityControl,
    mask: np.ndarray,
    rng: np.random.Generator,
    *,
    k: int,
) -> np.ndarray:
    """One attribution map implementing ``control`` for one sequence."""
    length = mask.size
    evidence = np.where(mask > 0)[0]
    # A tiny deterministic ramp breaks ties without changing which positions
    # outrank which group, so the deterministic rank policy stays meaningful.
    jitter = np.linspace(0.0, 1e-6, length)

    if control.mechanism == "oracle":
        return mask.astype(np.float64) + jitter

    if control.mechanism == "shift":
        return _shifted(mask, int(control.parameter)) + jitter

    if control.mechanism == "partial":
        out = np.zeros(length, dtype=np.float64)
        keep = evidence[: int(control.parameter)]
        out[keep] = 1.0
        # Fill the remaining top-k slots with background, so the map still has
        # k high positions and precision is driven purely by how many are true.
        background = np.setdiff1d(np.arange(length), evidence, assume_unique=False)
        filler = rng.choice(background, size=min(len(background), k), replace=False)
        out[filler] = 0.5
        return out + jitter

    if control.mechanism == "contaminated":
        scale = contamination_lambda(
            control.expected_precision, length, evidence.size, k
        )
        out = rng.uniform(0.0, 1.0, size=length) * (0.0 if np.isinf(scale) else scale)
        if np.isinf(scale):
            out = rng.uniform(0.0, 1.0, size=length) * 1e6
        out[evidence] = 1.0
        return out

    if control.mechanism == "random":
        return rng.normal(size=length)

    if control.mechanism == "reversed":
        base = mask.astype(np.float64) + rng.uniform(0, 1e-3, size=length)
        return base.max() - base

    raise ValueError(f"unknown mechanism {control.mechanism!r}")


def build_control_ladder(
    *, length: int, n_evidence: int, span_width: int, k: int
) -> list[QualityControl]:
    """The ladder, ordered from perfect to worthless."""
    ladder: list[QualityControl] = [
        QualityControl("oracle", "oracle", 0, 1.0, exact=True)
    ]
    for shift in (1, 2, 4, 6, 8):
        ladder.append(
            QualityControl(
                f"shift_{shift}", "shift", shift,
                expected_precision("shift", shift, length=length,
                                   n_evidence=n_evidence, span_width=span_width, k=k),
                exact=True,
            )
        )
    for keep in (int(n_evidence * 0.75), int(n_evidence * 0.5), int(n_evidence * 0.25)):
        ladder.append(
            QualityControl(
                f"partial_{keep}", "partial", keep,
                expected_precision("partial", keep, length=length,
                                   n_evidence=n_evidence, span_width=span_width, k=k),
                exact=True,
            )
        )
    for target in (0.75, 0.5, 0.25, 0.0):
        ladder.append(
            QualityControl(
                f"contaminated_{int(target * 100):02d}", "contaminated", target,
                target, exact=False,
            )
        )
    ladder.append(
        QualityControl("random", "random", 0,
                       expected_precision("random", 0, length=length,
                                          n_evidence=n_evidence, span_width=span_width, k=k),
                       exact=False)
    )
    ladder.append(QualityControl("reversed", "reversed", 0, 0.0, exact=True))
    return ladder


def control_attributions(
    ladder: list[QualityControl],
    masks: np.ndarray,
    *,
    k: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """``(n_sequences, L)`` attribution map per control, reproducible from ``seed``."""
    out: dict[str, np.ndarray] = {}
    for control in ladder:
        rng = np.random.default_rng([seed, abs(hash(control.name)) % (2**31)])
        out[control.name] = np.stack(
            [_control_map(control, mask, rng, k=k) for mask in masks]
        )
    return out
