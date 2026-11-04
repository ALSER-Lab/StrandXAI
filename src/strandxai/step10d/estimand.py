"""The faithfulness estimand, and operator consensus (not a confidence interval).

Two conceptual corrections to the previous design.

**The intervention operator defines the estimand; it is not noise around a
single one.** For a model m, input x and position p,

    reliance_F(m, x, p) = E_{x' ~ F(x, p)} | m(x) - m(x') |

is a different quantity for each family F. Masking with N and substituting a
real base answer different questions, so disagreement between them is not
measurement error to be averaged away. The operator must be named as part of
the estimand.

**``|r_mask - r_sub| / 2`` is not a standard deviation.** It is the half-range
of two values; the sample SD of two values is ``|a - b| / sqrt(2)``, and in
any case two hand-chosen operators are not a random sample from a population
of operators. Writing ``reliance +/- k * SD`` implied a sampling distribution
that does not exist. It is replaced by an explicit **consensus rule**, which
makes the same robustness idea honest:

    confidently positive  :  every operator agrees reliance > tau
    confidently negative  :  every operator agrees reliance < tau
    NOT EVALUABLE         :  the operators disagree

Consensus is a robustness statement about operator choice. It is not a
confidence interval, and it is not ground truth about the model.
"""

from __future__ import annotations

import numpy as np


def operator_consensus_labels(reliances: dict[str, np.ndarray], tau: float) -> dict:
    """Three-way labels from agreement across named intervention operators."""
    names = sorted(reliances)
    stack = np.stack([np.asarray(reliances[n], dtype=float) for n in names])
    above = stack > tau
    pos = above.all(axis=0)
    neg = (~above).all(axis=0)
    evaluable = pos | neg
    return {"operators": names, "labels": pos.astype(int), "evaluable": evaluable,
            "n_positive": int(pos.sum()), "n_negative": int(neg.sum()),
            "n_not_evaluable": int((~evaluable).sum()),
            "fraction_evaluable": float(evaluable.mean()),
            "positive_rate_among_evaluable":
                float(pos.sum() / evaluable.sum()) if evaluable.sum() else float("nan"),
            "rule": "unanimous agreement across operators; disagreement is NOT EVALUABLE",
            "not_a_confidence_interval": True}


def margin_consensus_labels(reliances: dict[str, np.ndarray], tau: float,
                            margin: float) -> dict:
    """Consensus with a relative dead-band around tau.

    ``margin`` is a fraction of tau, so the band scales with the threshold.
    This is a sensitivity knob on the decision rule, not an uncertainty
    estimate.
    """
    names = sorted(reliances)
    stack = np.stack([np.asarray(reliances[n], dtype=float) for n in names])
    hi, lo = tau * (1.0 + margin), tau * (1.0 - margin)
    pos = (stack > hi).all(axis=0)
    neg = (stack < lo).all(axis=0)
    evaluable = pos | neg
    return {"operators": names, "margin": float(margin), "labels": pos.astype(int),
            "evaluable": evaluable, "n_positive": int(pos.sum()),
            "n_negative": int(neg.sum()), "n_not_evaluable": int((~evaluable).sum()),
            "fraction_evaluable": float(evaluable.mean())}


def ood_report(base: np.ndarray, perturbed: dict[str, np.ndarray],
               n_token_frequency: float) -> dict:
    """Is masking with N an out-of-distribution intervention?

    The reconstructed sequences contain N only where a base was uncallable or
    heteroresistant, which is rare. If N is effectively absent from training,
    a model's response to an N inserted at an arbitrary position may reflect
    surprise at an unseen token rather than reliance on that position.
    """
    out = {"n_token_frequency_in_data": float(n_token_frequency), "by_operator": {}}
    for name, p in perturbed.items():
        d = np.abs(np.asarray(p) - np.asarray(base))
        out["by_operator"][name] = {
            "mean_abs_shift": float(d.mean()), "median_abs_shift": float(np.median(d)),
            "p99_abs_shift": float(np.percentile(d, 99)),
            "mean_signed_shift": float((np.asarray(p) - np.asarray(base)).mean())}
    return out


def quality_ladder(labels: np.ndarray, rng,
                   levels=(0.40, 0.20, 0.10, 0.05, 0.0, -0.10)) -> dict:
    """Synthetic explanations of KNOWN relative quality.

    A benchmark that cannot order explanations whose quality is known by
    construction cannot be trusted to order real ones.

    ``level`` is the weight on the label signal against uniform noise. The
    levels are deliberately small: with binary labels and uniform noise, any
    weight at or above 0.5 lets the label term dominate every draw, so the
    ranking - and therefore average precision - saturates and several rungs of
    the ladder become indistinguishable. These values keep the gradient real.
    """
    labels = np.asarray(labels, dtype=float)
    noise = rng.random(labels.shape)
    names = {0.40: "very_strong", 0.20: "strong", 0.10: "medium",
             0.05: "weak", 0.0: "random", -0.10: "anti"}
    return {names.get(lv, f"level_{lv}"): lv * labels + noise for lv in levels}


def ladder_is_ordered(errors: dict[str, float],
                      expected=("very_strong", "strong", "medium", "weak",
                                "random", "anti")) -> dict:
    """Does the error metric recover the known quality ordering?"""
    present = [n for n in expected if n in errors]
    vals = [errors[n] for n in present]
    inversions = sum(1 for i in range(len(vals)) for j in range(i + 1, len(vals))
                     if vals[i] > vals[j])
    total = len(vals) * (len(vals) - 1) // 2
    return {"expected_order": present, "observed_errors": vals,
            "inversions": int(inversions), "pairs": int(total),
            "concordance": float(1 - inversions / total) if total else float("nan"),
            "monotone": bool(inversions == 0)}
