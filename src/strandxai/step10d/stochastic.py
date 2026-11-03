"""Correct stochastic inference, and a decomposition of the noise sources.

The first audit called ``model.train()`` to enable dropout. The CNN contains
``nn.BatchNorm1d``, and train mode does two further things: it switches
BatchNorm from running statistics to *batch* statistics, which changes the
predictions, and it **mutates** ``running_mean``/``running_var``, which
corrupts the model for every measurement taken afterwards. The quantity
reported as "MC-dropout noise" was therefore a mixture of dropout and
BatchNorm batch-statistic variation, taken on a model that was being modified
as it was measured.

:func:`mc_dropout` enables dropout only, leaves BatchNorm in eval mode, and
restores the original mode on exit. :func:`state_fingerprint` makes the
no-mutation claim checkable rather than asserted.
"""

from __future__ import annotations

import contextlib
import hashlib

import numpy as np


def state_fingerprint(model) -> str:
    """SHA-256 over every parameter and buffer, for before/after comparison."""
    h = hashlib.sha256()
    for name, t in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(t.detach().cpu().numpy().tobytes())
    return h.hexdigest()


@contextlib.contextmanager
def mc_dropout(model):
    """Enable Dropout for MC sampling while keeping BatchNorm frozen.

    BatchNorm stays in eval mode, so it uses its running statistics and does
    not update them. Only modules that are actually dropout are switched.
    """
    import torch.nn as nn

    was_training = model.training
    model.eval()
    touched = []
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.AlphaDropout)):
            m.train()
            touched.append(m)
    try:
        yield touched
    finally:
        for m in touched:
            m.eval()
        model.train(was_training)


def assert_unchanged(model, before: str, what: str = "model") -> None:
    after = state_fingerprint(model)
    if after != before:
        raise AssertionError(f"{what} parameters or buffers changed during inference")


def variance_components(deterministic: np.ndarray, mc: np.ndarray,
                        across_seeds: np.ndarray, across_operators: np.ndarray) -> dict:
    """Keep the four sources apart rather than collapsing them to one floor.

    Each argument is a vector of per-position standard deviations (or absolute
    differences) measured under one source of variation only. Combining them
    into a single "noise floor", as the first audit did, makes a quantity that
    no decision rule should be compared against.
    """
    def summarise(x, name):
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        if x.size == 0:
            return {"source": name, "n": 0}
        return {"source": name, "n": int(x.size), "median": float(np.median(x)),
                "p90": float(np.percentile(x, 90)), "mean": float(x.mean())}

    return {
        "numerical_inference": summarise(deterministic,
                                         "repeated deterministic evaluation of one model"),
        "mc_dropout": summarise(mc, "dropout sampling, BatchNorm frozen"),
        "across_trained_seeds": summarise(across_seeds, "different random seeds, same data"),
        "across_intervention_operators": summarise(across_operators, "mask vs substitution"),
        "note": "these are different questions. Faithfulness is defined relative to a particular "
                "trained model, so the relevant uncertainty for an oracle label is the within-model "
                "variation (numerical + MC dropout + operator), not the across-seed variation.",
    }


def three_way_labels(reliance: np.ndarray, sd: np.ndarray, tau: float,
                     k: float = 2.0) -> dict:
    """Confidently positive / confidently negative / NOT EVALUABLE around tau.

    The first design required ``reliance > k*sd`` for a position to be
    evaluable at all. Because every tau sat below ``k*sd``, that condition
    admitted only positions whose reliance exceeded the threshold, so the
    evaluable set contained no negatives and average precision was degenerate
    by construction.

    The decision is about tau, so the uncertainty interval belongs around tau:
    a position is confidently positive when ``reliance - k*sd > tau``,
    confidently negative when ``reliance + k*sd < tau``, and otherwise
    undecidable.
    """
    reliance = np.asarray(reliance, dtype=float)
    sd = np.asarray(sd, dtype=float)
    pos = (reliance - k * sd) > tau
    neg = (reliance + k * sd) < tau
    evaluable = pos | neg
    labels = np.where(pos, 1, 0).astype(int)
    return {"labels": labels, "evaluable": evaluable,
            "n_positive": int(pos.sum()), "n_negative": int(neg.sum()),
            "n_not_evaluable": int((~evaluable).sum()),
            "fraction_evaluable": float(evaluable.mean()),
            "positive_rate_among_evaluable":
                float(pos.sum() / evaluable.sum()) if evaluable.sum() else float("nan")}
