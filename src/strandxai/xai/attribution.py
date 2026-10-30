"""Attribution methods for the Step 2 DNA CNNs.

Every method takes a ``(B, 4, L)`` one-hot batch and returns a channel-level
``(B, 4, L)`` attribution. Two conventions hold throughout:

**Target.** Attribution is always of the raw positive-class *logit*, never the
sigmoid probability. Near-saturated probabilities have near-zero gradients, so
explaining the probability of a confident model mostly explains the sigmoid.

**Sign.** Positive attribution means "pushes the positive-class logit up".
Gradient methods give this directly. In silico mutagenesis does not — there a
*destructive* substitution lowers the logit — so its attribution is negated to
match (see :func:`in_silico_mutagenesis`).

Channel-level maps become nucleotide-level maps through
:func:`project_to_nucleotide`, whose rule differs by method family and is
documented there.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
from torch import nn

__all__ = [
    "GRADIENT_METHODS",
    "ISM_METHOD",
    "METHOD_FAMILY",
    "baseline_tensor",
    "deeplift",
    "in_silico_mutagenesis",
    "input_x_gradient",
    "integrated_gradients",
    "project_to_nucleotide",
    "saliency",
]

#: Gradient-family method kinds.
GRADIENT_METHODS = ("saliency", "input_x_gradient", "integrated_gradients", "deeplift")
#: The mutagenesis method kind.
ISM_METHOD = "in_silico_mutagenesis"

METHOD_FAMILY = {name: "gradient" for name in GRADIENT_METHODS}
METHOD_FAMILY[ISM_METHOD] = "mutagenesis"

#: Projection used when a method spec does not name one.
DEFAULT_PROJECTION = {name: "observed" for name in GRADIENT_METHODS}
DEFAULT_PROJECTION[ISM_METHOD] = "non_observed_mean"


def _require_eval(model: nn.Module) -> None:
    """Attribution on a training-mode model would be stochastic (dropout)."""
    if model.training:
        raise RuntimeError(
            "model must be in eval() mode: dropout and BatchNorm would make "
            "attributions non-deterministic"
        )


def _logits(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    out = model(x)
    return out.squeeze(-1) if out.dim() > 1 else out


def _grad_wrt_input(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """d(logit)/d(input) for a batch. No ``no_grad`` anywhere on this path."""
    _require_eval(model)
    x = x.clone().detach().requires_grad_(True)
    logits = _logits(model, x)
    (grad,) = torch.autograd.grad(logits.sum(), x)
    return grad.detach()


def saliency(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Raw gradient of the logit with respect to the one-hot input."""
    return _grad_wrt_input(model, x)


def input_x_gradient(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Element-wise ``input * gradient``.

    On one-hot input this zeroes every channel except the observed base, so the
    channel sum and the observed-channel value coincide.
    """
    return x.detach() * _grad_wrt_input(model, x)


def baseline_tensor(kind: str, x: torch.Tensor) -> torch.Tensor:
    """Reference input for path methods.

    ``zero``
        All-zero input. Not a DNA sequence at all — no base is present.
    ``uniform``
        0.25 in every channel: the expected one-hot under a uniform base
        distribution. Also not a realisable sequence, but it keeps the total
        per-position mass at 1 like a real encoding.

    Both are *numerical* references, not biologically valid sequences, and
    attributions are only interpretable relative to the one chosen.
    """
    if kind == "zero":
        return torch.zeros_like(x)
    if kind == "uniform":
        return torch.full_like(x, 0.25)
    raise ValueError(f"unknown baseline {kind!r}; expected 'zero' or 'uniform'")


def integrated_gradients(
    model: nn.Module,
    x: torch.Tensor,
    *,
    baseline: str | torch.Tensor = "zero",
    steps: int = 64,
) -> torch.Tensor:
    """Integrated Gradients with a Riemann midpoint rule.

    The midpoint rule is used rather than the left endpoint because it is
    exact for linear segments and converges faster, which matters for the
    completeness gap reported alongside these attributions.
    """
    _require_eval(model)
    if steps < 1:
        raise ValueError("steps must be >= 1")
    base = baseline_tensor(baseline, x) if isinstance(baseline, str) else baseline
    if base.shape != x.shape:
        raise ValueError(f"baseline shape {tuple(base.shape)} != input {tuple(x.shape)}")

    x = x.detach()
    base = base.detach()
    delta = x - base
    total = torch.zeros_like(x)
    for step in range(steps):
        alpha = (step + 0.5) / steps  # midpoint
        point = base + alpha * delta
        total += _grad_wrt_input(model, point)
    return delta * total / steps


def completeness_gap(
    model: nn.Module,
    x: torch.Tensor,
    attribution: torch.Tensor,
    *,
    baseline: str | torch.Tensor = "zero",
) -> torch.Tensor:
    """``sum(IG) - (F(x) - F(baseline))`` per example.

    Integrated Gradients satisfies completeness exactly in the limit of
    infinite steps; this is the residual integration error at the step count
    actually used, and is reported rather than assumed negligible.
    """
    _require_eval(model)
    base = baseline_tensor(baseline, x) if isinstance(baseline, str) else baseline
    with torch.no_grad():  # safe: no gradient is needed for the target values
        delta_f = _logits(model, x) - _logits(model, base)
    return attribution.sum(dim=(1, 2)) - delta_f


def deeplift(
    model: nn.Module, x: torch.Tensor, *, baseline: str | torch.Tensor = "zero"
) -> torch.Tensor:
    """DeepLIFT (Rescale) via Captum, if Captum is importable.

    Raises :class:`ImportError` when Captum is absent so the caller can record
    the method as unavailable rather than silently substituting a different
    method under the DeepLIFT name.
    """
    from captum.attr import DeepLift  # noqa: PLC0415 - optional dependency

    _require_eval(model)
    base = baseline_tensor(baseline, x) if isinstance(baseline, str) else baseline
    attributions = DeepLift(model).attribute(
        x.clone().detach().requires_grad_(True), baselines=base.detach()
    )
    return attributions.detach()


def in_silico_mutagenesis(
    model: nn.Module, x: torch.Tensor, *, max_rows: int = 8192
) -> tuple[torch.Tensor, torch.Tensor]:
    """Substitute every position with each of the three other bases.

    Returns ``(attribution, delta_logit)``, both ``(B, 4, L)``:

    ``delta_logit[b, c, i]``
        ``logit(x with position i set to base c) - logit(x)``. Exactly zero at
        the observed base, where the substitution is a no-op.
    ``attribution``
        ``-delta_logit``, so a substitution that *lowers* the logit gives
        *positive* attribution. Without this flip the sign convention would be
        opposite to every gradient method and cross-method correlations would
        come out spuriously negative.

    Mutants are built one ``(position, base)`` combination at a time across the
    whole input batch, then scored in chunks of at most ``max_rows`` sequences.
    That costs ``4L`` tensor constructions rather than ``4LB`` element writes,
    which matters at 300 bp where the naive loop dominates the runtime.
    """
    _require_eval(model)
    x = x.detach()
    n_batch, n_channels, length = x.shape

    with torch.no_grad():
        reference = _logits(model, x)
        observed = x.argmax(dim=1)  # (B, L)
        deltas = torch.zeros(n_batch, n_channels, length, device=x.device)

        per_chunk = max(1, max_rows // max(n_batch, 1))
        combinations = [(i, c) for i in range(length) for c in range(n_channels)]
        for start in range(0, len(combinations), per_chunk):
            chunk = combinations[start : start + per_chunk]
            mutants = []
            for position, base in chunk:
                mutant = x.clone()
                mutant[:, :, position] = 0.0
                mutant[:, base, position] = 1.0
                mutants.append(mutant)
            scores = _logits(model, torch.cat(mutants)).view(len(chunk), n_batch)
            for row, (position, base) in enumerate(chunk):
                deltas[:, base, position] = scores[row] - reference

        # A substitution to the base already present changes nothing.
        deltas.scatter_(1, observed.unsqueeze(1), 0.0)

    return -deltas, deltas


def project_to_nucleotide(
    attribution: torch.Tensor | np.ndarray,
    one_hot: torch.Tensor | np.ndarray,
    *,
    projection: str,
) -> np.ndarray:
    """Collapse a ``(B, 4, L)`` channel map to a ``(B, L)`` nucleotide map.

    The rule is passed in explicitly rather than inferred, because "the
    attribution of this nucleotide" genuinely means different things and the
    choice changes the numbers:

    ``observed``
        The value at the channel of the base actually present. This is the
        attribution *of the observed base*; the other three channels describe
        counterfactual bases. For ``input_x_gradient`` and for Integrated
        Gradients against the zero baseline the other channels are identically
        zero, so this also equals the channel sum.

    ``channel_l2``
        The L2 norm over the four channels — an unsigned measure of how much
        the position matters at all, counterfactuals included. This is the
        usual convention for gradient saliency maps.

    ``non_observed_mean``
        The mean over the three channels that are *not* the observed base.
        Required for mutagenesis, whose observed channel is identically zero
        (substituting a base for itself changes nothing), so an ``observed``
        projection would return zero everywhere.

    .. note::
       On strictly one-hot input the ``observed`` projection of ``saliency``
       and of ``input_x_gradient`` are **analytically identical**, because the
       input is 1 at that channel. This is a property of one-hot encoding, not
       a coincidence of these models, and the two therefore cannot be
       distinguished at nucleotide level under that projection. ``channel_l2``
       is what makes saliency a distinct measurement.
    """
    attribution = np.asarray(
        attribution.detach().cpu() if torch.is_tensor(attribution) else attribution,
        dtype=np.float64,
    )
    one_hot = np.asarray(
        one_hot.detach().cpu() if torch.is_tensor(one_hot) else one_hot,
        dtype=np.float64,
    )
    if attribution.shape != one_hot.shape:
        raise ValueError(
            f"attribution {attribution.shape} and one-hot {one_hot.shape} differ"
        )

    if projection == "channel_l2":
        return np.sqrt((attribution**2).sum(axis=-2))

    observed = one_hot.argmax(axis=-2)  # (B, L)
    picked = np.take_along_axis(attribution, observed[..., None, :], axis=-2)[..., 0, :]
    if projection == "observed":
        return picked
    if projection == "non_observed_mean":
        return (attribution.sum(axis=-2) - picked) / (attribution.shape[-2] - 1)
    raise ValueError(
        f"unknown projection {projection!r}; expected 'observed', "
        "'channel_l2' or 'non_observed_mean'"
    )
