"""Attribution methods: correctness against brute force and known behaviour.

The checks that matter here are the ones a plausible-looking bug would survive:
Integrated Gradients completeness against the actual logit difference,
mutagenesis against an explicit brute-force loop, and determinism.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from strandxai.nn.cnn import CNNConfig, build_model
from strandxai.xai import attribution as attr


@pytest.fixture
def tiny_model():
    torch.manual_seed(0)
    model = build_model(CNNConfig(conv_channels=(8, 8), kernel_sizes=(5, 3), fc_hidden=8))
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


@pytest.fixture
def one_hot():
    rng = np.random.default_rng(7)
    bases = rng.integers(0, 4, size=(3, 20))
    x = np.zeros((3, 4, 20), dtype=np.float32)
    for b in range(3):
        for i in range(20):
            x[b, bases[b, i], i] = 1.0
    return torch.from_numpy(x)


class _Linear(nn.Module):
    """F(x) = <w, x> + b — a model whose attributions are known exactly."""

    def __init__(self, weight: torch.Tensor, bias: float = 0.3):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.bias = nn.Parameter(torch.tensor(bias), requires_grad=False)

    def forward(self, x):
        return (x * self.weight).flatten(1).sum(dim=1) + self.bias


def test_attribution_requires_eval_mode(tiny_model, one_hot):
    tiny_model.train()
    with pytest.raises(RuntimeError, match="eval"):
        attr.saliency(tiny_model, one_hot)


def test_saliency_and_grad_shapes_are_finite(tiny_model, one_hot):
    grad = attr.saliency(tiny_model, one_hot)
    assert grad.shape == one_hot.shape
    assert torch.isfinite(grad).all()


def test_input_x_gradient_zeroes_unobserved_channels(tiny_model, one_hot):
    attribution = attr.input_x_gradient(tiny_model, one_hot)
    assert torch.allclose(attribution[one_hot == 0], torch.zeros(1))


def test_integrated_gradients_is_exact_for_a_linear_model():
    """IG on a linear model equals (x - baseline) * w regardless of steps."""
    torch.manual_seed(1)
    weight = torch.randn(4, 6)
    model = _Linear(weight).eval()
    x = torch.zeros(1, 4, 6)
    x[0, 1, :] = 1.0
    ig = attr.integrated_gradients(model, x, baseline="zero", steps=8)
    assert torch.allclose(ig[0], x[0] * weight, atol=1e-5)


def test_integrated_gradients_completeness_gap_is_small(tiny_model, one_hot):
    ig = attr.integrated_gradients(tiny_model, one_hot, baseline="zero", steps=128)
    gap = attr.completeness_gap(tiny_model, one_hot, ig, baseline="zero")
    assert gap.abs().max() < 5e-2


def test_integrated_gradients_completeness_improves_with_steps(tiny_model, one_hot):
    coarse = attr.completeness_gap(
        tiny_model, one_hot,
        attr.integrated_gradients(tiny_model, one_hot, steps=2), baseline="zero",
    ).abs().max()
    fine = attr.completeness_gap(
        tiny_model, one_hot,
        attr.integrated_gradients(tiny_model, one_hot, steps=256), baseline="zero",
    ).abs().max()
    assert fine <= coarse


def test_uniform_baseline_has_quarter_mass_everywhere(one_hot):
    base = attr.baseline_tensor("uniform", one_hot)
    assert torch.allclose(base, torch.full_like(one_hot, 0.25))
    assert torch.allclose(base.sum(dim=1), torch.ones(one_hot.shape[0], one_hot.shape[2]))


def test_unknown_baseline_is_rejected(one_hot):
    with pytest.raises(ValueError, match="unknown baseline"):
        attr.baseline_tensor("shuffled", one_hot)


def test_mutagenesis_matches_brute_force(tiny_model, one_hot):
    """Every delta must equal an explicitly recomputed forward pass."""
    _, deltas = attr.in_silico_mutagenesis(tiny_model, one_hot)
    with torch.no_grad():
        reference = tiny_model(one_hot)
    rng = np.random.default_rng(3)
    checked = 0
    for b in range(one_hot.shape[0]):
        for i in rng.choice(one_hot.shape[2], size=4, replace=False):
            observed = int(one_hot[b, :, i].argmax())
            for c in range(4):
                if c == observed:
                    assert deltas[b, c, i] == 0.0
                    continue
                mutant = one_hot[b : b + 1].clone()
                mutant[0, :, i] = 0.0
                mutant[0, c, i] = 1.0
                with torch.no_grad():
                    expected = tiny_model(mutant)[0] - reference[b]
                assert torch.allclose(deltas[b, c, int(i)], expected, atol=1e-5)
                checked += 1
    assert checked > 0


def test_mutagenesis_attribution_is_the_negated_delta(tiny_model, one_hot):
    attribution, deltas = attr.in_silico_mutagenesis(tiny_model, one_hot)
    assert torch.allclose(attribution, -deltas)


def test_attribution_is_deterministic(tiny_model, one_hot):
    first = attr.saliency(tiny_model, one_hot)
    second = attr.saliency(tiny_model, one_hot)
    assert torch.equal(first, second)
    ig_a = attr.integrated_gradients(tiny_model, one_hot, steps=16)
    ig_b = attr.integrated_gradients(tiny_model, one_hot, steps=16)
    assert torch.equal(ig_a, ig_b)


def test_attribution_does_not_modify_model_weights(tiny_model, one_hot):
    from strandxai.xai.models import weights_fingerprint

    before = weights_fingerprint(tiny_model)
    attr.saliency(tiny_model, one_hot)
    attr.integrated_gradients(tiny_model, one_hot, steps=4)
    attr.in_silico_mutagenesis(tiny_model, one_hot)
    assert weights_fingerprint(tiny_model) == before


def test_observed_projection_of_saliency_equals_input_x_gradient(tiny_model, one_hot):
    """An analytic identity on one-hot input — asserted so it stays visible."""
    sal = attr.project_to_nucleotide(
        attr.saliency(tiny_model, one_hot), one_hot, projection="observed"
    )
    ixg = attr.project_to_nucleotide(
        attr.input_x_gradient(tiny_model, one_hot), one_hot, projection="observed"
    )
    assert np.allclose(sal, ixg)


def test_channel_l2_projection_differs_from_observed(tiny_model, one_hot):
    grad = attr.saliency(tiny_model, one_hot)
    observed = attr.project_to_nucleotide(grad, one_hot, projection="observed")
    l2 = attr.project_to_nucleotide(grad, one_hot, projection="channel_l2")
    assert not np.allclose(observed, l2)
    assert (l2 >= 0).all()


def test_mutagenesis_projection_ignores_the_observed_channel(tiny_model, one_hot):
    attribution, _ = attr.in_silico_mutagenesis(tiny_model, one_hot)
    projected = attr.project_to_nucleotide(
        attribution, one_hot, projection="non_observed_mean"
    )
    manual = []
    for b in range(one_hot.shape[0]):
        row = []
        for i in range(one_hot.shape[2]):
            observed = int(one_hot[b, :, i].argmax())
            others = [attribution[b, c, i] for c in range(4) if c != observed]
            row.append(float(sum(others) / 3))
        manual.append(row)
    assert np.allclose(projected, np.array(manual), atol=1e-6)


def test_observed_projection_of_mutagenesis_would_be_zero(tiny_model, one_hot):
    """Why mutagenesis needs its own rule, asserted rather than asserted-in-prose."""
    attribution, _ = attr.in_silico_mutagenesis(tiny_model, one_hot)
    projected = attr.project_to_nucleotide(
        attribution, one_hot, projection="observed"
    )
    assert np.allclose(projected, 0.0)


def test_unknown_projection_is_rejected(tiny_model, one_hot):
    with pytest.raises(ValueError, match="unknown projection"):
        attr.project_to_nucleotide(
            attr.saliency(tiny_model, one_hot), one_hot, projection="softmax"
        )
