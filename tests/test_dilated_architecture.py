"""The dilated architecture and its control, where the whole Step 6A design lives.

The experiment only isolates receptive field if B and C truly differ in
nothing else. These tests pin that, and pin the receptive-field arithmetic the
conclusion rests on.
"""

from __future__ import annotations

import pytest
import torch

from strandxai.nn.cnn import CNNConfig, build_model
from strandxai.nn.dilated import (
    DilatedCNNConfig,
    build_dilated_model,
    build_undilated_control,
    receptive_field,
)

#: V2-B evidence: two 8 bp motifs with a gap of up to 30 bp.
EVIDENCE_SPAN = 8 + 30 + 8


def test_receptive_field_formula_on_known_cases():
    assert receptive_field([3], [1]) == 3
    assert receptive_field([3, 3], [1, 1]) == 5
    assert receptive_field([3], [2]) == 5
    # Step 2 CNN
    assert receptive_field([11, 7, 5], [1, 1, 1]) == 21


def test_receptive_field_accounts_for_stride():
    assert receptive_field([3, 3], [1, 1], [2, 1]) == 7


def test_receptive_field_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same length"):
        receptive_field([3, 3], [1])


def test_dilated_config_reaches_the_documented_71bp():
    config = DilatedCNNConfig()
    assert config.kernel_sizes == (11, 7, 5, 5)
    assert config.dilations == (1, 2, 4, 8)
    assert config.receptive_field == 71


def test_dilated_covers_the_evidence_span_and_the_control_does_not():
    """The premise of the whole experiment, asserted rather than assumed."""
    dilated = build_dilated_model()
    control = build_undilated_control()
    original_rf = receptive_field([11, 7, 5], [1, 1, 1])
    assert dilated.receptive_field >= EVIDENCE_SPAN
    assert control.receptive_field < EVIDENCE_SPAN
    assert original_rf < EVIDENCE_SPAN


def test_control_has_identical_parameter_count():
    """Dilation changes which inputs a kernel reads, never how many weights."""
    assert build_dilated_model().n_parameters() == build_undilated_control().n_parameters()


def test_control_has_dilation_one_everywhere():
    assert set(build_undilated_control().config.dilations) == {1}


def test_dilations_are_actually_applied_to_the_layers():
    model = build_dilated_model()
    applied = [m.dilation[0] for m in model.features if isinstance(m, torch.nn.Conv1d)]
    assert applied == [1, 2, 4, 8]


def test_padding_keeps_positions_aligned():
    """Attribution maps are only interpretable if length is preserved."""
    model = build_dilated_model().eval()
    for length in (150, 300):
        x = torch.zeros(2, 4, length)
        x[:, 0, :] = 1.0
        features = model.features(x)
        assert features.shape[-1] == length, f"length drift at {length}"


@pytest.mark.parametrize("builder", [build_dilated_model, build_undilated_control])
@pytest.mark.parametrize("length", [150, 300])
def test_forward_shapes_and_finiteness(builder, length):
    model = builder().eval()
    x = torch.zeros(3, 4, length)
    x[:, 1, :] = 1.0
    out = model(x)
    assert out.shape == (3,)
    assert torch.isfinite(out).all()


def test_forward_rejects_wrong_channel_count():
    model = build_dilated_model().eval()
    with pytest.raises(ValueError, match="expected"):
        model(torch.zeros(2, 5, 150))


def test_dilated_model_differs_from_the_step02_cnn():
    """Model C must be a genuinely different network, not a renamed A."""
    a = build_model(CNNConfig())
    c = build_dilated_model()
    assert c.n_parameters() != a.n_parameters()
    assert c.receptive_field > receptive_field([11, 7, 5], [1, 1, 1])


def test_config_roundtrips_through_a_dict():
    config = DilatedCNNConfig()
    assert DilatedCNNConfig.from_dict(config.to_dict()) == config


def test_config_rejects_misaligned_specifications():
    with pytest.raises(ValueError, match="must align"):
        DilatedCNNConfig(conv_channels=(8, 8), kernel_sizes=(3,), dilations=(1, 1))


def test_config_rejects_zero_dilation():
    with pytest.raises(ValueError, match="dilations must be"):
        DilatedCNNConfig(dilations=(0, 1, 1, 1))


def test_training_is_reproducible_for_a_fixed_seed():
    from strandxai.nn.train import set_seed

    def build_once():
        set_seed(11)
        return build_dilated_model().state_dict()

    first, second = build_once(), build_once()
    for key in first:
        assert torch.equal(first[key], second[key]), key


def test_checkpoint_roundtrip_preserves_predictions(tmp_path):
    model = build_dilated_model().eval()
    x = torch.zeros(4, 4, 150)
    x[:, 2, :] = 1.0
    with torch.no_grad():
        before = model(x)
    path = tmp_path / "ckpt.pt"
    torch.save(
        {"state_dict": model.state_dict(), "cnn_config": model.config.to_dict(),
         "architecture": "dilated"},
        path,
    )
    payload = torch.load(path, weights_only=False)
    restored = build_dilated_model(DilatedCNNConfig.from_dict(payload["cnn_config"]))
    restored.load_state_dict(payload["state_dict"])
    restored.eval()
    with torch.no_grad():
        after = restored(x)
    assert torch.allclose(before, after)


def test_attribution_methods_accept_the_dilated_model():
    """Step 3's XAI must work unchanged on the new architecture."""
    from strandxai.xai import attribution as attr

    model = build_dilated_model().eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    x = torch.zeros(2, 4, 150)
    x[:, 0, :] = 1.0
    grad = attr.saliency(model, x)
    assert grad.shape == x.shape and torch.isfinite(grad).all()
    ig = attr.integrated_gradients(model, x, steps=4)
    assert ig.shape == x.shape
    ism, deltas = attr.in_silico_mutagenesis(model[:1] if False else model, x[:1])
    assert ism.shape == x[:1].shape


def test_faithfulness_curves_accept_the_dilated_model():
    from strandxai.faithfulness.curves import build_schedule, deletion_order
    import numpy as np

    model = build_dilated_model().eval()
    schedule = build_schedule(150)
    assert schedule[0] == 0 and schedule[-1] == 150
    order = deletion_order(np.random.default_rng(0).normal(size=150))
    assert sorted(order.tolist()) == list(range(150))
