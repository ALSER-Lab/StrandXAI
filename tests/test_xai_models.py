"""Step 3 must consume the Step 2 checkpoints without altering them."""

from __future__ import annotations

import json

import pytest
import torch

from strandxai.xai.models import (
    default_manifest_path,
    load_manifest,
    load_model,
    verify_checkpoint,
    weights_fingerprint,
)

pytestmark = pytest.mark.skipif(
    not default_manifest_path().exists(),
    reason="Step 2 checkpoint manifest not present",
)


def test_manifest_covers_the_full_step_2_grid():
    entries = load_manifest()
    assert len(entries) == 12
    assert sorted({e.length_bp for e in entries}) == [150, 300]
    assert sorted({e.model for e in entries}) == ["rc_augmented", "standard"]
    assert sorted({e.seed for e in entries}) == [0, 1, 2]


def test_every_checkpoint_matches_its_recorded_checksum():
    failures = [v for v in map(verify_checkpoint, load_manifest()) if not v["matches"]]
    assert failures == []


def test_loaded_model_is_in_eval_mode_with_frozen_weights():
    entry = load_manifest()[0]
    model = load_model(entry, torch.device("cpu"))
    assert model.training is False
    # Frozen on purpose: attribution differentiates the input, never the weights.
    assert all(not p.requires_grad for p in model.parameters())
    # n_parameters() counts only trainable tensors, which is now zero by design,
    # so compare the full parameter count against what Step 2 recorded.
    assert sum(p.numel() for p in model.parameters()) == entry.n_parameters
    assert model.n_parameters() == 0


def test_a_tampered_checksum_is_refused():
    entry = load_manifest()[0]
    tampered = type(entry)(**{**entry.__dict__, "sha256": "0" * 64})
    with pytest.raises(RuntimeError, match="failed verification"):
        load_model(tampered, torch.device("cpu"))


def test_fingerprint_changes_when_a_weight_changes():
    entry = load_manifest()[0]
    model = load_model(entry, torch.device("cpu"))
    before = weights_fingerprint(model)
    assert weights_fingerprint(model) == before
    with torch.no_grad():
        next(iter(model.parameters())).add_(1.0)
    assert weights_fingerprint(model) != before


def test_a_forward_pass_leaves_the_weights_untouched():
    entry = load_manifest()[0]
    model = load_model(entry, torch.device("cpu"))
    before = weights_fingerprint(model)
    x = torch.zeros(2, 4, entry.length_bp)
    x[:, 0, :] = 1.0
    model(x)
    assert weights_fingerprint(model) == before
