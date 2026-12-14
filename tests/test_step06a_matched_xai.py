"""Step 6A Matched XAI: scoring correctness, masks, RC alignment, method identity.

CPU only and small, so it runs on the login node.
"""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from strandxai.xai import attribution as attr  # noqa: E402
from strandxai.xai.localization import localization_metrics, precision_at_k, rank_order  # noqa: E402
from strandxai.step06a_matched_xai.scoring import (  # noqa: E402
    control_rows, record_masks, rowwise_pearson, score_maps, topk_indices, verify_masks,
)


@pytest.fixture(scope="module")
def v2b_positives():
    from strandxai.nn.dataset import load_records
    from strandxai.step05.pipeline import data_dir_for

    try:
        records = load_records(data_dir_for("v2b"))
    except FileNotFoundError:
        pytest.skip("V2-B data not available")
    return [r for r in records if r.split == "test" and r.label == 1]


def test_topk_matches_reference_rank_order_with_ties():
    rng = np.random.default_rng(0)
    maps = np.round(rng.normal(size=(50, 150)), 1)  # many ties
    maps[:, 10:20] = 0.0
    top = topk_indices(maps, 16)
    for i in range(len(maps)):
        assert list(top[i]) == list(rank_order(np.abs(maps[i]))[:16])


def test_p16_matches_reference_localization_metrics(v2b_positives):
    recs = [r for r in v2b_positives if r.length == 150][:40]
    masks = record_masks(recs)
    rng = np.random.default_rng(1)
    maps = rng.normal(size=masks["combined"].shape) + 2.0 * masks["combined"] * rng.random(masks["combined"].shape)
    s = score_maps(maps, masks)
    for i in range(len(recs)):
        ref = localization_metrics(maps[i], masks["combined"][i], k=16)
        assert s["p16"][i] == pytest.approx(ref["precision_at_k"])
        assert s["legacy_p8"][i] == pytest.approx(precision_at_k(np.abs(maps[i]), masks["a"][i], 8))
        assert s["p16"][i] == pytest.approx((s["cov_a"][i] + s["cov_b"][i]) / 2)


def test_masks_are_16_positions_and_align_under_rc(v2b_positives):
    for length in (150, 300):
        check = verify_masks([r for r in v2b_positives if r.length == length])
        assert check["n_positives"] == 150
        for key, value in check.items():
            if key != "n_positives":
                assert value is True, key


def test_controls_behave(v2b_positives):
    recs = [r for r in v2b_positives if r.length == 150][:60]
    g = recs[0].generation
    rows = control_rows(recs, g["motif_a"], g["motif_b"], seed=0)
    by = {}
    for r in rows:
        by.setdefault(r["method"], []).append(r["p16"])
    assert np.mean(by["control_oracle"]) == 1.0
    assert abs(np.mean(by["control_random"]) - 16 / 150) < 0.05
    assert np.mean(by["control_motif_scan"]) > 0.9


def test_signed_saliency_equals_input_x_gradient_under_observed_projection():
    from strandxai.nn.dilated import build_dilated_model

    torch.manual_seed(0)
    model = build_dilated_model().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    idx = torch.randint(0, 4, (5, 150))
    x = torch.nn.functional.one_hot(idx, 4).permute(0, 2, 1).float()
    sal = attr.project_to_nucleotide(attr.saliency(model, x), x.numpy(), projection="observed")
    ixg = attr.project_to_nucleotide(attr.input_x_gradient(model, x), x.numpy(), projection="observed")
    assert np.allclose(sal, ixg, atol=1e-7)


def test_rowwise_pearson():
    a = np.array([[1, 2, 3, 4.0], [1, 0, 1, 0.0]])
    b = np.array([[2, 4, 6, 8.0], [0, 1, 0, 1.0]])
    assert rowwise_pearson(a, b) == pytest.approx([1.0, -1.0])


def test_load_model_accepts_fixed_epoch_tags(tmp_path):
    from strandxai.nn.dilated import DilatedCNNConfig, build_dilated_model
    from strandxai.xai.models import CheckpointEntry, load_model

    for tag, dil in (("B_undilated", (1, 1, 1, 1)), ("C_dilated", (1, 2, 4, 8))):
        cfg = DilatedCNNConfig(dilations=dil)
        model = build_dilated_model(cfg)
        path = tmp_path / f"{tag}.pt"
        torch.save({"state_dict": model.state_dict(), "cnn_config": cfg.to_dict(), "architecture": tag}, path)
        entry = CheckpointEntry(150, "standard", 0, path, "", 60, 0)
        loaded = load_model(entry, torch.device("cpu"), verify=False)
        assert tuple(loaded.config.dilations) == dil
        assert loaded.receptive_field == cfg.receptive_field


def test_config_pre_specification_is_complete():
    from strandxai.nn.experiment import REPO_ROOT

    cfg = json.loads((REPO_ROOT / "configs" / "step06a_matched_xai.json").read_text())
    xai = json.loads((REPO_ROOT / cfg["xai_config"]).read_text())
    names = {m["name"] for m in xai["methods"]}
    assert set(cfg["distinct_methods"]) <= names
    assert cfg["duplicate_methods"]["saliency_signed"] in cfg["distinct_methods"]
    assert "saliency_signed" not in cfg["distinct_methods"]
    assert xai["positive_subset"]["size"] == 60
