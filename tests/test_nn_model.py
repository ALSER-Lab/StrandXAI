"""Architecture, metric and checkpoint tests."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from strandxai.nn.cnn import CNNConfig, DNACNN  # noqa: E402
from strandxai.nn.metrics import (  # noqa: E402
    aggregate,
    classification_metrics,
    confusion_matrix,
    rc_consistency_metrics,
    roc_auc,
)
from strandxai.nn.train import predict, resolve_device  # noqa: E402


def test_forward_pass_output_shape():
    model = DNACNN(CNNConfig(conv_channels=(8, 16), kernel_sizes=(5, 3)))
    logits = model(torch.zeros(7, 4, 150))
    assert logits.shape == (7,)  # one logit per sequence, for BCEWithLogitsLoss


def test_model_accepts_both_benchmark_lengths():
    model = DNACNN(CNNConfig(conv_channels=(8,), kernel_sizes=(5,)))
    for length in (150, 300):
        assert model(torch.zeros(3, 4, length)).shape == (3,)


def test_forward_rejects_wrong_input_rank_or_channels():
    model = DNACNN(CNNConfig(conv_channels=(8,), kernel_sizes=(5,)))
    with pytest.raises(ValueError, match="expected"):
        model(torch.zeros(4, 150))
    with pytest.raises(ValueError, match="expected"):
        model(torch.zeros(2, 5, 150))


def test_config_validation_and_round_trip():
    with pytest.raises(ValueError, match="kernel sizes"):
        CNNConfig(conv_channels=(8, 16), kernel_sizes=(5,))
    with pytest.raises(ValueError, match="dropout"):
        CNNConfig(dropout=1.5)
    config = CNNConfig(conv_channels=(8, 16), kernel_sizes=(5, 3))
    assert CNNConfig.from_dict(config.to_dict()) == config


def test_model_stays_small():
    model = DNACNN()
    assert model.n_parameters() < 200_000


def test_checkpoint_round_trip_reproduces_predictions(tmp_path):
    torch.manual_seed(0)
    model = DNACNN(CNNConfig(conv_channels=(8, 16), kernel_sizes=(5, 3)))
    inputs = torch.rand(16, 4, 150).round()
    device = torch.device("cpu")
    before = predict(model, inputs, device)

    path = tmp_path / "ckpt.pt"
    torch.save({"state_dict": model.state_dict(), "cnn_config": model.config.to_dict()}, path)
    payload = torch.load(path, weights_only=False)
    restored = DNACNN(CNNConfig.from_dict(payload["cnn_config"]))
    restored.load_state_dict(payload["state_dict"])
    after = predict(restored, inputs, device)

    np.testing.assert_allclose(before, after, rtol=0, atol=1e-6)


def test_inference_is_reproducible_in_eval_mode():
    torch.manual_seed(3)
    model = DNACNN(CNNConfig(conv_channels=(8,), kernel_sizes=(5,)))
    inputs = torch.rand(32, 4, 150).round()
    first = predict(model, inputs, torch.device("cpu"))
    second = predict(model, inputs, torch.device("cpu"))
    np.testing.assert_allclose(first, second, rtol=0, atol=1e-7)


def test_confusion_matrix_counts():
    cm = confusion_matrix([1, 1, 0, 0], [1, 0, 0, 1])
    assert cm == {"tp": 1, "fn": 1, "tn": 1, "fp": 1}


def test_roc_auc_known_values():
    assert roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == pytest.approx(0.0)
    # All-tied scores give chance level, not 0 or 1.
    assert roc_auc([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)
    assert np.isnan(roc_auc([1, 1], [0.3, 0.7]))


def test_classification_metrics_on_a_perfect_classifier():
    metrics = classification_metrics([0, 0, 1, 1], [0.01, 0.02, 0.98, 0.99])
    assert metrics["accuracy"] == 1.0
    assert metrics["precision"] == metrics["recall"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["roc_auc"] == pytest.approx(1.0)


def test_macro_f1_penalises_a_single_class_predictor():
    # Always predicting positive: perfect recall, useless macro-F1.
    metrics = classification_metrics([0, 0, 1, 1], [0.9, 0.9, 0.9, 0.9])
    assert metrics["recall"] == 1.0
    assert metrics["accuracy"] == 0.5
    assert metrics["macro_f1"] < 0.4


def test_rc_consistency_on_identical_and_opposite_predictions():
    y = [0, 0, 1, 1]
    same = rc_consistency_metrics(y, [0.1, 0.2, 0.8, 0.9], [0.1, 0.2, 0.8, 0.9])
    assert same["agreement_rate"] == 1.0
    assert same["flip_fraction"] == 0.0
    assert same["mean_abs_prob_diff"] == 0.0
    assert same["accuracy_drop"] == 0.0

    flipped = rc_consistency_metrics(y, [0.1, 0.2, 0.8, 0.9], [0.9, 0.8, 0.2, 0.1])
    assert flipped["agreement_rate"] == 0.0
    assert flipped["flip_fraction"] == 1.0
    assert flipped["accuracy_forward"] == 1.0
    assert flipped["accuracy_reverse"] == 0.0


def test_rc_consistency_rejects_misaligned_inputs():
    with pytest.raises(ValueError, match="align"):
        rc_consistency_metrics([0, 1], [0.1], [0.2, 0.3])


def test_aggregate_mean_and_std():
    assert aggregate([1.0, 1.0, 1.0]) == {"mean": 1.0, "std": 0.0, "n": 3}
    assert aggregate([float("nan"), 2.0])["n"] == 1
    assert np.isnan(aggregate([])["mean"])


def test_resolve_device_honours_an_explicit_request():
    assert resolve_device("cpu").type == "cpu"
