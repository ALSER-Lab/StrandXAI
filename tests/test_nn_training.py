"""End-to-end training sanity checks.

These run on CPU over a small subset in a few seconds, so they stay inside the
login node's limits while still exercising the real training path.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from strandxai.nn.cnn import CNNConfig  # noqa: E402
from strandxai.nn.dataset import build_dataloaders  # noqa: E402
from strandxai.nn.experiment import MODEL_A, MODEL_B, summarize_runs  # noqa: E402
from strandxai.nn.metrics import classification_metrics  # noqa: E402
from strandxai.nn.train import TrainConfig, predict, train_model  # noqa: E402

SMALL_CNN = CNNConfig(conv_channels=(16, 16), kernel_sizes=(9, 5), fc_hidden=16)


@pytest.fixture(scope="module")
def tiny_loaders(step2_records):
    """A reduced 150 bp split: enough to learn the motif, fast enough for CI."""
    keep = {"train": 400, "val": 120, "test": 120}
    counts = {k: 0 for k in keep}
    subset = []
    for record in step2_records:
        if record.length != 150:
            continue
        if counts[record.split] >= keep[record.split]:
            continue
        counts[record.split] += 1
        subset.append(record)
    return subset


def test_training_loss_decreases(tiny_loaders):
    loaders = build_dataloaders(
        tiny_loaders, 150, batch_size=32, rc_augment=False, seed=0
    )
    config = TrainConfig(epochs=8, batch_size=32, patience=8, seed=0)
    outcome = train_model(
        loaders, SMALL_CNN, config, torch.device("cpu"), verbose=False
    )
    history = outcome["history"]
    assert len(history) >= 3
    first = np.mean([h["train_loss"] for h in history[:2]])
    last = np.mean([h["train_loss"] for h in history[-2:]])
    assert last < first, f"training loss did not decrease: {first:.4f} -> {last:.4f}"


def test_model_learns_better_than_chance(tiny_loaders):
    loaders = build_dataloaders(
        tiny_loaders, 150, batch_size=32, rc_augment=False, seed=0
    )
    config = TrainConfig(epochs=15, batch_size=32, patience=15, seed=0)
    outcome = train_model(
        loaders, SMALL_CNN, config, torch.device("cpu"), verbose=False
    )
    dataset = loaders["val"].dataset
    probabilities = predict(outcome["model"], dataset.data.forward, torch.device("cpu"))
    metrics = classification_metrics(dataset.labels, probabilities)
    assert metrics["roc_auc"] > 0.6, f"val ROC-AUC {metrics['roc_auc']:.3f} is chance-level"


def test_best_checkpoint_is_selected_on_validation_only(tiny_loaders):
    loaders = build_dataloaders(
        tiny_loaders, 150, batch_size=32, rc_augment=False, seed=0
    )
    config = TrainConfig(epochs=10, batch_size=32, patience=10, seed=0, monitor="roc_auc")
    outcome = train_model(
        loaders, SMALL_CNN, config, torch.device("cpu"), verbose=False
    )
    best = max(h["val_roc_auc"] for h in outcome["history"])
    assert outcome["best_val_roc_auc"] == pytest.approx(best)
    assert 1 <= outcome["best_epoch"] <= outcome["epochs_run"]


def test_early_stopping_respects_patience(tiny_loaders):
    loaders = build_dataloaders(
        tiny_loaders, 150, batch_size=32, rc_augment=False, seed=0
    )
    config = TrainConfig(epochs=50, batch_size=32, patience=2, seed=0)
    outcome = train_model(
        loaders, SMALL_CNN, config, torch.device("cpu"), verbose=False
    )
    assert outcome["epochs_run"] < 50
    assert outcome["epochs_run"] - outcome["best_epoch"] <= 2


def test_training_is_reproducible_for_a_fixed_seed(tiny_loaders):
    outcomes = []
    for _ in range(2):
        loaders = build_dataloaders(
            tiny_loaders, 150, batch_size=32, rc_augment=False, seed=0
        )
        config = TrainConfig(epochs=4, batch_size=32, patience=4, seed=0)
        outcomes.append(
            train_model(loaders, SMALL_CNN, config, torch.device("cpu"), verbose=False)
        )
    losses = [[h["train_loss"] for h in o["history"]] for o in outcomes]
    np.testing.assert_allclose(losses[0], losses[1], rtol=0, atol=1e-6)


def test_rc_augmented_training_runs_and_keeps_labels(tiny_loaders):
    loaders = build_dataloaders(
        tiny_loaders, 150, batch_size=32, rc_augment=True, seed=0
    )
    assert loaders["train"].dataset.rc_augment is True
    config = TrainConfig(epochs=5, batch_size=32, patience=5, seed=0, rc_augment=True)
    outcome = train_model(
        loaders, SMALL_CNN, config, torch.device("cpu"), verbose=False
    )
    assert len(outcome["history"]) == 5
    assert all(np.isfinite(h["train_loss"]) for h in outcome["history"])


def test_summarize_runs_aggregates_across_seeds():
    from strandxai.nn.experiment import RunResult

    def fake(seed, accuracy):
        metrics = classification_metrics([0, 1], [0.1, 0.9])
        metrics["accuracy"] = accuracy
        rc = {
            k: 0.5
            for k in (
                "agreement_rate",
                "flip_fraction",
                "mean_abs_prob_diff",
                "median_abs_prob_diff",
                "max_abs_prob_diff",
                "prob_correlation",
                "accuracy_forward",
                "accuracy_reverse",
                "accuracy_drop",
            )
        }
        return RunResult(
            length=150,
            model=MODEL_A,
            seed=seed,
            metrics_forward=metrics,
            metrics_reverse=metrics,
            rc_consistency=rc,
            history=[],
            best_epoch=1,
            epochs_run=1,
            train_seconds=0.1,
            n_parameters=10,
            checkpoint=None,
            checkpoint_sha256=None,
        )

    summary = summarize_runs([fake(0, 0.8), fake(1, 1.0)])
    cell = summary[f"L150/{MODEL_A}"]
    assert cell["n_seeds"] == 2
    assert cell["forward"]["accuracy"]["mean"] == pytest.approx(0.9)
    assert cell["forward"]["accuracy"]["std"] == pytest.approx(0.1)
