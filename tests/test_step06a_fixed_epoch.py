"""Step 6A-FixedEpoch: the fixed-epoch trainer is Step 6A's trainer minus stopping.

CPU only, tiny models and a reduced split, so these run on the login node in
seconds. The central claim tested: for the same seed, ``train_fixed_epochs``
walks *bitwise* the same trajectory as ``strandxai.nn.train.train_model``, so
the fixed-epoch runs are continuations of the original Step 6A runs, and the
read-only per-epoch measurements do not perturb training.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from strandxai.nn.dataset import build_dataloaders  # noqa: E402
from strandxai.nn.dilated import DilatedCNNConfig, build_dilated_model, build_undilated_control  # noqa: E402
from strandxai.nn.train import TrainConfig, train_model  # noqa: E402
from strandxai.step06a_fixed_epoch.audit import parse_log  # noqa: E402
from strandxai.step06a_fixed_epoch.runner import full_metrics, predict_logits  # noqa: E402
from strandxai.step06a_fixed_epoch.trainer import state_fingerprint, train_fixed_epochs  # noqa: E402

TINY_C = DilatedCNNConfig(conv_channels=(8, 8), kernel_sizes=(5, 3), dilations=(1, 4), fc_hidden=8)
TINY_B = DilatedCNNConfig(conv_channels=(8, 8), kernel_sizes=(5, 3), dilations=(1, 1), fc_hidden=8)
CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def tiny(step2_records):
    keep = {"train": 160, "val": 60, "test": 60}
    counts = {k: 0 for k in keep}
    subset = []
    for r in step2_records:
        if r.length != 150 or counts[r.split] >= keep[r.split]:
            continue
        counts[r.split] += 1
        subset.append(r)
    return subset


def _loaders(records, rc, seed=0):
    return build_dataloaders(records, 150, batch_size=32, rc_augment=rc, seed=seed)


@pytest.mark.parametrize("rc", [False, True])
def test_trajectory_is_bitwise_identical_to_train_model(tiny, rc):
    epochs = 6
    cfg = TrainConfig(epochs=epochs, batch_size=32, patience=epochs + 1, seed=3, rc_augment=rc)
    ref = train_model(_loaders(tiny, rc, 3), None, cfg, CPU, verbose=False,
                      model_factory=lambda _: build_dilated_model(TINY_C))

    train_x = _loaders(tiny, False, 3)["train"].dataset.data.forward

    def extra(model, *_):  # read-only work of the same kind the runner does
        return {"probe": float(predict_logits(model, train_x, CPU).mean())}

    new = train_fixed_epochs(_loaders(tiny, rc, 3), lambda: build_dilated_model(TINY_C), cfg, CPU,
                             snapshot_epochs=range(1, epochs + 1), epoch_metrics=extra, verbose=False)
    for a, b in zip(ref["history"], new["history"]):
        for key in ("train_loss", "val_loss", "val_roc_auc", "val_accuracy"):
            assert a[key] == b[key], (key, a["epoch"])
    # train_model restored its best epoch; our snapshot of that epoch is the same tensor set.
    assert state_fingerprint(ref["state_dict"]) == state_fingerprint(new["snapshots"][ref["best_epoch"]])


def test_no_early_stopping_and_update_count(tiny):
    cfg = TrainConfig(epochs=5, batch_size=32, patience=1, seed=0)  # patience is ignored
    out = train_fixed_epochs(_loaders(tiny, False), lambda: build_dilated_model(TINY_C), cfg, CPU,
                             snapshot_epochs=[5], verbose=False)
    assert out["epochs_run"] == 5
    assert out["n_updates"] == 5 * int(np.ceil(160 / 32))
    assert [h["optimizer_updates"] for h in out["history"]] == [5 * (i + 1) for i in range(5)]


def test_last_snapshot_is_the_live_final_weights(tiny):
    cfg = TrainConfig(epochs=4, batch_size=32, seed=1)
    out = train_fixed_epochs(_loaders(tiny, False), lambda: build_dilated_model(TINY_C), cfg, CPU,
                             snapshot_epochs=[2, 4], verbose=False)
    assert state_fingerprint(out["snapshots"][4]) == state_fingerprint(out["model"].state_dict())
    assert state_fingerprint(out["snapshots"][2]) != state_fingerprint(out["snapshots"][4])


@pytest.mark.parametrize("rc", [False, True])
def test_b_and_c_share_init_batches_and_augmentation(tiny, rc):
    cfg = TrainConfig(epochs=3, batch_size=32, seed=2, rc_augment=rc)
    b = train_fixed_epochs(_loaders(tiny, rc, 2), lambda: build_undilated_control(TINY_C), cfg, CPU,
                           snapshot_epochs=[3], verbose=False)
    c = train_fixed_epochs(_loaders(tiny, rc, 2), lambda: build_dilated_model(TINY_C), cfg, CPU,
                           snapshot_epochs=[3], verbose=False)
    assert b["initial_fingerprint"] == c["initial_fingerprint"]
    assert b["batch_order_digests"] == c["batch_order_digests"]
    assert b["batch_input_digests"] == c["batch_input_digests"]
    assert b["n_updates"] == c["n_updates"]
    # ...and they are genuinely different networks after training.
    assert state_fingerprint(b["snapshots"][3]) != state_fingerprint(c["snapshots"][3])


def test_rc_augmentation_changes_inputs_but_not_order(tiny):
    cfg_s = TrainConfig(epochs=2, batch_size=32, seed=0)
    cfg_r = TrainConfig(epochs=2, batch_size=32, seed=0, rc_augment=True)
    s = train_fixed_epochs(_loaders(tiny, False), lambda: build_dilated_model(TINY_C), cfg_s, CPU,
                           snapshot_epochs=[], verbose=False)
    r = train_fixed_epochs(_loaders(tiny, True), lambda: build_dilated_model(TINY_C), cfg_r, CPU,
                           snapshot_epochs=[], verbose=False)
    assert s["batch_order_digests"] == r["batch_order_digests"]
    assert s["batch_input_digests"] != r["batch_input_digests"]


def test_full_metrics_definitions():
    y = np.array([1, 1, 0, 0, 0, 0])
    p = np.array([0.9, 0.4, 0.1, 0.6, 0.2, 0.7])
    kinds = np.array(["positive", "positive", "a_only", "bad_spacing", "b_only", "bad_spacing"])
    m = full_metrics(y, p, kinds, 0.5)
    assert m["accuracy"] == pytest.approx(3 / 6)
    assert m["positive_accuracy"] == pytest.approx(0.5)
    assert m["negative_accuracy"] == pytest.approx(0.5)
    assert m["balanced_accuracy"] == pytest.approx(0.5)
    assert m["acc_bad_spacing"] == pytest.approx(0.0) and m["n_bad_spacing"] == 2
    assert m["acc_a_only"] == 1.0 and m["acc_b_only"] == 1.0


def test_parse_log_reads_stops_and_caps(tmp_path):
    log = tmp_path / "job.out"
    log.write_text(
        "[step06a] training B_undilated (RF=25 bp) ...\n"
        "[step02] 150bp  Model A (standard)  seed 0\n"
        "  epoch   1  train_loss 0.7370  val_loss 0.6897  val_auc 0.6012\n"
        "  epoch   5  train_loss 0.6000  val_loss 0.6000  val_auc 0.8000\n"
        "  early stop at epoch 18 (best epoch 8, val roc_auc 0.8438)\n"
        "[step06a] training C_dilated (RF=71 bp) ...\n"
        "[step02] 300bp  Model B (RC-augmented)  seed 1\n"
        "  epoch  60  train_loss 0.0316  val_loss 0.1085  val_auc 0.9973\n"
    )
    runs = parse_log(log)
    b = runs[("B_undilated", 150, "standard", 0)]
    assert b["early_stop_line"] == {"epochs_run": 18, "best_epoch": 8, "best_val_roc_auc": 0.8438}
    c = runs[("C_dilated", 300, "rc_augmented", 1)]
    assert c["early_stop_line"] is None and c["logged_epochs"][-1]["epoch"] == 60


def test_vectorised_bootstrap_metrics_match_reference():
    from sklearn.metrics import average_precision_score, roc_auc_score

    from strandxai.step06a_fixed_epoch.analysis import batch_metric

    rng = np.random.default_rng(0)
    y = np.r_[np.ones(30), np.zeros(45)].astype(int)
    kinds = np.array(["positive"] * 30 + ["a_only"] * 15 + ["b_only"] * 15 + ["bad_spacing"] * 15)
    P = np.round(rng.random((5, 75)), 2)  # rounding forces ties
    for row in range(5):
        p = P[row]
        assert batch_metric("roc_auc", y, P, kinds)[row] == pytest.approx(roc_auc_score(y, p))
        assert batch_metric("auprc", y, P, kinds)[row] == pytest.approx(average_precision_score(y, p))
        ref = full_metrics(y, p, kinds, 0.5)
        for name in ("accuracy", "acc_bad_spacing", "acc_a_only", "positive_accuracy", "balanced_accuracy"):
            assert batch_metric(name, y, P, kinds)[row] == pytest.approx(ref[name])


def test_sign_flip_p_is_exact():
    from strandxai.step06a_fixed_epoch.analysis import sign_flip_p

    assert sign_flip_p(np.array([0.3, 0.2, 0.4])) == pytest.approx(2 / 8)
    assert sign_flip_p(np.full(12, 0.5)) == pytest.approx(2 / 4096)
    assert sign_flip_p(np.array([0.1, -0.1])) == pytest.approx(1.0)
