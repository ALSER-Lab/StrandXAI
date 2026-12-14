"""Fixed-epoch trainer for Step 6A-FixedEpoch.

A deliberate *copy* of :func:`strandxai.nn.train.train_model`, not a change to
it: Step 6A and every later step keep their behaviour byte for byte. The loop
below is the same sequence of RNG-consuming operations in the same order —
``set_seed``, model construction, AdamW over trainable parameters, per-epoch RC
reseeding, one pass over the train loader, one pass over the validation loader —
so for a given seed it walks the *same* optimisation trajectory as Step 6A. The
only differences are:

* no early stopping: every run takes exactly ``epochs`` epochs;
* no best-checkpoint restoration: snapshots are the actual weights at the end
  of the named epochs, taken before anything is restored (nothing ever is);
* extra *read-only* measurements per epoch (validation subtype accuracy,
  eval-mode training-set metrics) that consume no random numbers, so they
  cannot perturb the trajectory;
* bookkeeping: optimizer-update counter and fingerprints of every epoch's
  minibatch order and augmented inputs, so B/C matching is checked, not assumed.

``tests/test_step06a_fixed_epoch.py`` checks the equivalence claim directly
against ``train_model`` on CPU.
"""

from __future__ import annotations

import hashlib
import time
from typing import Any, Callable, Iterable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from strandxai.nn.metrics import classification_metrics
from strandxai.nn.train import TrainConfig, set_seed

__all__ = ["state_fingerprint", "evaluate_with_probabilities", "train_fixed_epochs"]


def state_fingerprint(state: dict[str, torch.Tensor]) -> str:
    """SHA-256 over every parameter and buffer, in key order."""
    digest = hashlib.sha256()
    for key in sorted(state):
        digest.update(key.encode())
        digest.update(state[key].detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@torch.no_grad()
def evaluate_with_probabilities(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
    threshold: float,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """``strandxai.nn.train.evaluate_loader`` plus the probabilities it discards.

    Same loss reduction (per-batch mean x batch size, summed, / n) and the same
    ``classification_metrics`` call, so ``val_loss``/``val_roc_auc`` are
    computed exactly as Step 6A computed them. Iterates the loader exactly once,
    as the original does (a DataLoader without a generator draws one number from
    the global CPU RNG per iterator; keeping the count equal keeps CPU runs
    identical too).
    """
    model.eval()
    losses, probabilities, labels, indices = [], [], [], []
    for x, y, idx in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        losses.append(criterion(logits, y).item() * len(y))
        probabilities.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(y.cpu().numpy())
        indices.append(np.asarray(idx))
    n = sum(len(batch) for batch in labels)
    y_true = np.concatenate(labels)
    prob = np.concatenate(probabilities)
    metrics = classification_metrics(y_true, prob, threshold)
    metrics["loss"] = float(sum(losses) / n)
    return metrics, prob, np.concatenate(indices)


def _snapshot(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def train_fixed_epochs(
    loaders: dict[str, DataLoader],
    model_factory: Callable[[], nn.Module],
    train_config: TrainConfig,
    device: torch.device,
    *,
    snapshot_epochs: Iterable[int],
    epoch_metrics: Callable[[nn.Module, dict[str, Any], np.ndarray, np.ndarray], dict[str, float]] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train for exactly ``train_config.epochs`` epochs; never stop, never restore.

    ``epoch_metrics(model, val_metrics, val_prob, val_index)`` is called after
    each epoch's validation pass for extra read-only measurements. It must not
    consume random numbers or iterate the train loader (doing either would
    change the trajectory); the runner's implementation only slices
    pre-encoded tensors in eval mode.

    Returns the per-epoch history, CPU snapshots for ``snapshot_epochs``, the
    final model (epoch-``epochs`` weights), the optimizer-update count and the
    per-epoch minibatch fingerprints.
    """
    snapshot_epochs = sorted({int(e) for e in snapshot_epochs})
    if snapshot_epochs and (snapshot_epochs[0] < 1 or snapshot_epochs[-1] > train_config.epochs):
        raise ValueError(f"snapshot epochs {snapshot_epochs} outside 1..{train_config.epochs}")

    # --- identical to train_model from here ... ---
    set_seed(train_config.seed)
    model = model_factory().to(device)
    initial_fingerprint = state_fingerprint(model.state_dict())
    criterion = nn.BCEWithLogitsLoss()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
    )
    # --- ... to here ---

    history: list[dict[str, Any]] = []
    snapshots: dict[int, dict[str, torch.Tensor]] = {}
    batch_order_digests: list[str] = []
    batch_input_digests: list[str] = []
    n_updates = 0
    updates_per_epoch: list[int] = []
    started = time.time()

    for epoch in range(1, train_config.epochs + 1):
        epoch_started = time.time()
        dataset = loaders["train"].dataset
        if getattr(dataset, "rc_augment", False):
            dataset.reseed(train_config.seed * 1000 + epoch)

        model.train()
        running, seen, epoch_updates = 0.0, 0, 0
        order_hash = hashlib.blake2b(digest_size=16)
        input_hash = hashlib.blake2b(digest_size=16)
        for x, y, idx in loaders["train"]:
            # Fingerprint what the optimizer is fed (CPU tensors, before the
            # device copy). Reading them consumes no random numbers.
            order_hash.update(np.asarray(idx, dtype=np.int64).tobytes())
            input_hash.update(x.numpy().tobytes())
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            epoch_updates += 1
            running += loss.item() * len(y)
            seen += len(y)
        n_updates += epoch_updates
        updates_per_epoch.append(epoch_updates)
        batch_order_digests.append(order_hash.hexdigest())
        batch_input_digests.append(input_hash.hexdigest())

        train_loss = running / seen
        val, val_prob, val_index = evaluate_with_probabilities(
            model, loaders["val"], device, criterion, train_config.threshold
        )
        row: dict[str, Any] = {
            "epoch": epoch,
            "optimizer_updates": n_updates,
            "train_loss": float(train_loss),
            "val_loss": float(val["loss"]),
            "val_accuracy": float(val["accuracy"]),
            "val_macro_f1": float(val["macro_f1"]),
            "val_roc_auc": float(val["roc_auc"]),
        }
        if epoch_metrics is not None:
            row.update(epoch_metrics(model, val, val_prob, val_index))
        row["epoch_seconds"] = round(time.time() - epoch_started, 3)
        history.append(row)

        if epoch in snapshot_epochs:
            snapshots[epoch] = _snapshot(model)

        if verbose and (epoch == 1 or epoch % 5 == 0):
            extra = row.get("val_acc_bad_spacing")
            print(
                f"  epoch {epoch:3d}  updates {n_updates:5d}  train_loss {train_loss:.4f}  "
                f"val_loss {val['loss']:.4f}  val_auc {val['roc_auc']:.4f}"
                + (f"  val_bad_spacing {extra:.3f}" if extra is not None else ""),
                flush=True,
            )

    return {
        "model": model,
        "history": history,
        "snapshots": snapshots,
        "initial_fingerprint": initial_fingerprint,
        "n_updates": n_updates,
        "updates_per_epoch": updates_per_epoch,
        "batch_order_digests": batch_order_digests,
        "batch_input_digests": batch_input_digests,
        "epochs_run": len(history),
        "train_seconds": round(time.time() - started, 2),
        "n_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
