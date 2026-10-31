"""Training loop with early stopping on validation performance."""

from __future__ import annotations

import random
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from strandxai.nn.cnn import CNNConfig, DNACNN
from strandxai.nn.metrics import classification_metrics


@dataclass(frozen=True)
class TrainConfig:
    """Optimisation hyperparameters."""

    epochs: int = 60
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-2
    patience: int = 10
    seed: int = 0
    rc_augment: bool = False
    monitor: str = "roc_auc"
    threshold: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TrainConfig":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in payload.items() if k in known})


def set_seed(seed: int) -> None:
    """Seed every RNG that touches training, and ask for deterministic kernels.

    ``warn_only=True`` because some ROCm kernels have no deterministic
    implementation; the run then stays as reproducible as the backend allows and
    says so rather than crashing.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def resolve_device(requested: str = "auto") -> torch.device:
    """Pick a device, defaulting to GPU when one is actually usable."""
    if requested != "auto":
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def predict(
    model: nn.Module, inputs: torch.Tensor, device: torch.device, batch_size: int = 256
) -> np.ndarray:
    """Sigmoid probabilities for a tensor of one-hot sequences."""
    model.eval()
    outputs = []
    for start in range(0, len(inputs), batch_size):
        batch = inputs[start : start + batch_size].to(device)
        outputs.append(torch.sigmoid(model(batch)).detach().cpu())
    return torch.cat(outputs).numpy() if outputs else np.empty(0)


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
    threshold: float,
) -> dict[str, Any]:
    model.eval()
    losses, probabilities, labels = [], [], []
    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        losses.append(criterion(logits, y).item() * len(y))
        probabilities.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(y.cpu().numpy())
    n = sum(len(batch) for batch in labels)
    metrics = classification_metrics(
        np.concatenate(labels), np.concatenate(probabilities), threshold
    )
    metrics["loss"] = float(sum(losses) / n)
    return metrics


def train_model(
    loaders: dict[str, DataLoader],
    cnn_config: CNNConfig,
    train_config: TrainConfig,
    device: torch.device,
    *,
    verbose: bool = True,
    model_factory=None,
    state_filter=None,
) -> dict[str, Any]:
    """Train one model and return its best weights plus the training history.

    The checkpoint is selected on validation performance only; the test split is
    never read here.
    """
    set_seed(train_config.seed)
    model = (model_factory(cnn_config) if model_factory else DNACNN(cnn_config)).to(device)
    criterion = nn.BCEWithLogitsLoss()
    # Only trainable tensors go to the optimizer. For a frozen pretrained
    # encoder this is the difference between training a head and silently
    # carrying 54M dead parameters through every step.
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
    )

    history: list[dict[str, float]] = []
    best_score = -float("inf")
    # A frozen encoder never changes, so checkpointing it once per seed would
    # write gigabytes of identical weights. state_filter lets the caller keep
    # only what actually trains; the default keeps everything.
    def _snapshot() -> dict[str, torch.Tensor]:
        full = model.state_dict()
        keys = state_filter(model) if state_filter else list(full)
        return {k: full[k].detach().cpu().clone() for k in keys}

    best_state = _snapshot()
    best_epoch = 0
    epochs_without_improvement = 0
    started = time.time()

    for epoch in range(1, train_config.epochs + 1):
        # Replay-able augmentation: the epoch number seeds the RC coin flips.
        dataset = loaders["train"].dataset
        if getattr(dataset, "rc_augment", False):
            dataset.reseed(train_config.seed * 1000 + epoch)

        model.train()
        running, seen = 0.0, 0
        for x, y, _ in loaders["train"]:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(y)
            seen += len(y)

        train_loss = running / seen
        val = evaluate_loader(
            model, loaders["val"], device, criterion, train_config.threshold
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "val_loss": float(val["loss"]),
                "val_accuracy": float(val["accuracy"]),
                "val_macro_f1": float(val["macro_f1"]),
                "val_roc_auc": float(val["roc_auc"]),
            }
        )

        score = val[train_config.monitor]
        if np.isnan(score):
            score = -float("inf")
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = _snapshot()
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if verbose and (epoch == 1 or epoch % 5 == 0):
            print(
                f"  epoch {epoch:3d}  train_loss {train_loss:.4f}  "
                f"val_loss {val['loss']:.4f}  val_auc {val['roc_auc']:.4f}",
                flush=True,
            )

        if epochs_without_improvement >= train_config.patience:
            if verbose:
                print(
                    f"  early stop at epoch {epoch} "
                    f"(best epoch {best_epoch}, val {train_config.monitor} "
                    f"{best_score:.4f})",
                    flush=True,
                )
            break

    # A filtered snapshot is partial by design (a frozen encoder is not
    # saved), so restoring it cannot be strict.
    model.load_state_dict(best_state, strict=state_filter is None)
    return {
        "model": model,
        "state_dict": best_state,
        "history": history,
        "best_epoch": best_epoch,
        f"best_val_{train_config.monitor}": float(best_score),
        "epochs_run": len(history),
        "train_seconds": round(time.time() - started, 2),
        "n_parameters": model.n_parameters(),
    }
