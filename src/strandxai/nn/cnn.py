"""A small 1D CNN baseline for motif detection.

This is not a proposed architecture. It is a deliberately plain, small model
whose behaviour can be interrogated by XAI methods in later steps: convolutions
over one-hot DNA, global max pooling (so a motif counts wherever it occurs), and
a linear head producing a single logit.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import torch
from torch import nn


@dataclass(frozen=True)
class CNNConfig:
    """Architecture hyperparameters. Everything is configurable from JSON."""

    conv_channels: tuple[int, ...] = (64, 64, 128)
    kernel_sizes: tuple[int, ...] = (11, 7, 5)
    fc_hidden: int = 64
    dropout: float = 0.2
    batch_norm: bool = True
    in_channels: int = 4

    def __post_init__(self) -> None:
        if len(self.conv_channels) != len(self.kernel_sizes):
            raise ValueError(
                f"{len(self.conv_channels)} channel sizes but "
                f"{len(self.kernel_sizes)} kernel sizes"
            )
        if not 1 <= len(self.conv_channels) <= 4:
            raise ValueError("expected between one and four convolutional layers")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["conv_channels"] = list(self.conv_channels)
        payload["kernel_sizes"] = list(self.kernel_sizes)
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CNNConfig":
        known = {f for f in cls.__dataclass_fields__}
        kwargs = {k: v for k, v in payload.items() if k in known}
        for key in ("conv_channels", "kernel_sizes"):
            if key in kwargs:
                kwargs[key] = tuple(kwargs[key])
        return cls(**kwargs)


class DNACNN(nn.Module):
    """Conv1d stack -> global max pool -> linear head -> one logit.

    Global max pooling is the important choice: it makes the score depend on the
    strongest match anywhere in the sequence rather than on position, which
    matches how the benchmark's motif is planted at a uniformly random offset.
    """

    def __init__(self, config: CNNConfig | None = None) -> None:
        super().__init__()
        self.config = config or CNNConfig()

        layers: list[nn.Module] = []
        in_channels = self.config.in_channels
        for out_channels, kernel_size in zip(
            self.config.conv_channels, self.config.kernel_sizes
        ):
            # 'same' padding keeps positions aligned with the input, which keeps
            # later attribution maps interpretable position by position.
            layers.append(
                nn.Conv1d(
                    in_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    padding=kernel_size // 2,
                )
            )
            if self.config.batch_norm:
                layers.append(nn.BatchNorm1d(out_channels))
            layers.append(nn.ReLU())
            in_channels = out_channels
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(self.config.dropout),
            nn.Linear(in_channels, self.config.fc_hidden),
            nn.ReLU(),
            nn.Linear(self.config.fc_hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(batch, 4, length)`` one-hot DNA -> ``(batch,)`` logits."""
        if x.dim() != 3 or x.shape[1] != self.config.in_channels:
            raise ValueError(
                f"expected (batch, {self.config.in_channels}, length), "
                f"got {tuple(x.shape)}"
            )
        return self.head(self.pool(self.features(x))).squeeze(-1)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_model(config: CNNConfig | None = None) -> DNACNN:
    return DNACNN(config)
