"""Position-aware CNNs for the V2-B interaction rule.

Step 5 left one confound unresolved. The Step 2 CNN reaches a receptive field
of only 21 bp, while V2-B's rule spans two 8 bp motifs separated by 10–30 bp —
up to 46 bp of evidence. A unit that never sees both motifs at once cannot
represent "A and B at a valid distance", so V2-B's difficulty may have been an
architectural limit rather than a property of the task.

Two architectures settle it, differing in exactly one thing:

``DilatedDNACNN``
    Four convolutions with dilations 1, 2, 4, 8 and kernels 11, 7, 5, 5,
    giving a receptive field of 71 bp — enough to span the whole rule.

``UndilatedControlCNN``
    The same four layers, same kernels, same channel widths and therefore the
    **same parameter count**, but dilation 1 throughout: receptive field 25 bp.

Holding parameters fixed and varying only dilation is what isolates
receptive-field size from capacity. If the dilated model wins and the
undilated control does not, the gain is about *reach*, not about being bigger.

Neither network knows anything about the benchmark. No motif string, spacing
window or label rule is encoded anywhere; they are generic sequence models
whose only task-specific property is how far they can see.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import torch
from torch import nn

__all__ = [
    "DilatedCNNConfig",
    "DilatedDNACNN",
    "build_dilated_model",
    "build_undilated_control",
    "receptive_field",
]


def receptive_field(
    kernel_sizes: Sequence[int], dilations: Sequence[int], strides: Sequence[int] | None = None
) -> int:
    """Receptive field of a stacked 1-D convolution, in nucleotides.

    For stride-1 stacks this is ``1 + sum((k_i - 1) * d_i)``; the general form
    multiplies each term by the product of preceding strides. Computed rather
    than asserted, because the whole experiment turns on this number.
    """
    if len(kernel_sizes) != len(dilations):
        raise ValueError("kernel_sizes and dilations must have the same length")
    strides = list(strides or [1] * len(kernel_sizes))
    field_size = 1
    cumulative_stride = 1
    for kernel, dilation, stride in zip(kernel_sizes, dilations, strides):
        field_size += (kernel - 1) * dilation * cumulative_stride
        cumulative_stride *= stride
    return field_size


@dataclass(frozen=True)
class DilatedCNNConfig:
    """Architecture of a dilated DNA CNN. Fully determines the parameter count."""

    conv_channels: tuple[int, ...] = (64, 64, 128, 128)
    kernel_sizes: tuple[int, ...] = (11, 7, 5, 5)
    dilations: tuple[int, ...] = (1, 2, 4, 8)
    fc_hidden: int = 64
    dropout: float = 0.2
    batch_norm: bool = True
    in_channels: int = 4

    def __post_init__(self) -> None:
        lengths = {
            len(self.conv_channels), len(self.kernel_sizes), len(self.dilations)
        }
        if len(lengths) != 1:
            raise ValueError(
                "conv_channels, kernel_sizes and dilations must align: got "
                f"{len(self.conv_channels)}, {len(self.kernel_sizes)}, "
                f"{len(self.dilations)}"
            )
        if any(d < 1 for d in self.dilations):
            raise ValueError(f"dilations must be >= 1, got {self.dilations}")

    @property
    def receptive_field(self) -> int:
        return receptive_field(self.kernel_sizes, self.dilations)

    def to_dict(self) -> dict[str, Any]:
        return {
            "conv_channels": list(self.conv_channels),
            "kernel_sizes": list(self.kernel_sizes),
            "dilations": list(self.dilations),
            "fc_hidden": self.fc_hidden,
            "dropout": self.dropout,
            "batch_norm": self.batch_norm,
            "in_channels": self.in_channels,
            "receptive_field": self.receptive_field,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DilatedCNNConfig":
        known = {
            "conv_channels", "kernel_sizes", "dilations", "fc_hidden",
            "dropout", "batch_norm", "in_channels",
        }
        kwargs = {k: v for k, v in payload.items() if k in known}
        for key in ("conv_channels", "kernel_sizes", "dilations"):
            if key in kwargs:
                kwargs[key] = tuple(kwargs[key])
        return cls(**kwargs)


class DilatedDNACNN(nn.Module):
    """Dilated conv stack -> global max pool -> linear head -> one logit.

    Global max pooling is kept so the only difference from the Step 2 model is
    the feature extractor's reach. Pooling happens *after* the dilated stack,
    so position information survives long enough for a unit to combine two
    distant motifs before it is discarded.
    """

    def __init__(self, config: DilatedCNNConfig | None = None) -> None:
        super().__init__()
        self.config = config or DilatedCNNConfig()

        layers: list[nn.Module] = []
        in_channels = self.config.in_channels
        for out_channels, kernel, dilation in zip(
            self.config.conv_channels, self.config.kernel_sizes, self.config.dilations
        ):
            # 'same' padding for a dilated kernel is dilation * (k - 1) // 2,
            # which keeps positions aligned with the input so attribution maps
            # stay interpretable position by position.
            layers.append(
                nn.Conv1d(
                    in_channels, out_channels, kernel_size=kernel,
                    dilation=dilation, padding=dilation * (kernel - 1) // 2,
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

    @property
    def receptive_field(self) -> int:
        return self.config.receptive_field


def build_dilated_model(config: DilatedCNNConfig | None = None) -> DilatedDNACNN:
    return DilatedDNACNN(config)


def build_undilated_control(config: DilatedCNNConfig | None = None) -> DilatedDNACNN:
    """The same network with every dilation set to 1.

    Identical parameter count by construction — dilation changes which inputs a
    kernel reads, never how many weights it has — so a difference between the
    two is attributable to receptive field alone.
    """
    base = config or DilatedCNNConfig()
    return DilatedDNACNN(
        DilatedCNNConfig(
            conv_channels=base.conv_channels,
            kernel_sizes=base.kernel_sizes,
            dilations=tuple(1 for _ in base.dilations),
            fc_hidden=base.fc_hidden,
            dropout=base.dropout,
            batch_norm=base.batch_norm,
            in_channels=base.in_channels,
        )
    )
