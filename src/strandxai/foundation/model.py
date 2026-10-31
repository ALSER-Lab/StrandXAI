"""Nucleotide Transformer wrapped to look like the CNNs it is compared against.

The rest of StrandXAI — Step 4's perturbation framework, Step 6A's
counterfactuals, the faithfulness curves — operates on ``(B, 4, L)`` one-hot
tensors and calls ``model(x)``. The transformer needs tokenized strings. Rather
than fork every downstream module, :class:`NTClassifier` accepts one-hot input,
decodes it to DNA, tokenizes, and returns a logit.

That indirection buys the single most important correctness property in
Step 6B: **tokenization is regenerated on every forward pass**. A perturbation
that edits one nucleotide changes the 6-mer it falls inside, and any cached
tokenization would silently be wrong. Here it cannot be, because there is no
cache to go stale.

**What this wrapper cannot do.** The one-hot -> string -> token path is not
differentiable, so gradient attribution cannot flow back to a one-hot input.
For the transformer, gradient methods are taken with respect to **token
embeddings** and then projected to nucleotides (see
:mod:`strandxai.foundation.tokenization`). That is a coarser object than the
CNN's base-resolution gradients and is labelled as such everywhere.

**Zero-masking has no faithful analogue here.** An all-zero one-hot column is
not a nucleotide. Mapping it to ``N`` is not a mild edit for this tokenizer: a
single ``N`` collapses the whole region from 6-mers to single-base tokens, so
the perturbation would change the model's representation granularity rather
than just its content. ``zero_mask`` is therefore **not run** on the
transformer, and the report says so instead of substituting something and
calling it equivalent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

__all__ = ["BASES", "NTClassifier", "NTConfig", "decode_one_hot", "load_nt"]

BASES = np.array(list("ACGT"))
#: Sentinel for an all-zero one-hot column, which is not a nucleotide.
UNKNOWN_BASE = "N"


@dataclass(frozen=True)
class NTConfig:
    """Everything that pins the foundation model run."""

    model_id: str = "InstaDeepAI/nucleotide-transformer-v2-50m-multi-species"
    revision: str = "81b29e5786726d891dbf929404ef20adca5b36f1"
    mode: str = "frozen"  # "frozen" | "finetune"
    dropout: float = 0.1
    max_batch_tokens: int = 64

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id, "revision": self.revision,
            "mode": self.mode, "dropout": self.dropout,
        }


def decode_one_hot(one_hot: np.ndarray | torch.Tensor) -> list[str]:
    """``(B, 4, L)`` -> DNA strings. All-zero columns become ``N``.

    The ``N`` is a signal that something upstream produced a non-nucleotide,
    not a supported perturbation; see the module docstring.
    """
    if torch.is_tensor(one_hot):
        one_hot = one_hot.detach().cpu().numpy()
    one_hot = np.asarray(one_hot)
    present = one_hot.sum(axis=1) > 0
    indices = one_hot.argmax(axis=1)
    return [
        "".join(np.where(present[b], BASES[indices[b]], UNKNOWN_BASE))
        for b in range(one_hot.shape[0])
    ]


class NTClassifier(nn.Module):
    """Pretrained encoder + classification head, exposed as ``one_hot -> logit``.

    The checkpoint publishes ``AutoModelForSequenceClassification`` in its
    ``auto_map`` (but not ``AutoModel``), so the model's own head is used
    rather than a hand-rolled one.

    ``mode="frozen"`` freezes the encoder and trains only the head, isolating
    what the *pretrained representation* already contains.
    ``mode="finetune"`` trains the whole stack.
    """

    def __init__(self, config: NTConfig, net, tokenizer):
        super().__init__()
        self.config = config
        self.net = net
        self.tokenizer = tokenizer
        # The encoder submodule is what "frozen" freezes; the head stays
        # trainable in both modes.
        self.encoder = getattr(net, "esm", None) or next(net.children())
        if config.mode == "frozen":
            for parameter in self.encoder.parameters():
                parameter.requires_grad_(False)

    # -- encoding -------------------------------------------------------
    def tokenize(self, sequences: list[str]) -> dict[str, torch.Tensor]:
        device = next(self.net.parameters()).device
        encoded = self.tokenizer(
            sequences, return_tensors="pt", padding=True, add_special_tokens=True
        )
        return {k: v.to(device) for k, v in encoded.items()}

    def _logits(self, output) -> torch.Tensor:
        logits = output.logits
        return logits.squeeze(-1) if logits.shape[-1] == 1 else logits[:, -1]

    # -- the interface every other StrandXAI module expects --------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, 4, L)`` one-hot -> ``(B,)`` logits, retokenizing every call."""
        if x.dim() != 3 or x.shape[1] != 4:
            raise ValueError(f"expected (batch, 4, length), got {tuple(x.shape)}")
        encoded = self.tokenize(decode_one_hot(x))
        return self._logits(self.net(**encoded))

    def score_sequences(self, sequences: list[str]) -> torch.Tensor:
        """Logits straight from DNA strings, without a one-hot round trip."""
        return self._logits(self.net(**self.tokenize(sequences)))

    def forward_from_embeddings(
        self, embeds: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """Logits from token embeddings — the differentiable path.

        Gradient attribution cannot pass through the non-differentiable
        one-hot -> string -> token step, so it enters here instead.
        """
        return self._logits(
            self.net(inputs_embeds=embeds, attention_mask=attention_mask)
        )

    def embed(self, sequences: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.tokenize(sequences)
        embeds = self.net.get_input_embeddings()(encoded["input_ids"])
        return embeds, encoded["attention_mask"]

    def trainable_state_keys(self) -> list[str]:
        """Checkpoint only what trains — a frozen encoder never changes."""
        trainable = {
            name for name, parameter in self.named_parameters() if parameter.requires_grad
        }
        return sorted(trainable)

    def n_parameters(self, trainable_only: bool = False) -> int:
        return sum(
            p.numel() for p in self.parameters()
            if (p.requires_grad or not trainable_only)
        )


def load_nt(config: NTConfig, device: torch.device) -> NTClassifier:
    """Load the pinned revision. Never silently substitutes another checkpoint."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        config.model_id, revision=config.revision, trust_remote_code=True
    )
    net = AutoModelForSequenceClassification.from_pretrained(
        config.model_id, revision=config.revision, trust_remote_code=True, num_labels=1
    )
    return NTClassifier(config, net, tokenizer).to(device)
