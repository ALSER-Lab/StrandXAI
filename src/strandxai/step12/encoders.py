"""Frozen DNA-language-model encoders and their pooled representations.

Step 12 compares three specialised DNA models on the artificial V2-B benchmark.
Every encoder here is **frozen**: no parameter is ever updated. What varies is
only the readout fitted on top, so any result is a statement about *what that
readout extracts from the representation*, never about the encoder's capacity.

Two pooling modes are supported and kept strictly apart:

``mean``
    Masked mean of the last hidden state over **valid content tokens only**.
    Padding and every special token (cls/bos/eos/sep/pad/mask/unk) are excluded
    by token id, not by position, so a tokenizer that puts its specials
    somewhere unexpected is still handled correctly.

``cls``
    The last hidden state at the CLS/BOS position. Only available for models
    with a genuine CLS token; HyenaDNA is a decoder-only causal LM and has
    none, so it is excluded rather than given a substitute that would not be
    the same quantity.

The mean is permutation-invariant across token positions and can therefore
erase the positional information the spacing rule depends on. That is a known
limitation of the primary readout and is labelled wherever it matters.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator

import numpy as np

# Applies the hipBLASLt gfx90a workaround before torch is touched. Importing
# strandxai.nn is what Step 6B found to be necessary and sufficient: the env
# var alone does not route the plain GEMM path off hipBLASLt.
import strandxai.nn  # noqa: F401
import torch

__all__ = [
    "EncoderSpec",
    "FrozenEncoder",
    "SPECS",
    "BRIDGE_SPEC",
    "revcomp",
]

_COMPLEMENT = str.maketrans("ACGTacgt", "TGCAtgca")


def revcomp(sequence: str) -> str:
    """Reverse complement of an ACGT string."""
    return sequence.translate(_COMPLEMENT)[::-1]


@dataclass(frozen=True)
class EncoderSpec:
    """A pinned checkpoint. ``revision`` is never allowed to float."""

    key: str
    model_id: str
    revision: str
    has_cls: bool
    trust_remote_code: bool = True

    @property
    def short(self) -> str:
        return f"{self.model_id}@{self.revision[:12]}"


SPECS: dict[str, EncoderSpec] = {
    "nt500m": EncoderSpec(
        key="nt500m",
        model_id="InstaDeepAI/nucleotide-transformer-v2-500m-multi-species",
        revision="06615c1660c892fc199840c18123f8385b3542a8",
        has_cls=True,
    ),
    "dnabert2": EncoderSpec(
        key="dnabert2",
        model_id="zhihan1996/DNABERT-2-117M",
        revision="7bce263b15377fc15361f52cfab88f8b586abda0",
        has_cls=True,
    ),
    "hyenadna": EncoderSpec(
        key="hyenadna",
        model_id="LongSafari/hyenadna-small-32k-seqlen-hf",
        revision="8fe770c78eb13fe33bf81501612faeddf4d6f331",
        has_cls=False,
    ),
}

#: Cached from Step 6B. Used only to separate pooling from classifier-head effects.
BRIDGE_SPEC = EncoderSpec(
    key="nt50m",
    model_id="InstaDeepAI/nucleotide-transformer-v2-50m-multi-species",
    revision="81b29e5786726d891dbf929404ef20adca5b36f1",
    has_cls=True,
)


def _chunks(items: list[str], size: int) -> Iterator[list[str]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


class FrozenEncoder:
    """A pinned checkpoint in eval mode, exposing only pooled representations.

    Nothing here stores a full per-token array: a batch is pooled on the device
    and only the ``(batch, hidden)`` result leaves. The project filesystem was
    near capacity when this step ran, and the per-token arrays for an ISM sweep
    would be very large for no benefit.
    """

    def __init__(self, spec: EncoderSpec, device: torch.device | str = "cpu"):
        from transformers import AutoModel, AutoTokenizer

        self.spec = spec
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            spec.model_id,
            revision=spec.revision,
            trust_remote_code=spec.trust_remote_code,
        )
        net = AutoModel.from_pretrained(
            spec.model_id,
            revision=spec.revision,
            trust_remote_code=spec.trust_remote_code,
        )
        self.net = net.to(self.device).eval()
        for parameter in self.net.parameters():
            parameter.requires_grad_(False)

        special = set(int(i) for i in (self.tokenizer.all_special_ids or []))
        self._special_ids = special
        cls_id = getattr(self.tokenizer, "cls_token_id", None)
        if cls_id is None:
            cls_id = getattr(self.tokenizer, "bos_token_id", None)
        self._cls_id = None if cls_id is None else int(cls_id)

    # -- introspection, used by the smoke test ---------------------------
    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.net.parameters())

    @property
    def special_ids(self) -> set[int]:
        return set(self._special_ids)

    def tokenize(self, sequences: list[str]) -> dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            sequences,
            return_tensors="pt",
            padding=True,
            add_special_tokens=True,
        )
        return {k: v.to(self.device) for k, v in encoded.items() if torch.is_tensor(v)}

    def content_mask(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None):
        """True where a token is real content: not padding and not special."""
        if attention_mask is None:
            mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            mask = attention_mask.bool()
        for special in self._special_ids:
            mask &= input_ids != special
        return mask

    def _hidden(self, encoded: dict[str, torch.Tensor]) -> torch.Tensor:
        output = self.net(**encoded)
        hidden = getattr(output, "last_hidden_state", None)
        if hidden is None:  # some remote-code models return a plain tuple
            hidden = output[0]
        return hidden

    @torch.no_grad()
    def pooled(
        self,
        sequences: list[str],
        mode: str = "mean",
        batch_size: int = 64,
    ) -> np.ndarray:
        """``(n, hidden)`` float32 pooled representations.

        ``mode='mean'`` excludes padding and special tokens. ``mode='cls'``
        requires a genuine CLS/BOS token and raises otherwise.
        """
        if mode not in {"mean", "cls"}:
            raise ValueError(f"unknown pooling mode {mode!r}")
        if mode == "cls" and not self.spec.has_cls:
            raise ValueError(
                f"{self.spec.key} has no genuine CLS token; CLS pooling is not "
                "defined for it and no substitute is substituted silently"
            )
        out: list[np.ndarray] = []
        for batch in _chunks(list(sequences), batch_size):
            encoded = self.tokenize(batch)
            hidden = self._hidden(encoded)
            if mode == "mean":
                keep = self.content_mask(
                    encoded["input_ids"], encoded.get("attention_mask")
                )
                if not bool(keep.any(dim=1).all()):
                    raise RuntimeError("a sequence has zero content tokens")
                weights = keep.unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * weights).sum(1) / weights.sum(1).clamp_min(1e-9)
            else:
                ids = encoded["input_ids"]
                if self._cls_id is None:
                    raise ValueError(f"{self.spec.key} exposes no cls/bos token id")
                positions = (ids == self._cls_id).float().argmax(dim=1)
                pooled = hidden[torch.arange(hidden.shape[0], device=hidden.device), positions]
            out.append(pooled.detach().float().cpu().numpy())
        return np.concatenate(out, axis=0) if out else np.zeros((0, 0), dtype=np.float32)

    @torch.no_grad()
    def token_report(self, sequence: str) -> dict:
        """Everything the smoke test needs to prove tokenization is sane."""
        encoded = self.tokenize([sequence])
        ids = encoded["input_ids"][0]
        keep = self.content_mask(encoded["input_ids"], encoded.get("attention_mask"))[0]
        decoded = self.tokenizer.convert_ids_to_tokens(ids.tolist())
        hidden = self._hidden(encoded)
        return {
            "n_tokens": int(ids.numel()),
            "n_content_tokens": int(keep.sum().item()),
            "n_special_tokens": int((~keep).sum().item()),
            "special_ids": sorted(self._special_ids),
            "hidden_size": int(hidden.shape[-1]),
            "tokens_head": decoded[:6],
            "tokens_tail": decoded[-3:],
            "unk_count": int(
                sum(
                    1
                    for t in decoded
                    if self.tokenizer.unk_token is not None and t == self.tokenizer.unk_token
                )
            ),
            "roundtrip_covers_input": _covers(decoded, sequence),
        }


def _covers(tokens: list[str], sequence: str) -> bool:
    """Do the content tokens, concatenated, reproduce the input sequence?

    Catches silent truncation and dropped characters. Token strings are
    stripped of the common sentinel prefixes before concatenation. Returns
    False rather than raising when a tokenizer's surface form is not plain
    nucleotides, in which case the smoke test falls back to a length check.
    """
    joined = "".join(t.lstrip("Ġ▁#") for t in tokens if set(t.upper()) <= set("ACGTN"))
    return joined.upper() == sequence.upper()
