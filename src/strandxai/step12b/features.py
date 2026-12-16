"""Positional (binned) representations for Step 12B.

Step 12 cached only pooled ``(n, hidden)`` matrices — verified, see the
pre-registration — so everything here is regenerated with fresh forward passes.
Per-token arrays are still never written to disk: a batch is binned and
projected on the device, and only the ``(n, bins, d)`` result leaves.

Binning is over **base positions**, not token indices, so the three models are
comparable at one resolution. A token's base span comes from cumulative
token-string lengths, which is exact here because the Step 12 smoke test
verified that content tokens concatenate back to the input for all three
models; the span is asserted to cover the sequence.
"""

from __future__ import annotations

import numpy as np
import torch

__all__ = ["token_base_spans", "binned_representation", "random_projection"]


def random_projection(hidden: int, d: int, seed: int) -> np.ndarray:
    """Fixed seeded Gaussian projection, identical across arms and orientations."""
    rng = np.random.default_rng(seed)
    return (rng.normal(size=(hidden, d)) / np.sqrt(d)).astype(np.float32)


def token_base_spans(tokens: list[str], length: int) -> list[tuple[int, int]]:
    """Base span of each content token, from cumulative token-string lengths.

    Raises if the spans do not tile the sequence exactly, which is the check
    that stops a silently mis-stated resolution.
    """
    spans, cursor = [], 0
    for token in tokens:
        text = token.lstrip("Ġ▁#")
        size = len(text)
        spans.append((cursor, cursor + size))
        cursor += size
    if cursor != length:
        raise ValueError(
            f"content tokens cover {cursor} bases, expected {length}; "
            "base-position binning would be mis-stated"
        )
    return spans


@torch.no_grad()
def binned_representation(
    encoder,
    sequences: list[str],
    *,
    n_bins: int,
    projection: np.ndarray,
    length: int = 150,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """``(n, n_bins, d)`` binned+projected features and an ``(n, n_bins)`` validity mask.

    A token is assigned to the bin containing its span midpoint; a bin averages
    the tokens assigned to it. Empty bins are zero and flagged invalid, and the
    caller reports how often that happens rather than hiding it.
    """
    weights = torch.as_tensor(projection, device=encoder.device)
    out, valid = [], []
    edges = np.linspace(0, length, n_bins + 1)
    for start in range(0, len(sequences), batch_size):
        batch = sequences[start : start + batch_size]
        encoded = encoder.tokenize(batch)
        hidden = encoder._hidden(encoded)
        keep = encoder.content_mask(encoded["input_ids"], encoded.get("attention_mask"))
        projected = hidden @ weights  # (B, T, d) -- never stored at token resolution

        for row in range(len(batch)):
            mask = keep[row]
            ids = encoded["input_ids"][row][mask]
            tokens = encoder.tokenizer.convert_ids_to_tokens(ids.tolist())
            spans = token_base_spans(tokens, length)
            midpoints = np.array([(a + b) / 2.0 for a, b in spans])
            which = np.clip(np.digitize(midpoints, edges) - 1, 0, n_bins - 1)

            vectors = projected[row][mask]  # (n_content, d)
            acc = torch.zeros((n_bins, vectors.shape[1]), device=vectors.device,
                              dtype=vectors.dtype)
            counts = torch.zeros(n_bins, device=vectors.device, dtype=vectors.dtype)
            index = torch.as_tensor(which, device=vectors.device, dtype=torch.long)
            acc.index_add_(0, index, vectors)
            counts.index_add_(0, index, torch.ones(len(index), device=vectors.device,
                                                   dtype=vectors.dtype))
            nonempty = counts > 0
            acc[nonempty] /= counts[nonempty].unsqueeze(-1)
            out.append(acc.float().cpu().numpy())
            valid.append(nonempty.cpu().numpy())
    return np.stack(out), np.stack(valid)


def onehot_bins(sequence: str, n_bins: int) -> np.ndarray:
    """``(n_bins, 4)`` base composition per positional bin — no encoder at all."""
    length = len(sequence)
    edges = np.linspace(0, length, n_bins + 1)
    index = {b: i for i, b in enumerate("ACGT")}
    out = np.zeros((n_bins, 4), dtype=np.float32)
    counts = np.zeros(n_bins, dtype=np.float32)
    which = np.clip(np.digitize(np.arange(length) + 0.5, edges) - 1, 0, n_bins - 1)
    for position, base in enumerate(sequence):
        if base in index:
            out[which[position], index[base]] += 1.0
            counts[which[position]] += 1.0
    nonzero = counts > 0
    out[nonzero] /= counts[nonzero][:, None]
    return out
