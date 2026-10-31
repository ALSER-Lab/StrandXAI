"""Attribution for the Nucleotide Transformer, at two different resolutions.

Two families, kept apart because they measure different things:

**Token-resolution gradient methods.** Gradients are taken with respect to
**token embeddings**, summed over the 512 embedding dimensions to give one
scalar per token, then projected uniformly across that token's nucleotide
span. The sum over embedding dimensions is the usual convention and is stated
rather than assumed; the uniform projection is an assumption the model cannot
settle, since it never resolves within a 6-mer. These numbers are **not**
single-nucleotide attributions and are never compared to the CNN's
base-resolution numbers without the token-resolution ceiling beside them.

**Base-resolution mutagenesis.** Each nucleotide is substituted with each of
the three alternatives and the *whole edited sequence is retokenized* before
scoring. This is genuine base resolution and is the only method here directly
comparable to the CNN's. It is also the expensive one: 3L retokenized forward
passes per sequence.

Sign convention matches Step 3 throughout: positive attribution means "pushes
the positive-class logit up", so mutagenesis deltas are negated.
"""

from __future__ import annotations

import numpy as np
import torch

from strandxai.foundation.model import NTClassifier, decode_one_hot
from strandxai.foundation.tokenization import (
    build_token_map,
    project_tokens_to_nucleotides,
)

__all__ = [
    "nt_in_silico_mutagenesis",
    "nt_integrated_gradients",
    "nt_input_x_gradient",
    "nt_saliency",
    "token_attribution_to_nucleotides",
]


def _embedding_gradients(
    model: NTClassifier, sequences: list[str], *, multiply_by_input: bool = False
) -> list[np.ndarray]:
    """d(logit)/d(token embedding), summed over the embedding dimension."""
    model.eval()
    embeds, attention_mask = model.embed(sequences)
    embeds = embeds.detach().requires_grad_(True)
    logits = model.forward_from_embeddings(embeds, attention_mask)
    (grad,) = torch.autograd.grad(logits.sum(), embeds)
    if multiply_by_input:
        grad = grad * embeds.detach()
    per_token = grad.sum(dim=-1).detach().cpu().numpy()
    lengths = attention_mask.sum(dim=1).detach().cpu().numpy()
    return [per_token[i, : int(lengths[i])] for i in range(len(sequences))]


def nt_saliency(model: NTClassifier, sequences: list[str]) -> list[np.ndarray]:
    return _embedding_gradients(model, sequences, multiply_by_input=False)


def nt_input_x_gradient(model: NTClassifier, sequences: list[str]) -> list[np.ndarray]:
    return _embedding_gradients(model, sequences, multiply_by_input=True)


def nt_integrated_gradients(
    model: NTClassifier, sequences: list[str], *, steps: int = 32
) -> list[np.ndarray]:
    """IG along the path from a zero *embedding* to the real embedding.

    The baseline is an all-zero embedding, which is a numerical reference and
    emphatically not a DNA sequence — there is no token whose embedding is
    zero. Interpretation is relative to that reference.
    """
    model.eval()
    embeds, attention_mask = model.embed(sequences)
    embeds = embeds.detach()
    baseline = torch.zeros_like(embeds)
    delta = embeds - baseline
    total = torch.zeros_like(embeds)
    for step in range(steps):
        alpha = (step + 0.5) / steps  # midpoint rule, as in Step 3
        point = (baseline + alpha * delta).requires_grad_(True)
        logits = model.forward_from_embeddings(point, attention_mask)
        (grad,) = torch.autograd.grad(logits.sum(), point)
        total = total + grad.detach()
    attribution = (delta * total / steps).sum(dim=-1).cpu().numpy()
    lengths = attention_mask.sum(dim=1).cpu().numpy()
    return [attribution[i, : int(lengths[i])] for i in range(len(sequences))]


def token_attribution_to_nucleotides(
    model: NTClassifier, sequence: str, token_attribution: np.ndarray
) -> np.ndarray:
    """Project one sequence's token attribution onto its nucleotides."""
    token_map = build_token_map(model.tokenizer, sequence)
    values = np.asarray(token_attribution, dtype=np.float64)
    if values.shape[0] < len(token_map.spans):
        padded = np.zeros(len(token_map.spans))
        padded[: values.shape[0]] = values
        values = padded
    return project_tokens_to_nucleotides(values[: len(token_map.spans)], token_map)


@torch.no_grad()
def nt_in_silico_mutagenesis(
    model: NTClassifier, sequence: str, *, batch_size: int = 128
) -> tuple[np.ndarray, np.ndarray]:
    """Base-resolution ISM with full retokenization of every mutant.

    Returns ``(attribution, delta_logit)``, each ``(4, L)``. The observed base
    is zero by construction. ``attribution = -delta_logit``, matching Step 3,
    so a destructive substitution scores positive.

    Every mutant is a fresh string handed to the tokenizer, so a substitution
    that changes which 6-mer a position falls into is represented correctly.
    """
    bases = "ACGT"
    length = len(sequence)
    reference = float(model.score_sequences([sequence])[0])

    mutants, coords = [], []
    for position in range(length):
        observed = sequence[position]
        for base in bases:
            if base == observed:
                continue
            mutants.append(sequence[:position] + base + sequence[position + 1 :])
            coords.append((bases.index(base), position))

    deltas = np.zeros((4, length), dtype=np.float64)
    for start in range(0, len(mutants), batch_size):
        chunk = mutants[start : start + batch_size]
        logits = model.score_sequences(chunk).cpu().numpy()
        for (channel, position), logit in zip(coords[start : start + batch_size], logits):
            deltas[channel, position] = float(logit) - reference
    return -deltas, deltas
