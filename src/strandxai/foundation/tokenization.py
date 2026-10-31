"""Mapping between DNA positions and Nucleotide Transformer tokens.

This module exists because the CNN and the foundation model do not speak the
same units, and pretending otherwise would invalidate every XAI comparison in
Step 6B.

**What the tokenizer actually does.** Nucleotide Transformer v2 uses
*non-overlapping 6-mers*, left to right, with single-nucleotide fallback
tokens for a trailing remainder, preceded by a ``<cls>`` token. A 150 bp
sequence becomes exactly 25 body tokens; 300 bp becomes 50.

**The consequence that matters.** An 8 bp motif never aligns to a 6-mer
boundary. A motif starting at position ``s`` occupies tokens
``floor(s/6) .. floor((s+7)/6)`` — two or three tokens, i.e. 12–18 nucleotides
of span for 8 nucleotides of signal. Token-level attribution therefore has a
hard resolution ceiling that has nothing to do with the quality of the
explanation: even a perfect token attribution, projected back to nucleotides,
cannot exceed :func:`token_resolution_ceiling`. Every token-based localization
number in Step 6B is reported against that ceiling, not against 1.0.

**Projection.** A token's attribution is spread *uniformly* over the
nucleotides it covers. This is a defensible default and an assumption, not a
measurement: the model never tells us which base inside a 6-mer mattered.
Single-nucleotide in silico mutagenesis is used as the independent
base-resolution probe, with the edited sequence **retokenized** each time,
because a one-base edit changes the 6-mer it falls in.

Special tokens (``<cls>``, ``<pad>``, ``<eos>``) carry no genomic span and are
excluded from every projection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

__all__ = [
    "TokenMap",
    "build_token_map",
    "project_tokens_to_nucleotides",
    "token_resolution_ceiling",
]


@dataclass(frozen=True)
class TokenMap:
    """Which nucleotides each token covers, for one sequence.

    ``spans[i]`` is the half-open ``[start, end)`` nucleotide interval of token
    ``i``, or ``None`` for a special token.
    """

    tokens: tuple[str, ...]
    spans: tuple[tuple[int, int] | None, ...]
    length: int

    @property
    def genomic_indices(self) -> tuple[int, ...]:
        """Indices of tokens that carry a genomic span."""
        return tuple(i for i, s in enumerate(self.spans) if s is not None)

    def covered(self) -> int:
        """Total nucleotides owned by genomic tokens."""
        return sum(end - start for span in self.spans if span is not None
                   for start, end in [span])

    def token_for_position(self, position: int) -> int | None:
        for i, span in enumerate(self.spans):
            if span is not None and span[0] <= position < span[1]:
                return i
        return None

    def tokens_for_span(self, start: int, end: int) -> list[int]:
        """Every token overlapping the half-open nucleotide interval."""
        return [
            i for i, span in enumerate(self.spans)
            if span is not None and span[0] < end and start < span[1]
        ]


def build_token_map(tokenizer: Any, sequence: str) -> TokenMap:
    """Walk the tokenization and assign each token its nucleotide span.

    The spans are derived from the *token strings themselves* rather than
    assumed to be 6 long, so trailing single-nucleotide tokens and any future
    change in tokenizer behaviour are handled correctly. A mismatch between the
    reconstructed sequence and the input raises, rather than silently
    producing a misaligned map.
    """
    encoding = tokenizer(sequence, add_special_tokens=True)
    tokens = tokenizer.convert_ids_to_tokens(encoding["input_ids"])
    special = set(tokenizer.all_special_tokens)

    spans: list[tuple[int, int] | None] = []
    cursor = 0
    for token in tokens:
        if token in special:
            spans.append(None)
            continue
        width = len(token)
        spans.append((cursor, cursor + width))
        cursor += width

    if cursor != len(sequence):
        raise ValueError(
            f"token spans cover {cursor} nt but the sequence is {len(sequence)} nt; "
            "the tokenizer is not a plain left-to-right k-mer splitter"
        )
    reconstructed = "".join(
        t for t, s in zip(tokens, spans) if s is not None
    )
    if reconstructed != sequence:
        raise ValueError("detokenized sequence does not match the input")
    return TokenMap(tuple(tokens), tuple(spans), len(sequence))


def project_tokens_to_nucleotides(
    token_attribution: np.ndarray, token_map: TokenMap
) -> np.ndarray:
    """Spread each token's attribution uniformly over the bases it covers.

    Returns a ``(length,)`` nucleotide-level map. Special tokens contribute
    nothing. The uniform split is an assumption — the model does not resolve
    *within* a 6-mer — so results built on it are labelled token-resolution
    throughout.
    """
    token_attribution = np.asarray(token_attribution, dtype=np.float64)
    if token_attribution.shape[0] != len(token_map.spans):
        raise ValueError(
            f"attribution has {token_attribution.shape[0]} tokens, map has "
            f"{len(token_map.spans)}"
        )
    out = np.zeros(token_map.length, dtype=np.float64)
    for value, span in zip(token_attribution, token_map.spans):
        if span is None:
            continue
        start, end = span
        out[start:end] = value / (end - start)
    return out


def token_resolution_ceiling(
    token_map: TokenMap, mask: np.ndarray, k: int
) -> float:
    """Best precision@k **any** token-level attribution could achieve.

    A token-level method selects whole tokens, so it necessarily drags in the
    non-evidence nucleotides sitting inside them. The best such method ranks
    tokens by how much evidence they contain, densest first, and takes
    nucleotides until ``k`` are chosen. That greedy ordering is optimal here
    because every nucleotide inside a token carries the same projected value,
    so no method can prefer one over another *within* a token.

    This is a genuine upper bound: a first version of this function ordered
    overlapping tokens positionally instead of by density, which let real
    attributions score above the "ceiling" — a bound that can be exceeded is
    not a bound.
    """
    mask = np.asarray(mask)
    if mask.sum() == 0:
        return float("nan")
    scored = []
    for index, span in enumerate(token_map.spans):
        if span is None:
            continue
        start, end = span
        evidence = int(mask[start:end].sum())
        if evidence:
            # Densest first; ties broken by token index for determinism.
            scored.append((-evidence / (end - start), -evidence, index, span))
    scored.sort()
    chosen: list[int] = []
    for _, _, _, span in scored:
        chosen.extend(range(span[0], span[1]))
        if len(chosen) >= k:
            break
    if not chosen:
        return 0.0
    return float(mask[np.array(chosen[:k])].sum() / k)
