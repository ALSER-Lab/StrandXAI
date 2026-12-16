"""Base-resolution in-silico mutagenesis for a frozen encoder + linear readout.

This is the *exact* Step 6A input-perturbation score, transplanted onto a
tokenised model. The conventions are copied deliberately, because the whole
point is a like-for-like comparison with the CNN references:

* the score target is the **readout logit**, not a probability;
* ``attribution = -(logit(mutant) - logit(reference))``, so a substitution that
  lowers the logit gives a positive attribution;
* the three non-observed bases are aggregated by **arithmetic mean**;
* the observed base contributes exactly zero.

The critical difference from a CNN is tokenisation. After every single-base
edit the **complete sequence is rebuilt and re-tokenised from scratch**. Token
scores are never copied onto bases, and token indices are never equated with
base positions: a 6-mer or BPE token spans several nucleotides, so doing either
would report a measurement at a resolution it was never made at.

Attribution is of the frozen-encoder **+ probe system**, not of the encoder
alone. The probe is part of the function being explained.
"""

from __future__ import annotations

import numpy as np

__all__ = ["BASES", "mutant_sequences", "ism_map", "tie_count_at_k"]

BASES = ("A", "C", "G", "T")


def mutant_sequences(sequence: str) -> tuple[list[str], list[tuple[int, int]]]:
    """Every single-base substitution, with its (position, base index).

    The observed base is skipped: substituting a base for itself is a no-op and
    Step 6A's implementation zeroes it explicitly.
    """
    out: list[str] = []
    coords: list[tuple[int, int]] = []
    for position, observed in enumerate(sequence):
        for base_index, base in enumerate(BASES):
            if base == observed:
                continue
            out.append(sequence[:position] + base + sequence[position + 1 :])
            coords.append((position, base_index))
    return out, coords


def ism_map(
    sequence: str,
    score_fn,
    *,
    batch_size: int = 256,
) -> np.ndarray:
    """``(L,)`` base-level attribution for one sequence.

    ``score_fn`` maps a list of DNA strings to a 1-D array of readout logits.
    It is responsible for re-tokenising each string in full.
    """
    length = len(sequence)
    reference = float(np.asarray(score_fn([sequence])).ravel()[0])
    mutants, coords = mutant_sequences(sequence)

    logits = np.empty(len(mutants), dtype=np.float64)
    for start in range(0, len(mutants), batch_size):
        chunk = mutants[start : start + batch_size]
        logits[start : start + len(chunk)] = np.asarray(score_fn(chunk)).ravel()

    # delta[position, base] = logit(mutant) - logit(reference); 0 at observed.
    delta = np.zeros((length, len(BASES)), dtype=np.float64)
    for (position, base_index), value in zip(coords, logits):
        delta[position, base_index] = value - reference

    attribution = -delta  # Step 6A's sign flip.
    # 'non_observed_mean': mean over the 3 non-observed channels. The observed
    # channel is exactly 0, so the sum over 4 equals the sum over the 3.
    return attribution.sum(axis=1) / (len(BASES) - 1)


def tie_count_at_k(scores: np.ndarray, k: int = 16) -> int:
    """How many positions tie with the k-th largest |score|.

    Step 6A breaks ties toward the lower index. That is a convention, so the
    number of positions genuinely in contention at the boundary is reported to
    quantify how much the convention could matter.
    """
    magnitude = np.abs(np.asarray(scores, dtype=np.float64))
    if magnitude.size < k:
        return 0
    cutoff = np.sort(magnitude)[::-1][k - 1]
    return int((magnitude == cutoff).sum())
